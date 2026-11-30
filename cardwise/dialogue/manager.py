"""Dialogue manager: one turn = parse -> update state -> re-check dependents -> act -> respond.

Design rules we stuck to:
  * slots from the user are validated before they enter the state;
  * any change to a slot re-runs whatever depended on it (recommendation list,
    selected card, eligibility, pending confirmation);
  * nothing is written to the mock issuer without an explicit "yes" to a
    confirmation that showed exactly what will be sent;
  * the bot only reports an outcome that the service actually returned.
"""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from cardwise import config
from cardwise.dialogue import responses as R
from cardwise.dialogue.state import DialogueState, fee_label, inr, validate_amount
from cardwise.knowledge.catalog import CLAUSE_NO, Catalog
from cardwise.knowledge.recommender import (SpendProfile, check_income, closest_alternatives, fee_within_tolerance,
                                            recommend, score_card)
from cardwise.knowledge.retriever import TermsRetriever
from cardwise.nlu import NLU, NLUResult
from cardwise.nlu.entities import CATEGORY_LABEL
from cardwise.services.issuer_gateway import (CardUnavailable, IssuerError, IssuerGateway, NotEligible,
                                              ServiceUnavailable)

MAX_INPUT_CHARS = 600
# intents whose extracted slot values should NOT be written into the state
NO_SLOT_UPDATE = {"ask_term", "out_of_scope", "check_application", "help", "goodbye", "restart", "show_summary",
                  "unknown", "card_info", "compare"}
AMOUNT_SLOTS = ("monthly_spend", "fee_tolerance", "monthly_income")
SLOT_LABEL = {"monthly_spend": "monthly spend", "fee_tolerance": "fee limit", "monthly_income": "monthly income"}


@dataclass
class TurnResult:
    reply: str
    intent: str
    nlu: Dict[str, Any]
    actions: List[Dict[str, Any]] = field(default_factory=list)
    phase: str = ""


class DialogueManager:
    def __init__(self, catalog: Catalog, retriever: TermsRetriever, gateway: IssuerGateway, nlu: Optional[NLU] = None):
        self.catalog = catalog
        self.retriever = retriever
        self.gateway = gateway
        self.nlu = nlu or NLU(catalog)
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ public
    def new_state(self, session_id: str) -> DialogueState:
        # the greeting asks for monthly spend first, so a bare "around 25k" fills that slot
        return DialogueState(session_id=session_id, expected_slot="monthly_spend")

    def greeting(self) -> str:
        return R.GREETING

    def handle(self, state: DialogueState, text: str) -> TurnResult:
        # per-turn buffers live on the instance, so serialise turns (the API runs handlers in a thread pool)
        with self._lock:
            return self._handle(state, text)

    def _handle(self, state: DialogueState, text: str) -> TurnResult:
        state.turn_count += 1
        self._out: List[str] = []
        self._actions: List[Dict[str, Any]] = []
        self._rejected = False
        self._turn_slots: List[str] = []
        text = (text or "").strip()

        if not text:
            return self._finish(state, "empty", {}, "I didn't get any text. " + self._next_prompt(state))
        if len(text) > MAX_INPUT_CHARS:
            return self._finish(state, "too_long", {}, f"That message is quite long ({len(text)} characters). Could you "
                                                       f"keep it under {MAX_INPUT_CHARS} and focus on your spending, "
                                                       f"fee limit or the card you want?")

        nlu = self.nlu.parse(text)
        intent = nlu.intent.name

        if state.pending_ambiguity and self._try_resolve_pending(state, nlu):
            return self._finish(state, "clarification", nlu.to_dict())

        if intent not in NO_SLOT_UPDATE and nlu.entities.has_slot_info():
            changed = self._apply_slots(state, nlu)
            if changed:
                self._recheck_dependents(state)

        handler = getattr(self, f"_on_{intent}", self._on_unknown)
        handler(state, nlu)
        return self._finish(state, intent, nlu.to_dict())

    # ---------------------------------------------------------------- helpers
    def _finish(self, state: DialogueState, intent: str, nlu: Dict[str, Any], reply: Optional[str] = None) -> TurnResult:
        if reply is not None:
            self._out.append(reply)
        if self._turn_slots:
            # what "make it X instead" refers to in the next turn
            state.last_turn_slots = list(dict.fromkeys(self._turn_slots))
            state.last_updated_slot = self._turn_slots[-1]
        text = "\n\n".join(p for p in self._out if p)
        return TurnResult(text, intent, nlu, list(self._actions), state.phase)

    def _say(self, msg: Optional[str]) -> None:
        if msg:
            self._out.append(msg)

    def _profile(self, state: DialogueState) -> Optional[SpendProfile]:
        if not state.has_spend():
            return None
        breakdown, assumed = state.spend_breakdown()
        tol = state.fee_tolerance if state.fee_tolerance is not None else config.UNLIMITED_FEE
        return SpendProfile(monthly=breakdown, total=state.effective_total() or 0, fee_tolerance=tol,
                            wants_lounge=state.wants_lounge, monthly_income=state.monthly_income,
                            assumed_categories=assumed)

    def _next_prompt(self, state: DialogueState) -> str:
        if state.phase == "awaiting_confirmation":
            return "Shall I submit the request? (yes / no)"
        if state.phase == "card_selected" and state.monthly_income is None:
            return R.ask_slot("monthly_income")
        missing = state.missing_slots()
        if missing:
            state.expected_slot = missing[0]
            return R.ask_slot(missing[0])
        if state.phase == "completed" and state.application:
            return f"Your request {state.application['app_id']} is already submitted. Anything else about the cards?"
        if state.last_recommendation:
            return "You can pick one of the cards I suggested, ask about their terms, or change any detail."
        return "Shall I show you my recommendations? Just say \"recommend\"."

    def _slot_label(self, slot: str) -> str:
        return SLOT_LABEL.get(slot) or (CATEGORY_LABEL.get(slot[4:], slot) + " spend")

    def _record_change(self, state: DialogueState, slot: str, old: Any, new: Any) -> None:
        if old is None or old == new:
            return
        fmt = (lambda v: fee_label(v)) if slot == "fee_tolerance" else (lambda v: inr(v))
        label = self._slot_label(slot)
        msg = f"{label}: {fmt(old)} -> {fmt(new)}"
        state.change_log.append(msg)
        self._say(f"Noted the change - {msg}.")

    # ------------------------------------------------------------ slot update
    def _set_amount(self, state: DialogueState, slot: str, value: int) -> bool:
        ok, err = validate_amount(slot, value)
        if not ok:
            self._say(err + " " + R.ask_slot("monthly_spend" if slot.startswith("cat:") else slot))
            state.expected_slot = "monthly_spend" if slot.startswith("cat:") else slot
            self._rejected = True
            return False
        if slot.startswith("cat:"):
            cat = slot[4:]
            old = state.category_spend.get(cat)
            state.category_spend[cat] = value
            if cat in state.excluded_categories:
                state.excluded_categories.remove(cat)
            if cat in state.mentioned_categories:
                state.mentioned_categories.remove(cat)
        else:
            old = getattr(state, slot)
            setattr(state, slot, value)
        self._record_change(state, slot, old, value)
        self._turn_slots.append(slot)
        if state.expected_slot == slot or (slot.startswith("cat:") and state.expected_slot == "spend_pattern"):
            state.expected_slot = None
        return old != value

    def _apply_slots(self, state: DialogueState, nlu: NLUResult) -> bool:
        ent = nlu.entities
        self._rejected = False
        changed = False
        before = state.to_dict()

        # "make it dining instead" right after "10k on travel": move the amount
        last_cats = [s for s in state.last_turn_slots if s.startswith("cat:")]
        if (ent.correction_cue and len(ent.mentioned_categories) == 1 and not ent.category_amounts
                and len(last_cats) == 1):
            old_cat, new_cat = last_cats[0][4:], ent.mentioned_categories[0]
            if old_cat != new_cat and old_cat in state.category_spend:
                amount = state.category_spend.pop(old_cat)
                state.category_spend[new_cat] = amount
                self._turn_slots.append(f"cat:{new_cat}")
                msg = f"{inr(amount)} moved from {CATEGORY_LABEL[old_cat]} to {CATEGORY_LABEL[new_cat]}"
                state.change_log.append(msg)
                self._say(f"Noted the change - {msg}.")
                ent.mentioned_categories = []

        if ent.monthly_spend is not None:
            self._set_amount(state, "monthly_spend", ent.monthly_spend)
        for cat, amount in ent.category_amounts.items():
            self._set_amount(state, f"cat:{cat}", amount)

        if ent.mentioned_categories:
            new = [c for c in ent.mentioned_categories if c not in state.category_spend]
            if ent.correction_cue and new:
                if set(new) != set(state.mentioned_categories) and state.mentioned_categories:
                    state.change_log.append(f"main categories: {', '.join(state.mentioned_categories)} -> {', '.join(new)}")
                    self._say(f"Noted the change - your main categories are now {', '.join(CATEGORY_LABEL[c] for c in new)}.")
                state.mentioned_categories = new
            else:
                for c in new:
                    if c not in state.mentioned_categories:
                        state.mentioned_categories.append(c)
            for c in ent.mentioned_categories:
                if c in state.excluded_categories:
                    state.excluded_categories.remove(c)
            if state.expected_slot == "spend_pattern":
                state.expected_slot = None
        for c in ent.excluded_categories:
            if c not in state.excluded_categories:
                state.excluded_categories.append(c)
            state.category_spend.pop(c, None)
            if c in state.mentioned_categories:
                state.mentioned_categories.remove(c)
        if ent.general_pattern:
            state.general_pattern = True
            if state.expected_slot == "spend_pattern":
                state.expected_slot = None

        if ent.fee_tolerance is not None:
            self._set_amount(state, "fee_tolerance", ent.fee_tolerance)
        if ent.monthly_income is not None:
            self._set_amount(state, "monthly_income", ent.monthly_income)
        if ent.wants_lounge is not None:
            if state.wants_lounge is not None and state.wants_lounge != ent.wants_lounge:
                msg = "lounge access: " + ("wanted" if ent.wants_lounge else "not needed")
                state.change_log.append(msg)
                self._say(f"Noted the change - {msg}.")
            state.wants_lounge = ent.wants_lounge

        for value in ent.bare_amounts:
            target, options = None, None
            if ent.correction_cue and state.last_turn_slots:
                # "make it 35k instead" refers to what changed last turn - ask if that was more than one thing
                if len(state.last_turn_slots) == 1:
                    target = state.last_turn_slots[0]
                else:
                    options = list(state.last_turn_slots)
            elif state.expected_slot in AMOUNT_SLOTS:
                target = state.expected_slot
            if target:
                previous = state.category_spend.get(target[4:]) if target.startswith("cat:") else getattr(state, target)
                if self._set_amount(state, target, value) and previous is None:
                    label = self._slot_label(target)
                    shown = fee_label(value) if target == "fee_tolerance" else inr(value)
                    self._say(f"Got it - {shown} as your {label}.")
            else:
                state.pending_ambiguity = {"purpose": "amount_slot", "value": value, "options": options}
                if options:
                    choices = " or ".join(f"your {self._slot_label(s)}" for s in options)
                    self._say(f"Which one should be {inr(value)} - {choices}?")
                else:
                    self._say(f"Just to be sure - is {inr(value)} your monthly spend, your annual fee limit, "
                              f"or your monthly income?")
                self._rejected = True

        changed = state.to_dict() != before
        return changed

    def _recheck_dependents(self, state: DialogueState) -> None:
        """A slot changed: anything computed from the old values may now be wrong."""
        if state.selected_card and state.phase in ("card_selected", "awaiting_confirmation"):
            card = self.catalog.get(state.selected_card)
            profile = self._profile(state)
            reason = None
            if profile is not None and state.fee_tolerance is not None:
                ok, why = fee_within_tolerance(card, profile)
                if not ok:
                    reason = f"{why} {R.cite(card.clause(CLAUSE_NO['fees']))}"
            if reason is None and check_income(card, state.monthly_income) is False:
                reason = (f"it needs a monthly income of at least {inr(card.min_monthly_income)} "
                          f"{R.cite(card.clause(CLAUSE_NO['eligibility']))}")
            if reason:
                self._say(f"Because of that change, {card.name} no longer fits ({reason}), so I've taken it off "
                          f"and nothing was submitted.")
                state.selected_card = None
                state.eligibility = None
                state.phase = "recommended" if state.last_recommendation else "collecting"
            elif state.eligibility and state.eligibility.get("monthly_income") != state.monthly_income:
                state.eligibility = None  # income changed, the earlier eligibility lookup is stale

    # --------------------------------------------------------- card resolution
    def _resolve_card(self, state: DialogueState, nlu: NLUResult, purpose: str) -> Optional[str]:
        ent = nlu.entities
        if ent.card_mentions:
            ids = set(ent.card_mentions[0].card_ids)
            for m in ent.card_mentions[1:]:
                inter = ids & set(m.card_ids)
                if inter:
                    ids = inter
            if len(ids) == 1:
                return next(iter(ids))
            options = sorted(ids)
            state.pending_ambiguity = {"purpose": purpose, "options": options, "query": nlu.query_text}
            listing = "; ".join(f"{i}) {self.catalog.get(c).name}" for i, c in enumerate(options, 1))
            self._say(f"\"{ent.card_mentions[0].alias}\" matches more than one card: {listing}. Which one did you mean?")
            return None
        if ent.unknown_card:
            self._say(f"I couldn't find a card called \"{ent.unknown_card}\" in our catalogue, so I can't say anything "
                      f"about it. The cards I can advise on are: {R.list_cards(self.catalog)}.")
            return None
        if ent.ordinal is not None:
            if not state.last_recommendation:
                self._say("I haven't shown you a list yet, so I'm not sure which one you mean. "
                          + self._next_prompt(state))
                return None
            idx = ent.ordinal - 1 if ent.ordinal > 0 else len(state.last_recommendation) - 1
            if not 0 <= idx < len(state.last_recommendation):
                self._say(f"I only suggested {len(state.last_recommendation)} cards - which one do you mean?")
                return None
            return state.last_recommendation[idx]
        if re.search(r"\b(it|this|that|this one|that one|the card)\b", nlu.query_text):
            if state.focus_card or state.selected_card:
                return state.selected_card if purpose == "select" and state.selected_card else (state.focus_card or state.selected_card)
        if purpose in ("ask_term", "card_info") and (state.focus_card or state.selected_card):
            return state.focus_card or state.selected_card
        if purpose == "select" and state.last_recommendation:
            listing = "; ".join(f"{i}) {self.catalog.get(c).name}" for i, c in enumerate(state.last_recommendation, 1))
            self._say(f"Which card would you like - {listing}?")
            return None
        if purpose == "select":
            self._say("Which card would you like? You can name it, or tell me about your spending first and "
                      "I'll suggest a few.")
        return None

    def _slot_from_words(self, nlu: NLUResult) -> Optional[str]:
        ent = nlu.entities
        cats = list(ent.category_amounts) + ent.mentioned_categories
        if cats:
            return f"cat:{cats[0]}"
        m = re.search(r"\b(fee|fees|limit|income|salary|earn\w*|spend\w*|expenses?|total)\b", nlu.normalised)
        if not m:
            return None
        word = m.group(1)
        if word in ("fee", "fees", "limit"):
            return "fee_tolerance"
        if word in ("income", "salary") or word.startswith("earn"):
            return "monthly_income"
        return "monthly_spend"

    def _try_resolve_pending(self, state: DialogueState, nlu: NLUResult) -> bool:
        p = state.pending_ambiguity
        ent = nlu.entities
        if p["purpose"] == "amount_slot":
            slot = self._slot_from_words(nlu)
            options = p.get("options")
            if options and slot not in options:
                # "the spend" when the options are a category and the fee: pick the only spend-like option
                spendish = [o for o in options if o.startswith("cat:") or o == "monthly_spend"]
                slot = spendish[0] if slot == "monthly_spend" and len(spendish) == 1 else None
            if not slot:
                state.pending_ambiguity = None
                return False
            state.pending_ambiguity = None
            fresh = {"fee_tolerance": ent.fee_tolerance, "monthly_income": ent.monthly_income,
                     "monthly_spend": ent.monthly_spend}.get(slot)
            value = fresh if fresh is not None else p["value"]
            self._rejected = False
            if self._set_amount(state, slot, value):
                self._recheck_dependents(state)
            if not self._rejected:
                self._after_info(state)
            return True

        options: List[str] = p["options"]
        chosen = None
        if ent.card_mentions:
            hits = [c for c in options if any(c in m.card_ids for m in ent.card_mentions)]
            if len(hits) == 1:
                chosen = hits[0]
        if chosen is None and ent.ordinal is not None and 1 <= ent.ordinal <= len(options):
            chosen = options[ent.ordinal - 1]
        if chosen is None and ent.ordinal == -1:
            chosen = options[-1]
        if chosen is None:
            state.pending_ambiguity = None  # user moved on; handle the message normally
            return False
        state.pending_ambiguity = None
        purpose = p["purpose"]
        if purpose == "select":
            self._select(state, chosen)
        elif purpose == "ask_term":
            self._answer_term(state, chosen, p.get("query", ""))
        elif purpose == "compare":
            self._compare(state, [chosen] + [c for c in p.get("others", []) if c != chosen])
        else:
            self._card_info(state, chosen)
        return True

    # ----------------------------------------------------------- recommending
    def _recommend(self, state: DialogueState) -> None:
        missing = state.missing_slots()
        if missing:
            state.expected_slot = missing[0]
            self._say(R.ask_slot(missing[0]))
            return
        profile = self._profile(state)
        result = recommend(self.catalog, profile)
        self._actions.append({"tool": "catalog.recommend", "ranked": [s.card.card_id for s in result.top],
                              "excluded": len(result.excluded)})
        previous_top = state.last_recommendation[0] if state.last_recommendation else None
        if not result.ranked:
            alts = closest_alternatives(self.catalog, profile)
            state.last_recommendation = []
            state.recommendation_signature = profile.signature()
            state.expected_slot = "fee_tolerance"
            if state.phase != "completed":
                state.phase = "collecting"
            self._say(R.format_no_match(result, alts, state))
            return
        state.last_recommendation = [s.card.card_id for s in result.top]
        state.recommendation_signature = profile.signature()
        state.focus_card = state.last_recommendation[0]
        if state.phase in ("collecting", "recommended"):
            state.phase = "recommended"
        state.expected_slot = None
        self._say(R.format_recommendations(result, profile, state, previous_top, self.catalog))

    def _after_info(self, state: DialogueState) -> None:
        """What to do once new details are in the state."""
        if getattr(self, "_rejected", False):
            return
        missing = state.missing_slots()
        if missing:
            state.expected_slot = missing[0]
            self._say(R.ask_slot(missing[0]))
            return
        if state.selected_card and state.phase in ("card_selected", "awaiting_confirmation"):
            self._advance_application(state)
            return
        profile = self._profile(state)
        if state.recommendation_signature != profile.signature() or not state.last_recommendation:
            self._recommend(state)
        else:
            self._say("That doesn't change anything in my recommendation. " + self._next_prompt(state))

    # -------------------------------------------------------------- applying
    def _select(self, state: DialogueState, card_id: str) -> None:
        card = self.catalog.get(card_id)
        state.focus_card = card_id
        if not card.is_open:
            alt = ""
            if state.last_recommendation:
                alt = f" From your list, {self.catalog.get(state.last_recommendation[0]).name} is available."
            self._say(f"Sorry, {card.issuer} has paused new applications for the {card.name} "
                      f"{R.cite(card.clause(CLAUSE_NO['availability']))}, so I can't file a request for it.{alt}")
            return
        state.selected_card = card_id
        state.eligibility = None
        state.pending_failure = None
        state.phase = "card_selected"
        profile = self._profile(state)
        if profile is not None and state.fee_tolerance is not None:
            ok, why = fee_within_tolerance(card, profile)
            if not ok:
                self._say(f"Heads-up: {card.name} is outside your fee limit ({why}) "
                          f"{R.cite(card.clause(CLAUSE_NO['fees']))}. I'll carry on since you picked it.")
        self._advance_application(state)

    def _advance_application(self, state: DialogueState) -> None:
        card = self.catalog.get(state.selected_card)
        if state.monthly_income is None:
            state.expected_slot = "monthly_income"
            self._say(f"Good choice - {card.name}. Before I prepare the request, what is your net monthly income? "
                      f"{card.issuer} asks for at least {inr(card.min_monthly_income)} "
                      f"{R.cite(card.clause(CLAUSE_NO['eligibility']))}.")
            return
        if not state.has_spend() or state.fee_tolerance is None:
            missing = state.missing_slots()
            state.expected_slot = missing[0]
            self._say(f"I'll need a couple more details for the request. {R.ask_slot(missing[0])}")
            return
        if not state.eligibility or state.eligibility.get("card_id") != card.card_id:
            try:
                elig = self.gateway.check_eligibility(card.card_id, state.monthly_income)
            except ServiceUnavailable as e:
                self._actions.append({"tool": "issuer.check_eligibility", "card_id": card.card_id, "ok": False,
                                      "error": str(e)})
                state.pending_failure = {"action": "eligibility", "card_id": card.card_id}
                self._say(f"I couldn't reach {e.issuer}'s eligibility service just now, so I can't confirm "
                          f"eligibility and nothing has been submitted. Say \"retry\" to try again, or pick "
                          f"another card.")
                return
            self._actions.append({"tool": "issuer.check_eligibility", "card_id": card.card_id, "ok": True,
                                  "eligible": elig["eligible"]})
            state.eligibility = elig
        elig = state.eligibility
        if not elig["eligible"]:
            self._say(f"{card.issuer} says you're not eligible for the {card.name}: it needs a net monthly income of "
                      f"{inr(elig['min_monthly_income'])} {R.cite(elig['clause_id'])} and you've told me "
                      f"{inr(elig['monthly_income'])}. I haven't submitted anything.")
            state.selected_card = None
            state.eligibility = None
            state.phase = "recommended"
            self._say("Here are the cards you do qualify for:")
            self._recommend(state)
            return
        state.phase = "awaiting_confirmation"
        state.expected_slot = None
        profile = self._profile(state)
        self._say(R.format_confirmation(card, state, score_card(card, profile), profile, elig))

    def _submit(self, state: DialogueState) -> None:
        card = self.catalog.get(state.selected_card)
        breakdown, _ = state.spend_breakdown()
        applicant = {"monthly_income": state.monthly_income, "monthly_spend": state.effective_total(),
                     "spend_breakdown": breakdown, "fee_tolerance": state.fee_tolerance}
        try:
            record = self.gateway.submit_application(state.session_id, card.card_id, applicant)
        except ServiceUnavailable as e:
            self._actions.append({"tool": "issuer.submit_application", "card_id": card.card_id, "ok": False,
                                  "error": str(e)})
            state.pending_failure = {"action": "submit", "card_id": card.card_id}
            self._say(f"{e.issuer}'s application service did not respond, so your request was NOT submitted and no "
                      f"reference was created. Your details are saved - say \"retry\" to try again, or choose "
                      f"another card.")
            return
        except (CardUnavailable, NotEligible, IssuerError) as e:
            self._actions.append({"tool": "issuer.submit_application", "card_id": card.card_id, "ok": False,
                                  "error": str(e)})
            state.phase = "recommended"
            state.selected_card = None
            self._say(f"The issuer rejected the request ({e}). Nothing was created. You can pick another card.")
            return
        self._actions.append({"tool": "issuer.submit_application", "card_id": card.card_id, "ok": True,
                              "app_id": record["app_id"], "duplicate": record.get("duplicate", False)})
        state.application = {"app_id": record["app_id"], "card_id": card.card_id, "status": record["status"],
                             "created_at": record["created_at"]}
        state.pending_failure = None
        state.phase = "completed"
        self._say(R.format_application(record, card, state))

    # ------------------------------------------------------ information tools
    def _card_info(self, state: DialogueState, card_id: str) -> None:
        card = self.catalog.get(card_id)
        state.focus_card = card_id
        profile = self._profile(state)
        score = score_card(card, profile) if profile is not None else None
        self._actions.append({"tool": "catalog.get", "card_id": card_id})
        self._say(R.format_card_info(card, score, profile))

    def _answer_term(self, state: DialogueState, card_id: Optional[str], query: str) -> None:
        card = self.catalog.get(card_id) if card_id else None
        hits = self.retriever.answer(query, card_id)
        self._actions.append({"tool": "terms.search", "card_id": card_id,
                              "hits": [(h.clause.clause_id, h.score) for h in hits]})
        if card:
            state.focus_card = card.card_id
        if not hits:
            where = f"the {card.name} terms" if card else "the card terms"
            self._say(f"I checked {where} and couldn't find anything on that, so I won't guess. The terms cover fees, "
                      f"fee waiver, rewards and caps, lounge access, forex markup, eligibility, interest/late fees "
                      f"and availability.")
        else:
            self._say(R.format_term_answer(hits, card, self.catalog))
        if state.phase == "awaiting_confirmation":
            self._say("Your request is still waiting - shall I submit it? (yes / no)")

    def _compare(self, state: DialogueState, card_ids: List[str]) -> None:
        cards = [self.catalog.get(c) for c in dict.fromkeys(card_ids)]
        profile = self._profile(state)
        scores = [score_card(c, profile) for c in cards] if (profile is not None and state.fee_tolerance is not None) else []
        self._actions.append({"tool": "catalog.compare", "cards": [c.card_id for c in cards]})
        self._say(R.format_comparison(scores, cards, profile))

    # --------------------------------------------------------------- intents
    def _on_provide_info(self, state: DialogueState, nlu: NLUResult) -> None:
        if state.pending_ambiguity and state.pending_ambiguity.get("purpose") == "amount_slot":
            return
        self._after_info(state)

    def _on_recommend(self, state: DialogueState, nlu: NLUResult) -> None:
        if getattr(self, "_rejected", False):
            return
        missing = state.missing_slots()
        if missing:
            need = {"monthly_spend": "your monthly spend", "spend_pattern": "where your spending goes",
                    "fee_tolerance": "your annual fee limit"}
            self._say("Happy to - I just need " + " and ".join(need[m] for m in missing) + " first.")
            state.expected_slot = missing[0]
            self._say(R.ask_slot(missing[0]))
            return
        if state.selected_card and state.phase in ("card_selected", "awaiting_confirmation"):
            state.selected_card = None
            state.eligibility = None
            state.phase = "recommended"
        self._recommend(state)

    def _on_select_card(self, state: DialogueState, nlu: NLUResult) -> None:
        if getattr(self, "_rejected", False):
            return
        card_id = self._resolve_card(state, nlu, "select")
        if card_id:
            self._select(state, card_id)

    def _on_card_info(self, state: DialogueState, nlu: NLUResult) -> None:
        card_id = self._resolve_card(state, nlu, "card_info")
        if card_id:
            self._card_info(state, card_id)
        elif not self._out:
            self._say("Which card would you like to know about? " + R.list_cards(self.catalog))

    def _on_ask_term(self, state: DialogueState, nlu: NLUResult) -> None:
        ent = nlu.entities
        if ent.card_mentions or ent.unknown_card or ent.ordinal is not None:
            card_id = self._resolve_card(state, nlu, "ask_term")
            if card_id is None:
                return
        else:
            card_id = state.focus_card or state.selected_card
        self._answer_term(state, card_id, nlu.query_text)

    def _on_compare(self, state: DialogueState, nlu: NLUResult) -> None:
        ent = nlu.entities
        ids: List[str] = []
        for m in ent.card_mentions:
            if len(m.card_ids) == 1:
                ids.append(m.card_ids[0])
            else:
                state.pending_ambiguity = {"purpose": "compare", "options": m.card_ids, "others": ids}
                listing = "; ".join(f"{i}) {self.catalog.get(c).name}" for i, c in enumerate(m.card_ids, 1))
                self._say(f"\"{m.alias}\" matches more than one card: {listing}. Which one should I compare?")
                return
        if ent.unknown_card and not ids:
            self._resolve_card(state, nlu, "compare")
            return
        ids = list(dict.fromkeys(ids))
        if len(ids) == 1 and state.focus_card and state.focus_card not in ids:
            ids.insert(0, state.focus_card)  # "compare it with Signature" -> the card we were just talking about
        if len(ids) < 2 and state.last_recommendation:
            for c in state.last_recommendation:
                if c not in ids:
                    ids.append(c)
                if len(ids) >= (2 if ent.card_mentions else 3):
                    break
        if len(ids) < 2:
            self._say("Which cards should I compare? For example: \"compare Voyager and Signature Travel\".")
            return
        self._compare(state, ids)

    def _on_affirm(self, state: DialogueState, nlu: NLUResult) -> None:
        if state.phase == "awaiting_confirmation" and state.selected_card:
            self._submit(state)
        elif state.pending_failure:
            self._on_retry(state, nlu)
        else:
            self._say("Okay. " + self._next_prompt(state))

    def _on_deny(self, state: DialogueState, nlu: NLUResult) -> None:
        if state.phase == "awaiting_confirmation":
            card = self.catalog.get(state.selected_card)
            state.selected_card = None
            state.eligibility = None
            state.phase = "recommended" if state.last_recommendation else "collecting"
            self._say(f"No problem - I have not submitted anything for the {card.name}. You can pick another card, "
                      f"change your details, or ask me about the terms"
                      + (". Say \"recommend\" if you'd like to see my suggestions." if not state.last_recommendation else "."))
        else:
            self._say("Okay. " + self._next_prompt(state))

    def _on_retry(self, state: DialogueState, nlu: NLUResult) -> None:
        failure = state.pending_failure
        if not failure:
            self._say("There's nothing to retry right now. " + self._next_prompt(state))
            return
        state.pending_failure = None
        if failure["action"] == "submit":
            state.selected_card = failure["card_id"]
            self._submit(state)
        else:
            state.selected_card = failure["card_id"]
            state.eligibility = None
            self._advance_application(state)

    def _on_check_application(self, state: DialogueState, nlu: NLUResult) -> None:
        app_id = nlu.entities.application_id or (state.application or {}).get("app_id")
        if not app_id:
            self._say("I don't see an application in this chat. If you have a reference, share it like "
                      "\"status of APP-20261130-1A2B3C\".")
            return
        record = self.gateway.get_application(app_id)
        self._actions.append({"tool": "issuer.get_application", "app_id": app_id, "found": bool(record)})
        if not record:
            self._say(f"I couldn't find any application with reference {app_id}. Please check the reference - it "
                      f"looks like APP-YYYYMMDD-XXXXXX.")
            return
        self._say(R.format_application_status(record))

    def _on_show_summary(self, state: DialogueState, nlu: NLUResult) -> None:
        self._say(R.format_summary(state, self.catalog))

    def _on_restart(self, state: DialogueState, nlu: NLUResult) -> None:
        fresh = DialogueState(session_id=state.session_id, turn_count=state.turn_count, expected_slot="monthly_spend")
        state.__dict__.update(fresh.__dict__)
        self._say("Okay, starting fresh - I've cleared everything you told me.\n\n" + R.GREETING)

    def _on_help(self, state: DialogueState, nlu: NLUResult) -> None:
        self._say(R.HELP)

    def _on_goodbye(self, state: DialogueState, nlu: NLUResult) -> None:
        if state.application:
            self._say(f"Thanks! Your reference is {state.application['app_id']} - keep it for any follow-up. Bye!")
        elif state.phase == "awaiting_confirmation":
            self._say("Okay - just so you know, the request was not submitted. Bye!")
        else:
            self._say("Thanks for chatting. Nothing was submitted on your behalf. Bye!")

    def _on_out_of_scope(self, state: DialogueState, nlu: NLUResult) -> None:
        self._say(R.OUT_OF_SCOPE)
        if state.turn_count > 1:
            self._say(self._next_prompt(state))

    def _on_greet(self, state: DialogueState, nlu: NLUResult) -> None:
        if state.turn_count <= 1 or not (state.has_spend() or state.fee_tolerance is not None):
            self._say(R.GREETING)
        else:
            self._say("Hello again! " + self._next_prompt(state))

    def _on_unknown(self, state: DialogueState, nlu: NLUResult) -> None:
        self._say("Sorry, I didn't quite get that. " + self._next_prompt(state)
                  + " (Type \"help\" to see what I can do.)")
