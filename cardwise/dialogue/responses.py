"""Template-based response generation.

All numbers shown to the user are taken from the catalogue / scoring objects,
and every factual claim about a card carries a clause id in square brackets so
the user (and the evaluator) can check it against data/card_terms.json.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional

from cardwise import config
from cardwise.dialogue.state import DialogueState, fee_label, inr
from cardwise.knowledge.catalog import CLAUSE_NO, Card, Catalog
from cardwise.knowledge.recommender import CardScore, RecommendationResult, SpendProfile, fee_waived_for
from cardwise.knowledge.retriever import Hit
from cardwise.nlu.entities import CATEGORY_LABEL


def cite(*clause_ids: str) -> str:
    return "[" + ", ".join(clause_ids) + "]"


def pct(x: float) -> str:
    return ("%g" % x) + "%"


GREETING = ("Hi, I'm CardWise. I help you pick a credit card from our partner catalogue (10 cards from 4 banks) "
            "and can file a pre-approval request for the one you choose.\n"
            "To start, tell me roughly how much you spend on cards in a month, where most of it goes, "
            "and how much annual fee you are OK with. For example: \"I spend about 40k a month, mostly on "
            "dining and travel, and I'd pay up to 1,500 a year as fee.\"")

HELP = ("Here's what I can do:\n"
        "  - recommend cards from the catalogue based on your monthly spend, where it goes and your fee limit\n"
        "  - answer questions about any card's terms (fees, waiver, rewards, caps, lounge, forex, eligibility, "
        "late fee and interest), with the clause I used\n"
        "  - compare two or three cards side by side\n"
        "  - check your eligibility and submit a mock pre-approval request, then look it up by reference\n"
        "You can change any detail at any time (\"actually make the fee limit 500\"). "
        "Type \"summary\" to see what I have noted, or \"start over\" to reset.")

OUT_OF_SCOPE = ("Sorry, that's outside what I can help with. I only advise on the credit cards in our catalogue and "
                "file pre-approval requests for them - I can't look up accounts, balances, credit scores, loans, "
                "or do bookings. For those, please contact your bank directly.")

SLOT_QUESTIONS = {
    "monthly_spend": "Roughly how much do you spend on your card in a typical month? (e.g. \"around 30k\")",
    "spend_pattern": ("Where does most of that go? Pick any of: dining, groceries, travel, fuel, online shopping, "
                      "bills/utilities, international - or give amounts like \"10k dining, 5k fuel\". "
                      "If it's spread evenly, just say so."),
    "fee_tolerance": ("How much annual fee are you comfortable with? You can say an amount (\"up to 1,000\"), "
                      "\"no fee\", or \"fee doesn't matter\"."),
    "monthly_income": "What is your net monthly income? The issuer needs it to check eligibility.",
}


def ask_slot(slot: str) -> str:
    return SLOT_QUESTIONS[slot]


def describe_breakdown(breakdown: Dict[str, int], assumed: Iterable[str]) -> str:
    assumed = set(assumed)
    order = sorted(breakdown.items(), key=lambda kv: (kv[0] == "other", -kv[1]))
    parts = [f"{CATEGORY_LABEL.get(c, c)} {inr(v)}{'*' if c in assumed else ''}" for c, v in order if v > 0]
    return ", ".join(parts)


def profile_line(state: DialogueState) -> str:
    breakdown, assumed = state.spend_breakdown()
    line = f"{inr(state.effective_total())} a month ({describe_breakdown(breakdown, assumed)}), fee limit: {fee_label(state.fee_tolerance)}"
    if state.wants_lounge is not None:
        line += ", lounge access: " + ("wanted" if state.wants_lounge else "not needed")
    if state.monthly_income is not None:
        line += f", income {inr(state.monthly_income)}/month"
    return line


def fee_line(card: Card, profile: Optional[SpendProfile]) -> str:
    c1, c2 = card.clause(CLAUSE_NO["fees"]), card.clause(CLAUSE_NO["fee_waiver"])
    if card.lifetime_free:
        return f"Lifetime free - no joining or annual fee {cite(c1)}"
    txt = f"Joining fee {inr(card.joining_fee)}, annual fee {inr(card.annual_fee)}"
    if card.fee_waiver_annual_spend:
        txt += f" (waived at {inr(card.fee_waiver_annual_spend)} yearly spend)"
        if profile is not None:
            if fee_waived_for(card, profile.annual_spend):
                txt += f" - your yearly spend of {inr(profile.annual_spend)} qualifies for the waiver"
            else:
                txt += f" - your yearly spend of {inr(profile.annual_spend)} is below that, so the fee applies"
    return f"{txt} {cite(c1, c2)}"


def reward_lines(score: CardScore, limit: int = 2) -> List[str]:
    card = score.card
    out = []
    shown = [l for l in score.reward_lines if l.category != "other" and l.monthly_value > 0][:limit]
    if not shown:
        shown = score.reward_lines[:1]
    for l in shown:
        label = CATEGORY_LABEL.get(l.category, l.category)
        if l.category == "international":
            label = "international (earns the base rate)"
        txt = f"{label}: {pct(l.rate)} back"
        clauses = [card.clause(CLAUSE_NO["rewards"])]
        if l.cap:
            txt += f", capped at {inr(l.cap)}/month"
            clauses.append(card.clause(CLAUSE_NO["reward_caps"]))
        txt += f" -> about {inr(l.monthly_value)}/month on your {inr(l.monthly_spend)}"
        if l.capped:
            txt += " (cap reached)"
        out.append(f"{txt} {cite(*clauses)}")
    return out


def lounge_line(card: Card) -> str:
    c = card.clause(CLAUSE_NO["lounge"])
    if not card.lounge_total:
        return f"No airport lounge access {cite(c)}"
    txt = f"{card.lounge_domestic} domestic"
    if card.lounge_international:
        txt += f" + {card.lounge_international} international"
    return f"{txt} lounge visits a year {cite(c)}"


def format_recommendations(result: RecommendationResult, profile: SpendProfile, state: DialogueState,
                           previous_top: Optional[str], catalog: Catalog) -> str:
    lines = []
    if previous_top and result.top and previous_top != result.top[0].card.card_id:
        prev = catalog.get(previous_top)
        lines.append(f"Updated recommendation - your top pick changes from {prev.name if prev else previous_top} "
                     f"to {result.top[0].card.name}.")
    elif previous_top:
        lines.append("Updated recommendation with your new details:")
    lines.append(f"Based on: {profile_line(state)}")
    if profile.assumed_categories:
        lines.append(f"(* assumed split: {int(config.MENTIONED_CATEGORY_SHARE * 100)}% of your unexplained spend shared "
                     f"across the categories you named - give me actual amounts for a sharper estimate)")
    lines.append("")
    for i, s in enumerate(result.top, 1):
        c = s.card
        lines.append(f"{i}. {c.name} ({c.issuer}, {c.network}) - estimated net value {inr(s.net_value)} a year")
        for r in reward_lines(s):
            lines.append(f"   - {r}")
        lines.append(f"   - {fee_line(c, profile)}")
        if profile.wants_lounge:
            lines.append(f"   - {lounge_line(c)} (valued at {inr(s.lounge_value)} in the estimate)")
        if s.forex_cost:
            lines.append(f"   - Forex markup {pct(c.forex_markup)} costs you about {inr(s.forex_cost)} a year "
                         f"{cite(c.clause(CLAUSE_NO['forex']))}")
    lines.append(exclusion_note(result))
    lines.append("Say \"apply for the first one\", ask about any card (\"what's the late fee on the second one?\"), "
                 "or tell me if anything changes.")
    return "\n".join(l for l in lines if l is not None)


def exclusion_note(result: RecommendationResult) -> Optional[str]:
    if not result.excluded:
        return None
    groups: Dict[str, List[str]] = {}
    for e in result.excluded:
        groups.setdefault(e.reason, []).append(f"{e.card.name} {cite(e.clause_id)}")
    label = {"paused": "not taking applications", "fee": "over your fee limit", "income": "above your income",
             "lounge": "no lounge access"}
    parts = [f"{label[k]}: {', '.join(v)}" for k, v in groups.items()]
    return "Left out - " + "; ".join(parts) + "."


def format_no_match(result: RecommendationResult, alternatives: List[CardScore], state: DialogueState) -> str:
    lines = [f"None of the open cards fit all of your requirements ({profile_line(state)})."]
    note = exclusion_note(result)
    if note:
        lines.append(note)
    if alternatives:
        lines.append("Closest options if you relax a requirement:")
        for s in alternatives:
            lines.append(f"  - {s.card.name}: {fee_line(s.card, None)}; " +
                         (lounge_line(s.card) + "; " if state.wants_lounge else "") +
                         f"estimated net value {inr(s.net_value)} a year")
    lines.append("Would you like to raise your fee limit" + (" or drop the lounge requirement" if state.wants_lounge else "")
                 + "? Just tell me the new value.")
    return "\n".join(lines)


def format_card_info(card: Card, score: Optional[CardScore], profile: Optional[SpendProfile]) -> str:
    rates = sorted(((k, v["rate"]) for k, v in card.rewards.items() if v["rate"]), key=lambda kv: -kv[1])
    rate_txt = ", ".join(f"{CATEGORY_LABEL.get(k, k)} {pct(r)}" for k, r in rates[:4])
    caps = [f"{CATEGORY_LABEL.get(k, k)} {inr(v['monthly_cap'])}/month" for k, v in card.rewards.items() if v["monthly_cap"]]
    lines = [f"{card.name} - {card.issuer}, {card.network}",
             f"  - {fee_line(card, profile)}",
             f"  - Value-back: {rate_txt} {cite(card.clause(CLAUSE_NO['rewards']))}"]
    if caps:
        lines.append(f"  - Caps: {', '.join(caps)} {cite(card.clause(CLAUSE_NO['reward_caps']))}")
    lines.append(f"  - {lounge_line(card)}")
    lines.append(f"  - Forex markup {pct(card.forex_markup)} {cite(card.clause(CLAUSE_NO['forex']))}")
    lines.append(f"  - Minimum net monthly income {inr(card.min_monthly_income)} {cite(card.clause(CLAUSE_NO['eligibility']))}")
    if not card.is_open:
        lines.append(f"  - Currently NOT accepting new applications {cite(card.clause(CLAUSE_NO['availability']))}")
    if score is not None:
        lines.append(f"  - For your spending, estimated net value {inr(score.net_value)} a year")
    return "\n".join(lines)


def format_comparison(scores: List[CardScore], cards: List[Card], profile: Optional[SpendProfile]) -> str:
    by_id = {s.card.card_id: s for s in scores}
    lines = ["Side-by-side comparison:"]
    for c in cards:
        s = by_id.get(c.card_id)
        best = sorted(((k, v["rate"]) for k, v in c.rewards.items() if v["rate"]), key=lambda kv: -kv[1])[:2]
        best_txt = ", ".join(f"{CATEGORY_LABEL.get(k, k)} {pct(r)}" for k, r in best)
        lines.append(f"* {c.name}")
        lines.append(f"    fees: {fee_line(c, profile)}")
        lines.append(f"    best rates: {best_txt} {cite(c.clause(CLAUSE_NO['rewards']))}")
        lines.append(f"    lounge: {lounge_line(c)}")
        lines.append(f"    forex: {pct(c.forex_markup)} {cite(c.clause(CLAUSE_NO['forex']))}; "
                     f"min income {inr(c.min_monthly_income)} {cite(c.clause(CLAUSE_NO['eligibility']))}")
        if not c.is_open:
            lines.append(f"    note: not accepting new applications {cite(c.clause(CLAUSE_NO['availability']))}")
        if s is not None:
            lines.append(f"    estimated net value for you: {inr(s.net_value)} a year")
    if scores and len(scores) >= 2:
        winner = max(scores, key=lambda s: s.net_value)
        lines.append(f"On your numbers, {winner.card.name} comes out ahead.")
    elif profile is None:
        lines.append("Tell me your monthly spend and fee limit and I'll work out which one is better for you.")
    return "\n".join(lines)


def format_term_answer(hits: List[Hit], card: Optional[Card], catalog: Catalog) -> str:
    if card is not None:
        h = hits[0]
        lines = [f"From the {card.name} terms, \"{h.clause.title}\":", f"  {h.clause.text} {cite(h.clause.clause_id)}"]
        if len(hits) > 1 and hits[1].score >= hits[0].score * 0.8:
            h2 = hits[1]
            lines.append(f"Related, \"{h2.clause.title}\": {h2.clause.text} {cite(h2.clause.clause_id)}")
        return "\n".join(lines)
    lines = ["Here's what the card terms say:"]
    for h in hits:
        c = catalog.get(h.clause.card_id)
        lines.append(f"  - {c.name}, \"{h.clause.title}\": {h.clause.text} {cite(h.clause.clause_id)}")
    lines.append("Name a card if you want the answer for a specific one.")
    return "\n".join(lines)


def format_confirmation(card: Card, state: DialogueState, score: CardScore, profile: SpendProfile,
                        eligibility: dict) -> str:
    lines = [f"Here is the pre-approval request I'll send to {card.issuer} (mock issuer API):",
             f"  - Card: {card.name} ({card.network})",
             f"  - {fee_line(card, profile)}",
             f"  - Eligibility checked with {card.issuer}: income {inr(eligibility['monthly_income'])}/month vs "
             f"minimum {inr(eligibility['min_monthly_income'])} -> eligible {cite(eligibility['clause_id'])}",
             f"  - Your profile: {profile_line(state)}",
             f"  - Estimated net value for you: {inr(score.net_value)} a year",
             "Shall I submit it? (yes / no)"]
    return "\n".join(lines)


def format_application(record: dict, card: Card, state: DialogueState) -> str:
    if record.get("duplicate"):
        head = (f"You already have a request for {card.name} from this chat, so I did not create a second one. "
                f"Existing reference: {record['app_id']}.")
    else:
        head = f"Done - {card.issuer} accepted the request. Your reference is {record['app_id']}."
    lines = [head,
             "Summary you can keep:",
             f"  - Reference: {record['app_id']} (status {record['status']}, decision {record['decision']})",
             f"  - Card: {card.name}, {card.issuer}",
             f"  - {fee_line(card, None)}",
             f"  - Next step: {record['next_step']}",
             f"  - Details used: {profile_line(state)}",
             f"You can check it any time by asking \"status of {record['app_id']}\"."]
    return "\n".join(lines)


def format_application_status(record: dict) -> str:
    return (f"Application {record['app_id']}: {record['card_name']} with {record['issuer']} - status {record['status']}, "
            f"decision {record['decision']}. Submitted {record['created_at']} (UTC). Next step: {record['next_step']}.")


def format_summary(state: DialogueState, catalog: Catalog) -> str:
    lines = ["Here's what I have so far:"]
    if state.has_spend():
        breakdown, assumed = state.spend_breakdown()
        lines.append(f"  - Monthly spend: {inr(state.effective_total())} ({describe_breakdown(breakdown, assumed)})")
    else:
        lines.append("  - Monthly spend: not given yet")
    lines.append(f"  - Fee limit: {fee_label(state.fee_tolerance) if state.fee_tolerance is not None else 'not given yet'}")
    if state.wants_lounge is not None:
        lines.append(f"  - Lounge access: {'wanted' if state.wants_lounge else 'not needed'}")
    lines.append(f"  - Monthly income: {inr(state.monthly_income) if state.monthly_income else 'not given yet'}")
    if state.last_recommendation:
        names = [catalog.get(c).name for c in state.last_recommendation]
        lines.append("  - Last recommendation: " + ", ".join(f"{i}) {n}" for i, n in enumerate(names, 1)))
    if state.selected_card:
        lines.append(f"  - Selected card: {catalog.get(state.selected_card).name}")
    if state.application:
        lines.append(f"  - Application: {state.application['app_id']} ({state.application['status']})")
    if state.change_log:
        lines.append("  - Changes you made: " + "; ".join(state.change_log[-5:]))
    return "\n".join(lines)


def list_cards(catalog: Catalog) -> str:
    return ", ".join(c.name for c in catalog.all())
