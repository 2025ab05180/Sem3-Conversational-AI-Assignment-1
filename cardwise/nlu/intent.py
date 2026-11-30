"""Intent classification.

Two layers:
1. High-precision rules (regex cues + extracted entities). These cover the
   phrasing we saw in our own test conversations and are easy to debug.
2. A TF-IDF nearest-neighbour classifier trained on data/intent_examples.json.
   It only runs when no rule fires, and it must clear a similarity threshold,
   otherwise the intent is "unknown" and the bot asks the user to rephrase.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from cardwise.config import INTENT_EXAMPLES_PATH
from cardwise.nlu.entities import Entities

INTENTS = ["greet", "provide_info", "recommend", "compare", "ask_term", "card_info", "select_card", "affirm",
           "deny", "check_application", "show_summary", "restart", "retry", "help", "goodbye", "out_of_scope",
           "unknown"]

OUT_OF_SCOPE_RES = [
    r"\bbook (?:a |an |my |the )?(?:flight|hotel|ticket|cab|table|train)",
    r"\bcredit score\b|\bcibil\b",
    r"\bloans?\b|\bmortgage\b",
    r"\b(?:stocks?|shares|mutual funds?|crypto|bitcoin|investment|invest)\b",
    r"\bweather\b",
    r"\b(?:account|bank) balance\b|\bmy balance\b|\boutstanding\b",
    r"\b(?:increase|raise|enhance|reduce) (?:my |the )?(?:credit )?limit\b|\bcredit limit\b",
    r"\bblock (?:my |the )?card\b|\blost my card\b|\bstolen\b|\bfraud\b",
    r"\bpay (?:my |the )?(?:credit card )?bill\b",
    r"\bstatement\b|\b(?:reset|change) (?:my )?(?:pin|password)\b",
    r"\bdebit card\b|\binsurance policy\b|\bfixed deposit\b",
]
# small-talk topics; only out of scope when the user is not asking about a specific card
SOFT_OUT_OF_SCOPE_RE = re.compile(r"\b(joke|recipe|movie|cricket|song|poem)\b")
COMPARE_RE = re.compile(r"\bcompare\b|\bcomparison\b|\bvs\.?\b|\bversus\b|\bdifference between\b|\bwhich is better\b|"
                        r"\bbetter than\b|\bside by side\b")
RECOMMEND_RE = re.compile(r"\b(recommend|recommendation|recommendations|suggest|suggestion|suggestions|which card|"
                          r"what card|best card|best option|best options|show me(?: the)?(?: my)? (?:cards|options)|"
                          r"what should i (?:get|take|choose)|help me (?:choose|pick|find)|find me a card|"
                          r"what are my options|any options)\b")
SELECT_RE = re.compile(r"\b(apply|applying|go with|go for|i'?ll take|i will take|take the|choose|chose|pick|select|"
                       r"sign me up|get me|i want the|i'?d like the|i would like the|let'?s go with|proceed with|"
                       r"i'?ll go|want to get|want that one|that one|this one)\b")
QUESTION_START_RE = re.compile(r"^\s*(what|whats|what's|how|does|do|is|are|can|will|which|when|tell me|explain|any|"
                               r"is there|what is|could you tell)\b")
TERM_KW_RE = re.compile(r"\b(fee|fees|interest|late|penalty|lounges?|forex|markup|foreign|international|abroad|"
                        r"rewards?|cashback|points|value[- ]back|caps?|capped|waiver|waived|waive|eligib\w*|"
                        r"minimum income|min income|income requirement|apr|finance charges?|cash advance|atm|"
                        r"withdraw\w*|joining|network|rupay|visa|mastercard|surcharge|rent|wallet|exclusions?|"
                        r"available|availability|open for)\b")
CARD_INFO_RE = re.compile(r"\b(tell me (?:more )?about|details (?:of|on|about)|more about|info(?:rmation)? (?:on|about)|"
                          r"describe|what about|how about|what is the|what's the|explain)\b")
GREET_RE = re.compile(r"^\s*(hi|hello|hey|hii+|good (?:morning|afternoon|evening)|namaste|greetings)\b")
GOODBYE_RES = [r"^\s*(bye|goodbye|see you|exit|quit)\b", r"\b(that'?s all|thats all|nothing else|i'?m done|im done)\b",
               r"^\s*(thanks|thank you|thx)(?: a lot| so much)?[.! ]*(?:bye)?[.! ]*$"]
RULES: List[Tuple[str, List[str]]] = [
    ("check_application", [r"\bapp-\d", r"\b(?:application|app) status\b", r"\bstatus of (?:my |the )?application\b",
                           r"\btrack (?:my )?application\b", r"\bcheck (?:my |the )?application\b"]),
    ("restart", [r"\b(start over|restart|reset|begin again|new conversation|start again|start afresh)\b"]),
    ("retry", [r"^\s*(retry|try again|please try again|try once more)\b"]),
    ("goodbye", GOODBYE_RES),
    ("help", [r"^\s*help\s*[.!?]*$", r"^\s*help\s+please\b", r"\bwhat can you do\b", r"\bhow does this work\b",
              r"\bwhat do you do\b", r"\bwhat can i ask\b"]),
    ("show_summary", [r"\b(summary|summarise|summarize|what do you have so far|my details|my profile|recap|"
                      r"what have i told you)\b"]),
]


@dataclass
class IntentResult:
    name: str
    confidence: float
    source: str  # rule | model | fallback


def _tok(text: str) -> List[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


class ExampleIntentModel:
    """1-nearest-neighbour over TF-IDF vectors of labelled example utterances."""

    THRESHOLD = 0.45

    def __init__(self, path: Path = INTENT_EXAMPLES_PATH):
        data: Dict[str, List[str]] = json.loads(Path(path).read_text(encoding="utf-8"))["intents"]
        self.examples: List[Tuple[str, List[str]]] = [(intent, _tok(u)) for intent, utts in data.items() for u in utts]
        df: Counter = Counter()
        for _, toks in self.examples:
            df.update(set(toks))
        n = len(self.examples)
        self.idf = {t: math.log((1 + n) / (1 + f)) + 1 for t, f in df.items()}
        self.vectors = [(intent, self._vec(toks)) for intent, toks in self.examples]

    def _vec(self, toks: List[str]) -> Dict[str, float]:
        tf = Counter(toks)
        v = {t: c * self.idf.get(t, 0.0) for t, c in tf.items() if t in self.idf}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    def predict(self, text: str) -> Tuple[str, float]:
        q = self._vec(_tok(text))
        best_intent, best = "unknown", 0.0
        for intent, v in self.vectors:
            sim = sum(w * v.get(t, 0.0) for t, w in q.items())
            if sim > best:
                best_intent, best = intent, sim
        return best_intent, round(best, 3)


class IntentClassifier:
    def __init__(self, model: Optional[ExampleIntentModel] = None):
        self.model = model or ExampleIntentModel()

    def classify(self, norm: str, work: str, ent: Entities) -> IntentResult:
        if not norm.strip():
            return IntentResult("unknown", 1.0, "rule")
        if ent.application_id:
            return IntentResult("check_application", 1.0, "rule")
        for name, patterns in RULES:
            if any(re.search(p, work) for p in patterns):
                return IntentResult(name, 0.95, "rule")
        if any(re.search(p, work) for p in OUT_OF_SCOPE_RES):
            return IntentResult("out_of_scope", 0.9, "rule")

        is_question = "?" in norm or bool(QUESTION_START_RE.search(norm))
        has_card = bool(ent.card_mentions) or bool(ent.unknown_card)
        if SOFT_OUT_OF_SCOPE_RE.search(work) and not has_card:
            return IntentResult("out_of_scope", 0.85, "rule")

        if re.search(r"^\s*what if\b", work):
            return IntentResult("provide_info" if ent.has_slot_info() else "recommend", 0.9, "rule")
        if COMPARE_RE.search(work):
            return IntentResult("compare", 0.9, "rule")
        if is_question and TERM_KW_RE.search(work) and not RECOMMEND_RE.search(work):
            return IntentResult("ask_term", 0.85, "rule")
        if RECOMMEND_RE.search(work):
            return IntentResult("recommend", 0.9, "rule")
        if SELECT_RE.search(work) and (has_card or ent.ordinal is not None or re.search(r"\b(it|this|that)\b", work)):
            return IntentResult("select_card", 0.9, "rule")
        # a yes/no question about a named card that isn't a "tell me about" request goes to the terms
        # search, which will say "not in the terms" instead of guessing
        if has_card and is_question and not CARD_INFO_RE.search(norm) and re.search(
                r"^\s*(does|do|is|are|can|will|has|have)\b", norm):
            return IntentResult("ask_term", 0.75, "rule")
        if ent.affirm:
            return IntentResult("affirm", 0.9, "rule")
        if ent.deny:
            return IntentResult("deny", 0.9, "rule")
        if has_card and (CARD_INFO_RE.search(norm) or len(work.split()) <= 3 or is_question):
            return IntentResult("card_info", 0.8, "rule")
        if ent.has_slot_info():
            return IntentResult("provide_info", 0.85, "rule")
        if ent.ordinal is not None:
            return IntentResult("select_card", 0.8, "rule")
        if has_card:
            return IntentResult("card_info", 0.6, "rule")
        if GREET_RE.search(work):
            return IntentResult("greet", 0.9, "rule")

        intent, score = self.model.predict(work)
        if score >= ExampleIntentModel.THRESHOLD:
            return IntentResult(intent, score, "model")
        return IntentResult("unknown", score, "fallback")
