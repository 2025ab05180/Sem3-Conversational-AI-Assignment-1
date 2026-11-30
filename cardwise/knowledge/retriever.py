"""Okapi BM25 retrieval over the synthetic card terms (MITC) clauses.

Written from scratch instead of pulling in a search library: the corpus is ~90
short clauses, BM25 is fully transparent (we can print why a clause scored),
and it gives the bot a clean "not found" signal through the score threshold,
which is what stops it from making up terms that are not in the document.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from cardwise.config import TERMS_PATH

STOPWORDS = set("""
a an the is are was were be been of on in to for with and or by at as it its this that these those
what whats which who how do does did can could will would should shall may might i me my we our you your
there their them they if any some much many about tell please card cards credit get got have has having
from than then also just so very there's what's whats is there give gives given me
first second third last top one option options choice
""".split())

# Query-side expansion: user wording -> wording used in the terms document
SYNONYMS: Dict[str, List[str]] = {
    "late": ["late", "payment"],
    "interest": ["finance", "charges", "revolving"],
    "apr": ["finance", "charges"],
    "forex": ["foreign", "currency", "markup"],
    "international": ["foreign", "currency", "outside", "india", "international"],
    "abroad": ["foreign", "currency", "outside", "india"],
    "overseas": ["foreign", "currency", "outside", "india"],
    "lounge": ["lounge", "airport"],
    "lounges": ["lounge", "airport"],
    "cashback": ["value", "back", "earn"],
    "reward": ["value", "back", "earn"],
    "rewards": ["value", "back", "earn"],
    "points": ["value", "back", "earn"],
    "cap": ["capped", "cap", "month"],
    "limit": ["capped", "cap"],
    "waive": ["waived", "waiver"],
    "waiver": ["waived", "waiver"],
    "eligible": ["eligibility", "income", "minimum"],
    "eligibility": ["eligibility", "income", "minimum"],
    "salary": ["income", "minimum"],
    "income": ["income", "minimum"],
    "atm": ["cash", "advance", "withdrawn"],
    "withdraw": ["cash", "advance", "withdrawn"],
    "withdrawal": ["cash", "advance", "withdrawn"],
    "available": ["availability", "open", "paused", "applications"],
    "availability": ["availability", "open", "paused", "applications"],
    "apply": ["applications", "open", "paused"],
    "renewal": ["annual", "fee"],
    "yearly": ["annual"],
    "petrol": ["fuel"],
    "surcharge": ["fuel", "surcharge"],
    "rent": ["rent", "excluded"],
    "wallet": ["wallet", "excluded"],
    "penalty": ["late", "payment", "fee"],
}


def stem(tok: str) -> str:
    if len(tok) > 5 and tok.endswith("ing"):
        return tok[:-3]
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith("ed"):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


@dataclass
class Clause:
    clause_id: str
    card_id: str
    section: str
    title: str
    text: str


@dataclass
class Hit:
    clause: Clause
    score: float
    coverage: float = 1.0  # share of the user's content words found in the clause


class TermsRetriever:
    MIN_SCORE = 2.0      # below this we say "not in the terms" rather than guess
    MIN_COVERAGE = 0.5   # and at least half the content words must be found

    def __init__(self, path: Path = TERMS_PATH, extra_stopwords: Iterable[str] = (), k1: float = 1.5, b: float = 0.75):
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        self.clauses: List[Clause] = [Clause(**{k: c[k] for k in ("clause_id", "card_id", "section", "title", "text")})
                                      for c in raw["clauses"]]
        self.by_id: Dict[str, Clause] = {c.clause_id: c for c in self.clauses}
        self.stop = STOPWORDS | {w.lower() for w in extra_stopwords}
        self.k1, self.b = k1, b
        self.docs = [self._tokens(f"{c.title} {c.text}") for c in self.clauses]
        self.tf = [Counter(d) for d in self.docs]
        self.avgdl = sum(len(d) for d in self.docs) / max(len(self.docs), 1)
        df: Counter = Counter()
        for d in self.docs:
            df.update(set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def _tokens(self, text: str, expand: bool = False) -> List[str]:
        words = re.findall(r"[a-z0-9]+", text.lower())
        out: List[str] = []
        for w in words:
            if w in self.stop:
                continue
            for x in (SYNONYMS.get(w, [w]) if expand else [w]):
                if x not in self.stop:
                    out.append(stem(x))
        return out

    def get_clause(self, clause_id: str) -> Optional[Clause]:
        return self.by_id.get(clause_id)

    def clauses_for(self, card_id: str) -> List[Clause]:
        return [c for c in self.clauses if c.card_id == card_id]

    def search(self, query: str, card_id: Optional[str] = None, top_k: int = 3) -> List[Hit]:
        q = self._tokens(query, expand=True)
        if not q:
            return []
        # each original content word with the stems it expands to, for the coverage check
        words = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if w not in self.stop]
        expansions = [{stem(x) for x in SYNONYMS.get(w, [w]) if x not in self.stop} or {stem(w)} for w in words]
        hits: List[Hit] = []
        for i, clause in enumerate(self.clauses):
            if card_id and clause.card_id != card_id:
                continue
            tf, dl = self.tf[i], len(self.docs[i])
            score = 0.0
            for t in set(q):
                f = tf.get(t, 0)
                if not f:
                    continue
                score += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            if score > 0:
                covered = sum(1 for e in expansions if any(tf.get(t) for t in e))
                hits.append(Hit(clause, round(score, 3), round(covered / max(len(expansions), 1), 2)))
        hits.sort(key=lambda h: (-h.score, h.clause.clause_id))
        return hits[:top_k]

    def answer(self, query: str, card_id: Optional[str] = None, top_k: int = 3) -> List[Hit]:
        """Hits that clear both the score and the coverage threshold."""
        return [h for h in self.search(query, card_id, top_k)
                if h.score >= self.MIN_SCORE and h.coverage >= self.MIN_COVERAGE]
