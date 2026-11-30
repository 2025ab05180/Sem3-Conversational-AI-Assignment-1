"""Loads the fixed card catalogue and exposes typed access to it."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from cardwise.config import CATALOG_PATH


@dataclass(frozen=True)
class Card:
    card_id: str
    name: str
    issuer: str
    network: str
    aliases: Tuple[str, ...]
    joining_fee: int
    annual_fee: int
    fee_waiver_annual_spend: Optional[int]
    rewards: Dict[str, Dict[str, Optional[float]]]
    lounge_domestic: int
    lounge_international: int
    forex_markup: float
    min_monthly_income: int
    interest_rate_monthly: float
    status: str

    @property
    def is_open(self) -> bool:
        return self.status == "open"

    @property
    def lifetime_free(self) -> bool:
        return self.joining_fee == 0 and self.annual_fee == 0

    @property
    def lounge_total(self) -> int:
        return self.lounge_domestic + self.lounge_international

    def rate(self, category: str) -> float:
        # international spend earns the base ("other") rate; markup is handled separately
        key = "other" if category == "international" else category
        return float(self.rewards.get(key, self.rewards["other"])["rate"] or 0.0)

    def cap(self, category: str) -> Optional[int]:
        key = "other" if category == "international" else category
        return self.rewards.get(key, self.rewards["other"]).get("monthly_cap")

    def clause(self, n: int) -> str:
        """Clause ids follow <CARD_ID>-<n>, see data/card_terms.json."""
        return f"{self.card_id}-{n}"


# Clause numbers per section, shared by every card in card_terms.json
CLAUSE_NO = {
    "fees": 1, "fee_waiver": 2, "rewards": 3, "reward_caps": 4, "lounge": 5,
    "forex": 6, "eligibility": 7, "charges": 8, "availability": 9,
}


def normalise_alias(text: str) -> str:
    text = text.lower().replace("&", " and ")
    return re.sub(r"\s+", " ", text).strip()


class Catalog:
    def __init__(self, path: Path = CATALOG_PATH):
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        self.version = raw.get("version", "unknown")
        self.cards: Dict[str, Card] = {}
        for c in raw["cards"]:
            c = dict(c)
            c["aliases"] = tuple(c.get("aliases", []))
            self.cards[c["card_id"]] = Card(**c)
        self._alias_index = self._build_alias_index()

    def get(self, card_id: Optional[str]) -> Optional[Card]:
        if not card_id:
            return None
        return self.cards.get(card_id.upper())

    def all(self, open_only: bool = False) -> List[Card]:
        cards = list(self.cards.values())
        return [c for c in cards if c.is_open] if open_only else cards

    def issuers(self) -> List[str]:
        return sorted({c.issuer for c in self.cards.values()})

    def _build_alias_index(self) -> List[Tuple[str, List[str]]]:
        index: Dict[str, set] = {}

        def add(alias: str, card_id: str):
            index.setdefault(normalise_alias(alias), set()).add(card_id)

        for card in self.cards.values():
            add(card.name, card.card_id)
            for a in card.aliases:
                add(a, card.card_id)
            # issuer short name ("orion") deliberately maps to all of its cards,
            # which is what lets the dialogue manager detect ambiguous references
            add(card.issuer.split()[0], card.card_id)
            if "platinum" in card.name.lower():
                add("platinum", card.card_id)
        # longest alias first so "orion voyager" wins over "orion"
        return sorted(((a, sorted(ids)) for a, ids in index.items()), key=lambda x: -len(x[0]))

    @property
    def alias_index(self) -> List[Tuple[str, List[str]]]:
        return self._alias_index
