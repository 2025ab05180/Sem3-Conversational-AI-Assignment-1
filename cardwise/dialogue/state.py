"""Dialogue state for one conversation, plus slot validation.

The state is a plain dataclass so it can be serialised to JSON and stored in
SQLite between turns (the API is stateless; every request reloads the state).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from cardwise import config

PHASES = ["collecting", "recommended", "card_selected", "awaiting_confirmation", "completed"]


def inr(n: Optional[float]) -> str:
    """Indian digit grouping: 150000 -> 'Rs 1,50,000'."""
    if n is None:
        return "-"
    n = int(round(n))
    sign = "-" if n < 0 else ""
    s = str(abs(n))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        s = ",".join(groups + [tail])
    return f"{sign}Rs {s}"


def fee_label(value: Optional[int]) -> str:
    if value is None:
        return "-"
    if value == 0:
        return "no fee (lifetime-free only)"
    if value >= config.UNLIMITED_FEE:
        return "no limit"
    return f"up to {inr(value)} a year"


@dataclass
class DialogueState:
    session_id: str
    phase: str = "collecting"

    # slots
    monthly_spend: Optional[int] = None
    category_spend: Dict[str, int] = field(default_factory=dict)
    mentioned_categories: List[str] = field(default_factory=list)
    excluded_categories: List[str] = field(default_factory=list)
    general_pattern: bool = False
    fee_tolerance: Optional[int] = None
    wants_lounge: Optional[bool] = None
    monthly_income: Optional[int] = None

    # context
    expected_slot: Optional[str] = None
    last_updated_slot: Optional[str] = None
    last_turn_slots: List[str] = field(default_factory=list)
    last_recommendation: List[str] = field(default_factory=list)
    recommendation_signature: Optional[str] = None
    selected_card: Optional[str] = None
    focus_card: Optional[str] = None
    pending_ambiguity: Optional[Dict[str, Any]] = None
    eligibility: Optional[Dict[str, Any]] = None
    pending_failure: Optional[Dict[str, Any]] = None
    application: Optional[Dict[str, Any]] = None

    turn_count: int = 0
    change_log: List[str] = field(default_factory=list)

    # ---- persistence -------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DialogueState":
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    # ---- slot helpers -------------------------------------------------
    def has_spend(self) -> bool:
        return self.monthly_spend is not None or bool(self.category_spend)

    def has_pattern(self) -> bool:
        return bool(self.category_spend or self.mentioned_categories or self.general_pattern)

    def missing_slots(self) -> List[str]:
        missing = []
        if not self.has_spend():
            missing.append("monthly_spend")
        elif not self.has_pattern():
            missing.append("spend_pattern")
        if self.fee_tolerance is None:
            missing.append("fee_tolerance")
        return missing

    def effective_total(self) -> Optional[int]:
        explicit = sum(self.category_spend.values())
        if self.monthly_spend is None:
            return explicit or None
        return max(self.monthly_spend, explicit)

    def spend_breakdown(self) -> Tuple[Dict[str, int], List[str]]:
        """Monthly spend per category. Categories the user only named
        ("mostly dining and travel") share MENTIONED_CATEGORY_SHARE of the
        unexplained remainder; the rest goes to 'other'. Returns the breakdown
        and the list of categories whose amount was assumed."""
        total = self.effective_total() or 0
        breakdown = {c: v for c, v in self.category_spend.items() if c not in self.excluded_categories}
        remainder = max(total - sum(breakdown.values()), 0)
        assumed = [c for c in self.mentioned_categories if c not in breakdown and c not in self.excluded_categories]
        if assumed and remainder:
            each = int(round(remainder * config.MENTIONED_CATEGORY_SHARE / len(assumed) / 100.0)) * 100
            for c in assumed:
                breakdown[c] = each
            remainder -= each * len(assumed)
        if remainder > 0:
            breakdown["other"] = remainder
        return breakdown, assumed


# ---- validation -------------------------------------------------------
def validate_amount(slot: str, value: int) -> Tuple[bool, str]:
    if slot in ("monthly_spend",) or slot.startswith("cat:"):
        lo, hi = config.SPEND_RANGE
        if slot.startswith("cat:"):
            lo = 0
        if not lo <= value <= hi:
            return False, f"{inr(value)} a month doesn't look like a realistic card spend (I accept {inr(lo)} to {inr(hi)})."
    elif slot == "monthly_income":
        lo, hi = config.INCOME_RANGE
        if not lo <= value <= hi:
            return False, f"{inr(value)} a month is outside the income range I can work with ({inr(lo)} to {inr(hi)})."
    elif slot == "fee_tolerance":
        lo, hi = config.FEE_RANGE
        if value != config.UNLIMITED_FEE and not lo <= value <= hi:
            return False, f"An annual fee limit of {inr(value)} is outside the range of cards in our catalogue ({inr(lo)} to {inr(hi)})."
    return True, ""
