"""Rule-based scoring of catalogue cards against a user's spend profile.

The score is an estimate of net annual value in rupees:
    value-back earned (after monthly caps)
  + lounge value (only if the user asked for lounge access)
  - foreign-currency markup on international spend
  - annual fee that would actually be charged (after spend-based waiver)
Every number used comes from the catalogue, and each explanation line carries the
clause id from card_terms.json that states that number.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from cardwise import config
from cardwise.knowledge.catalog import CLAUSE_NO, Card, Catalog


@dataclass
class SpendProfile:
    monthly: Dict[str, int]                 # category -> Rs per month, includes "other"
    total: int                              # Rs per month
    fee_tolerance: int                      # max annual fee the user accepts
    wants_lounge: Optional[bool] = None
    monthly_income: Optional[int] = None
    assumed_categories: List[str] = field(default_factory=list)

    @property
    def annual_spend(self) -> int:
        return self.total * 12

    def signature(self) -> str:
        """Used by the dialogue manager to detect that the profile changed."""
        parts = sorted(self.monthly.items())
        return f"{parts}|{self.fee_tolerance}|{self.wants_lounge}|{self.monthly_income}"


@dataclass
class RewardLine:
    category: str
    monthly_spend: int
    rate: float
    cap: Optional[int]
    monthly_value: float
    capped: bool


@dataclass
class CardScore:
    card: Card
    reward_lines: List[RewardLine]
    annual_rewards: int
    fee_waived: bool
    effective_annual_fee: int
    lounge_value: int
    forex_cost: int
    net_value: int


@dataclass
class Exclusion:
    card: Card
    reason: str          # paused | fee | income | lounge
    detail: str
    clause_id: str


@dataclass
class RecommendationResult:
    ranked: List[CardScore]
    excluded: List[Exclusion]

    @property
    def top(self) -> List[CardScore]:
        return self.ranked[: config.TOP_K_RECOMMENDATIONS]


def fee_waived_for(card: Card, annual_spend: int) -> bool:
    return bool(card.annual_fee and card.fee_waiver_annual_spend and annual_spend >= card.fee_waiver_annual_spend)


def fee_within_tolerance(card: Card, profile: SpendProfile) -> Tuple[bool, str]:
    """Fee rule (documented in the report):
    - tolerance 0 means the user wants a lifetime-free card, nothing else qualifies;
    - otherwise the joining fee must fit, and the annual fee must either fit or be
      waived by the user's own annual spend."""
    tol = profile.fee_tolerance
    if tol == 0:
        if card.lifetime_free:
            return True, ""
        return False, f"annual fee Rs {card.annual_fee:,} (you asked for no fee)"
    if card.joining_fee > tol:
        return False, f"joining fee Rs {card.joining_fee:,} is above your limit"
    if card.annual_fee <= tol or fee_waived_for(card, profile.annual_spend):
        return True, ""
    return False, f"annual fee Rs {card.annual_fee:,} is above your limit and your spend does not reach the waiver"


def check_income(card: Card, monthly_income: Optional[int]) -> Optional[bool]:
    if monthly_income is None:
        return None
    return monthly_income >= card.min_monthly_income


def score_card(card: Card, profile: SpendProfile) -> CardScore:
    lines: List[RewardLine] = []
    monthly_total = 0.0
    for cat, spend in profile.monthly.items():
        if spend <= 0:
            continue
        rate = card.rate(cat)
        cap = card.cap(cat)
        value = spend * rate / 100.0
        capped = cap is not None and value > cap
        if capped:
            value = float(cap)
        monthly_total += value
        lines.append(RewardLine(cat, spend, rate, cap, value, capped))
    lines.sort(key=lambda l: -l.monthly_value)

    waived = fee_waived_for(card, profile.annual_spend)
    effective_fee = 0 if (waived or card.annual_fee == 0) else card.annual_fee
    lounge_value = 0
    if profile.wants_lounge and card.lounge_total:
        lounge_value = min(card.lounge_total, config.LOUNGE_VISITS_USED_PER_YEAR) * config.LOUNGE_VISIT_VALUE
    forex_cost = round(profile.monthly.get("international", 0) * card.forex_markup / 100.0 * 12)
    annual_rewards = round(monthly_total * 12)
    net = annual_rewards + lounge_value - forex_cost - effective_fee
    return CardScore(card, lines, annual_rewards, waived, effective_fee, lounge_value, forex_cost, net)


def recommend(catalog: Catalog, profile: SpendProfile) -> RecommendationResult:
    ranked: List[CardScore] = []
    excluded: List[Exclusion] = []
    for card in catalog.all():
        if not card.is_open:
            excluded.append(Exclusion(card, "paused", "not accepting new applications", card.clause(CLAUSE_NO["availability"])))
            continue
        ok, why = fee_within_tolerance(card, profile)
        if not ok:
            excluded.append(Exclusion(card, "fee", why, card.clause(CLAUSE_NO["fees"])))
            continue
        if check_income(card, profile.monthly_income) is False:
            excluded.append(Exclusion(card, "income", f"needs Rs {card.min_monthly_income:,}/month income",
                                      card.clause(CLAUSE_NO["eligibility"])))
            continue
        if profile.wants_lounge and card.lounge_total == 0:
            excluded.append(Exclusion(card, "lounge", "no lounge access", card.clause(CLAUSE_NO["lounge"])))
            continue
        ranked.append(score_card(card, profile))
    ranked.sort(key=lambda s: (-s.net_value, s.card.annual_fee, s.card.card_id))
    return RecommendationResult(ranked, excluded)


def closest_alternatives(catalog: Catalog, profile: SpendProfile, limit: int = 2) -> List[CardScore]:
    """When nothing passes the filters, score the open cards the user could
    afford income-wise, ignoring the fee/lounge filters, so we can say what
    relaxing a constraint would buy them."""
    pool = [c for c in catalog.all(open_only=True) if check_income(c, profile.monthly_income) is not False]
    if profile.wants_lounge:
        pool = [c for c in pool if c.lounge_total] or pool
    scores = [score_card(c, profile) for c in pool]
    scores.sort(key=lambda s: (s.card.annual_fee, -s.net_value))
    return scores[:limit]
