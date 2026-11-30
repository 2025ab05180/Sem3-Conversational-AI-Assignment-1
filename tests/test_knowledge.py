"""Recommendation engine and terms retrieval tests."""
import json
import re

import pytest

from cardwise import config
from cardwise.knowledge.recommender import SpendProfile, fee_within_tolerance, recommend, score_card


def profile(monthly, fee=config.UNLIMITED_FEE, lounge=None, income=None):
    return SpendProfile(monthly=monthly, total=sum(monthly.values()), fee_tolerance=fee, wants_lounge=lounge,
                        monthly_income=income)


def test_score_applies_caps_waiver_and_lounge(catalog):
    # Voyager: travel 25k*5% = 1250 (cap 1500), dining 10k*2% = 200, other 25k*1.25% = 312.5
    s = score_card(catalog.get("OR-VOY"), profile({"travel": 25000, "dining": 10000, "other": 25000}, lounge=True))
    assert s.annual_rewards == round(1762.5 * 12)
    assert s.fee_waived and s.effective_annual_fee == 0          # 7.2L yearly spend >= 3L
    assert s.lounge_value == 6 * config.LOUNGE_VISIT_VALUE         # 10 visits, valued at 6 used
    assert s.net_value == 21150 + 4500


def test_monthly_cap_is_enforced(catalog):
    s = score_card(catalog.get("KS-DNS"), profile({"dining": 20000}))
    dining = [l for l in s.reward_lines if l.category == "dining"][0]
    assert dining.capped and dining.monthly_value == 500


def test_forex_markup_is_a_cost(catalog):
    s = score_card(catalog.get("NB-EVR"), profile({"international": 10000, "other": 10000}))
    assert s.forex_cost == round(10000 * 0.035 * 12)


def test_fee_rule_zero_means_lifetime_free_only(catalog):
    p = profile({"other": 50000}, fee=0)
    assert fee_within_tolerance(catalog.get("SF-STR"), p)[0]
    assert not fee_within_tolerance(catalog.get("OR-PFU"), p)[0]     # waivable, but not free


def test_fee_waived_by_spend_counts_as_within_limit(catalog):
    p = profile({"other": 30000}, fee=2000)   # 3.6L/yr >= Voyager waiver 3L, but joining fee 2500 > 2000
    assert not fee_within_tolerance(catalog.get("OR-VOY"), p)[0]
    p = profile({"other": 10000}, fee=600)    # Platinum Fuel 499 joining, 499 annual
    assert fee_within_tolerance(catalog.get("OR-PFU"), p)[0]


def test_recommend_excludes_paused_and_ineligible_cards(catalog):
    result = recommend(catalog, profile({"travel": 30000, "other": 40000}, income=45000))
    ranked = [s.card.card_id for s in result.ranked]
    reasons = {e.card.card_id: e.reason for e in result.excluded}
    assert "OR-ELT" not in ranked and reasons["OR-ELT"] == "paused"
    assert reasons["SF-SIG"] == "income" and reasons["OR-VOY"] == "income"
    assert ranked[0] == "NB-PLR"


def test_lounge_requirement_filters_cards(catalog):
    result = recommend(catalog, profile({"travel": 30000}, fee=1000, lounge=True))
    assert [s.card.card_id for s in result.ranked] == ["NB-PLR", "KS-DNS"]


def test_ranking_is_deterministic(catalog):
    p = profile({"dining": 12000, "online": 12000, "other": 16000}, fee=1000)
    first = [s.card.card_id for s in recommend(catalog, p).ranked]
    assert all([s.card.card_id for s in recommend(catalog, p).ranked] == first for _ in range(5))


def test_terms_document_agrees_with_catalogue(catalog, retriever):
    """Every fee / income / markup number we cite must be the number in the catalogue."""
    def rs(n):
        s = str(n)
        if len(s) > 3:
            head, tail, groups = s[:-3], s[-3:], []
            while len(head) > 2:
                groups.insert(0, head[-2:]); head = head[:-2]
            groups.insert(0, head)
            s = ",".join(groups + [tail])
        return "Rs " + s
    for card in catalog.all():
        fees = retriever.get_clause(card.clause(1)).text
        elig = retriever.get_clause(card.clause(7)).text
        forex = retriever.get_clause(card.clause(6)).text
        if not card.lifetime_free:
            assert rs(card.annual_fee) in fees and rs(card.joining_fee) in fees
        assert rs(card.min_monthly_income) in elig
        assert ("%g%%" % card.forex_markup) in forex
        avail = retriever.get_clause(card.clause(9)).text
        assert ("paused" in avail) == (not card.is_open)


@pytest.mark.parametrize("query,card,clause", [
    ("what is the late payment fee", "OR-VOY", "OR-VOY-8"),
    ("does it have lounge access", "NB-PLR", "NB-PLR-5"),
    ("how much is the forex markup", "SF-SIG", "SF-SIG-6"),
    ("is the annual fee waived", "KS-DNS", "KS-DNS-2"),
    ("what is the minimum income required", "SF-SHP", "SF-SHP-7"),
    ("is there a cap on cashback", "NB-EVR", "NB-EVR-4"),
    ("atm cash withdrawal charge", "OR-PFU", "OR-PFU-8"),
])
def test_retrieval_finds_the_right_clause(retriever, query, card, clause):
    hits = retriever.answer(query, card)
    assert hits and hits[0].clause.clause_id == clause


def test_retrieval_says_nothing_when_terms_do_not_cover_it(retriever):
    assert retriever.answer("free movie tickets", "OR-VOY") == []
    assert retriever.answer("golf course access", None) == []
