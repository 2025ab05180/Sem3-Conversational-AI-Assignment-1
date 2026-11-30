"""Dialogue state and manager behaviour."""
from cardwise.dialogue.state import DialogueState, inr, validate_amount


def test_inr_uses_indian_grouping():
    assert inr(150000) == "Rs 1,50,000" and inr(999) == "Rs 999" and inr(12345678) == "Rs 1,23,45,678"


def test_breakdown_assumes_share_for_named_categories():
    s = DialogueState("x", monthly_spend=40000, mentioned_categories=["dining", "travel"])
    breakdown, assumed = s.spend_breakdown()
    assert breakdown == {"dining": 12000, "travel": 12000, "other": 16000}
    assert assumed == ["dining", "travel"]


def test_explicit_amounts_override_total_when_larger():
    s = DialogueState("x", monthly_spend=20000, category_spend={"travel": 15000, "dining": 10000})
    assert s.effective_total() == 25000


def test_validation_ranges():
    assert not validate_amount("monthly_income", 2000)[0]
    assert not validate_amount("fee_tolerance", 80000)[0]
    assert validate_amount("monthly_spend", 30000)[0]


def test_state_round_trips_through_json():
    s = DialogueState("abc", monthly_spend=1000, category_spend={"fuel": 500}, application={"app_id": "APP-1"})
    assert DialogueState.from_dict(s.to_dict()) == s


def test_bare_number_without_context_is_clarified(chat):
    chat("I spend 30k a month mostly on fuel")      # asks for fee next
    chat.state.expected_slot = None                  # simulate no pending question
    r = chat("5000")
    assert "monthly spend, your annual fee limit, or your monthly income" in r.reply
    r = chat("that's the fee")
    assert chat.state.fee_tolerance == 5000 and r.phase == "recommended"


def test_make_it_instead_uses_last_changed_slot(chat):
    chat("I spend 20k a month mostly on groceries")
    chat("make it 35k instead")
    assert chat.state.monthly_spend == 35000


def test_make_it_instead_asks_when_two_values_changed_last_turn(chat):
    chat("I spend 20k a month on groceries, fee up to 500")
    r = chat("make it 35k instead")
    assert "Which one should be Rs 35,000" in r.reply
    chat("the groceries one")
    assert chat.state.category_spend["groceries"] == 35000 and chat.state.fee_tolerance == 500


def test_category_swap_with_instead(chat):
    chat("10k on travel")
    chat("make it dining instead")
    assert chat.state.category_spend == {"dining": 10000}


def test_nothing_is_written_without_confirmation(chat):
    chat("I spend 50k a month mostly on travel, fee up to 3000")
    chat("apply for the first one")
    r = chat("my income is 90k")
    assert r.phase == "awaiting_confirmation"
    assert chat.manager.gateway.storage.count_applications() == 0
    chat("yes")
    assert chat.manager.gateway.storage.count_applications() == 1


def test_changing_income_invalidates_old_eligibility(chat):
    chat("I spend 50k a month mostly on travel, fee up to 3000")
    chat("apply for the first one")
    chat("my income is 90k")
    r = chat("sorry, my income is actually 50k")
    assert chat.state.selected_card is None
    assert "no longer fits" in r.reply


def test_restart_clears_slots(chat):
    chat("I spend 50k a month mostly on travel, fee up to 3000")
    chat("start over")
    assert chat.state.monthly_spend is None and chat.state.last_recommendation == []


def test_duplicate_submission_is_not_created_twice(chat):
    for t in ["I spend 50k a month mostly on travel, fee up to 3000", "apply for the first one", "my income is 90k", "yes"]:
        chat(t)
    first = chat.state.application["app_id"]
    chat("apply for the first one")
    r = chat("yes")
    assert "did not create a second one" in r.reply and first in r.reply
    assert chat.manager.gateway.storage.count_applications() == 1
