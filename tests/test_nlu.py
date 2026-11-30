"""NLU tests: amount parsing, multi-slot extraction, card references, intents."""
import pytest

from cardwise.nlu.entities import parse_amounts


@pytest.mark.parametrize("text,value", [
    ("20k", 20000), ("rs 1,50,000", 150000), ("1.5 lakh", 150000), ("25,000", 25000),
    ("2 lakhs", 200000), ("rs 499", 499), ("12 lpa", 1200000),
])
def test_amount_formats(text, value):
    assert parse_amounts(text)[0][0] == value


@pytest.mark.parametrize("text", ["option 2", "3 cards", "5%", "the 2nd one"])
def test_small_numbers_and_ordinals_are_not_money(text):
    assert parse_amounts(text) == []


def test_several_details_in_one_message(nlu):
    e = nlu.parse("I spend about 40k a month, mostly on dining and travel. "
                  "I don't want to pay more than 1500 as annual fee").entities
    assert e.monthly_spend == 40000
    assert e.mentioned_categories == ["dining", "travel"]
    assert e.category_amounts == {}          # "mostly on" must not steal the 40k
    assert e.fee_tolerance == 1500


def test_amounts_attach_to_their_categories(nlu):
    e = nlu.parse("I spend 40k: 15k on dining, 10k on travel and 5k on fuel").entities
    assert e.monthly_spend == 40000
    assert e.category_amounts == {"dining": 15000, "travel": 10000, "fuel": 5000}


def test_income_and_spend_in_same_message(nlu):
    e = nlu.parse("I earn 80k and spend 30k a month").entities
    assert (e.monthly_income, e.monthly_spend) == (80000, 30000)


@pytest.mark.parametrize("text,monthly", [("my salary is 12 LPA", 100000), ("my annual income is 9 lakh", 75000),
                                          ("I take home 65,000", 65000)])
def test_income_is_converted_to_monthly(nlu, text, monthly):
    assert nlu.parse(text).entities.monthly_income == monthly


@pytest.mark.parametrize("text,fee", [("no annual fee please", 0), ("I want a lifetime free card", 0),
                                      ("low fee is fine", 1000), ("fee doesn't matter", 10_000_000),
                                      ("fee up to rs. 2,000 per year", 2000), ("I can pay up to 1000", 1000)])
def test_fee_tolerance(nlu, text, fee):
    assert nlu.parse(text).entities.fee_tolerance == fee


def test_negated_category_is_excluded(nlu):
    e = nlu.parse("I don't travel much, mostly groceries and online shopping").entities
    assert e.excluded_categories == ["travel"]
    assert set(e.mentioned_categories) == {"groceries", "online"}


@pytest.mark.parametrize("text,want", [("I want lounge access", True), ("lounge access doesn't matter", False),
                                       ("no need for lounge", False)])
def test_lounge_preference(nlu, text, want):
    assert nlu.parse(text).entities.wants_lounge is want


def test_card_name_is_not_read_as_fee_preference(nlu):
    e = nlu.parse("tell me about Kestrel Zero Fee").entities
    assert e.card_mentions[0].card_ids == ["KS-ZRO"]
    assert e.fee_tolerance is None


def test_ambiguous_card_reference(nlu):
    m = nlu.parse("tell me about the platinum card").entities.card_mentions[0]
    assert m.ambiguous and set(m.card_ids) == {"NB-PLR", "OR-PFU"}


def test_unknown_card_name_is_detected(nlu):
    assert nlu.parse("what about the diamond infinite card?").entities.unknown_card == "diamond infinite"


@pytest.mark.parametrize("text,ordinal", [("apply for the second one", 2), ("the first one", 1), ("option 3", 3),
                                          ("go with the last one", -1)])
def test_ordinals(nlu, text, ordinal):
    assert nlu.parse(text).entities.ordinal == ordinal


def test_correction_with_bare_amount(nlu):
    e = nlu.parse("actually make it 25k instead").entities
    assert e.correction_cue and e.bare_amounts == [25000]


def test_yes_with_new_details_is_not_a_confirmation(nlu):
    e = nlu.parse("yes but make the fee 500").entities
    assert not e.affirm and e.fee_tolerance == 500


@pytest.mark.parametrize("text,intent", [
    ("I spend 30k a month on groceries", "provide_info"),
    ("which card is best for me?", "recommend"),
    ("compare voyager and signature", "compare"),
    ("what's the late payment fee on Voyager?", "ask_term"),
    ("apply for the second one", "select_card"),
    ("yes", "affirm"),
    ("no", "deny"),
    ("what is my credit score", "out_of_scope"),
    ("book a flight to goa", "out_of_scope"),
    ("status of APP-20261130-AB12CD", "check_application"),
    ("start over", "restart"),
    ("summary", "show_summary"),
    ("hello", "greet"),
    ("asdf qwerty", "unknown"),
])
def test_intents(nlu, text, intent):
    assert nlu.parse(text).intent.name == intent
