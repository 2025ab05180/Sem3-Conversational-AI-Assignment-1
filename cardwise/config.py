"""Central settings. Everything configurable is read from environment variables
so the same code runs on a laptop, on BITS Prayogshala and inside the tests."""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CATALOG_PATH = DATA_DIR / "card_catalog.json"
TERMS_PATH = DATA_DIR / "card_terms.json"
INTENT_EXAMPLES_PATH = DATA_DIR / "intent_examples.json"
WEB_DIR = BASE_DIR / "web"

SPEND_CATEGORIES = ["dining", "groceries", "travel", "fuel", "online", "utilities", "international"]

# Assumptions used by the recommender. They are not card terms, so the bot
# states them explicitly whenever they influence a number it shows.
LOUNGE_VISIT_VALUE = 750          # Rs value we put on one lounge visit
LOUNGE_VISITS_USED_PER_YEAR = 6   # a typical user does not use every visit
MENTIONED_CATEGORY_SHARE = 0.6    # share of total spend given to "mostly on X" categories

# Fee tolerance words -> rupee ceiling on the annual fee
FEE_LEVELS = {"none": 0, "low": 1000, "medium": 3000, "any": 10_000_000}
UNLIMITED_FEE = FEE_LEVELS["any"]

# Validation ranges (monthly values, Rs)
SPEND_RANGE = (1000, 1_000_000)
INCOME_RANGE = (5000, 5_000_000)
FEE_RANGE = (0, 50_000)

TOP_K_RECOMMENDATIONS = 3


def db_path() -> Path:
    return Path(os.environ.get("CARDWISE_DB_PATH", str(BASE_DIR / "runtime" / "cardwise.db")))


def failing_issuers() -> set:
    """Issuers whose mock API should behave as 'down' (fault injection for demos/tests)."""
    raw = os.environ.get("CARDWISE_FAIL_ISSUERS", "")
    return {x.strip().lower() for x in raw.split(",") if x.strip()}
