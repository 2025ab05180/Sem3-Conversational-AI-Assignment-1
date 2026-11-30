import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cardwise.bootstrap import build_manager, card_name_stopwords  # noqa: E402
from cardwise.knowledge.catalog import Catalog  # noqa: E402
from cardwise.knowledge.retriever import TermsRetriever  # noqa: E402
from cardwise.nlu import NLU  # noqa: E402


@pytest.fixture(scope="session")
def catalog():
    return Catalog()


@pytest.fixture(scope="session")
def retriever(catalog):
    return TermsRetriever(extra_stopwords=card_name_stopwords(catalog))


@pytest.fixture(scope="session")
def nlu(catalog):
    return NLU(catalog)


@pytest.fixture()
def manager():
    m, _ = build_manager(":memory:")
    return m


@pytest.fixture()
def chat(manager):
    """chat("message") -> TurnResult, keeps one conversation per test."""
    state = manager.new_state("pytest")

    def _send(text):
        return manager.handle(state, text)

    _send.state = state
    _send.manager = manager
    return _send
