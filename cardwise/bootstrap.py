"""Wires the components together. Used by the API, the CLI, the tests and the
transcript/evaluation scripts so that all of them run exactly the same stack."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Union

from cardwise import config
from cardwise.dialogue.manager import DialogueManager
from cardwise.knowledge.catalog import Catalog
from cardwise.knowledge.retriever import TermsRetriever
from cardwise.services.issuer_gateway import IssuerGateway
from cardwise.services.storage import Storage


def card_name_stopwords(catalog: Catalog) -> set:
    """Brand words that appear inside clause text but carry no meaning for a
    terms question ("orion", "voyager"...). Category words such as "travel"
    or "fuel" are kept because users ask about them."""
    words = {c.issuer.split()[0].lower() for c in catalog.all()}
    words |= {"everyday", "voyager", "elite", "metal", "kestrel", "shopmore", "signature", "starter", "platinum",
              "zero", "dine", "shop", "bank"}
    return words


def build_manager(db_path: Optional[Union[str, Path]] = None, failing_issuers: Optional[Iterable[str]] = None):
    catalog = Catalog()
    retriever = TermsRetriever(extra_stopwords=card_name_stopwords(catalog))
    storage = Storage(db_path or config.db_path())
    gateway = IssuerGateway(catalog, storage, set(failing_issuers or []))
    manager = DialogueManager(catalog, retriever, gateway)
    return manager, storage
