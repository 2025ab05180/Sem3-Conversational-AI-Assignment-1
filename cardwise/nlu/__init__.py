"""NLU facade used by the dialogue manager: one call -> intent + entities."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from cardwise.knowledge.catalog import Catalog
from cardwise.nlu.entities import CATEGORY_LABEL, Entities, extract
from cardwise.nlu.intent import IntentClassifier, IntentResult


@dataclass
class NLUResult:
    intent: IntentResult
    entities: Entities
    normalised: str
    query_text: str  # message with card names / ids removed, used for terms retrieval

    def to_dict(self) -> dict:
        return {"intent": self.intent.name, "confidence": self.intent.confidence, "source": self.intent.source,
                "entities": self.entities.to_dict()}


class NLU:
    def __init__(self, catalog: Catalog, classifier: Optional[IntentClassifier] = None):
        self.catalog = catalog
        self.classifier = classifier or IntentClassifier()

    def parse(self, text: str) -> NLUResult:
        ent, norm, work = extract(text or "", self.catalog.alias_index)
        intent = self.classifier.classify(norm, work, ent)
        return NLUResult(intent, ent, norm, work)


__all__ = ["NLU", "NLUResult", "Entities", "CATEGORY_LABEL"]
