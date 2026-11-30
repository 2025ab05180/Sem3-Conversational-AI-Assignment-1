"""Mock card-issuer API.

Stands in for the banks' real systems:
  * check_eligibility  - lookup (read-only)
  * submit_application - write action, returns an application reference
  * get_application    - lookup of a previously written record

The gateway re-checks everything server-side (card exists, is open, applicant
is eligible) instead of trusting the dialogue layer, and it can be told that an
issuer is "down" so we can show how the assistant reports a real failure.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Dict, Optional, Set

from cardwise import config
from cardwise.knowledge.catalog import CLAUSE_NO, Card, Catalog
from cardwise.services.storage import Storage, utc_now


class IssuerError(Exception):
    """Base class for mock issuer failures."""


class ServiceUnavailable(IssuerError):
    def __init__(self, issuer: str):
        super().__init__(f"{issuer} application service is not responding")
        self.issuer = issuer


class CardNotFound(IssuerError):
    pass


class CardUnavailable(IssuerError):
    def __init__(self, card: Card):
        super().__init__(f"{card.name} is not accepting new applications")
        self.card = card


class NotEligible(IssuerError):
    def __init__(self, card: Card, income: int):
        super().__init__(f"income {income} below minimum {card.min_monthly_income}")
        self.card = card
        self.income = income


class IssuerGateway:
    def __init__(self, catalog: Catalog, storage: Storage, failing_issuers: Optional[Set[str]] = None):
        self.catalog = catalog
        self.storage = storage
        self.failing_issuers: Set[str] = {x.lower() for x in (failing_issuers or set())}
        self.calls: list = []  # simple audit trail, handy in tests and the demo

    def _card(self, card_id: str) -> Card:
        card = self.catalog.get(card_id)
        if card is None:
            raise CardNotFound(card_id)
        return card

    def _ensure_up(self, card: Card) -> None:
        down = self.failing_issuers | config.failing_issuers()
        if card.issuer.lower() in down or card.issuer.split()[0].lower() in down:
            raise ServiceUnavailable(card.issuer)

    def check_eligibility(self, card_id: str, monthly_income: int) -> Dict[str, Any]:
        self.calls.append(("check_eligibility", card_id))
        card = self._card(card_id)
        self._ensure_up(card)
        eligible = monthly_income >= card.min_monthly_income
        return {
            "card_id": card.card_id,
            "monthly_income": monthly_income,
            "min_monthly_income": card.min_monthly_income,
            "eligible": eligible,
            "clause_id": card.clause(CLAUSE_NO["eligibility"]),
            "checked_at": utc_now(),
        }

    def submit_application(self, session_id: str, card_id: str, applicant: Dict[str, Any]) -> Dict[str, Any]:
        self.calls.append(("submit_application", card_id))
        card = self._card(card_id)
        if not card.is_open:
            raise CardUnavailable(card)
        self._ensure_up(card)
        income = int(applicant.get("monthly_income") or 0)
        if income < card.min_monthly_income:
            raise NotEligible(card, income)

        existing = self.storage.find_application(session_id, card.card_id)
        if existing:
            existing = dict(existing)
            existing["duplicate"] = True
            return existing

        app_id = f"APP-{datetime.now().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
        record = {
            "app_id": app_id,
            "session_id": session_id,
            "card_id": card.card_id,
            "card_name": card.name,
            "issuer": card.issuer,
            "status": "SUBMITTED",
            "decision": "IN_PRINCIPLE_APPROVED",
            "next_step": "KYC and income document verification by the issuer",
            "applicant": applicant,
            "created_at": utc_now(),
        }
        self.storage.insert_application(record)
        return dict(record, duplicate=False)

    def get_application(self, app_id: str) -> Optional[Dict[str, Any]]:
        self.calls.append(("get_application", app_id))
        return self.storage.get_application(app_id)
