"""Mock issuer service, persistence and REST API."""
import pytest
from fastapi.testclient import TestClient

from cardwise.api.app import create_app
from cardwise.knowledge.catalog import Catalog
from cardwise.services.issuer_gateway import (CardNotFound, CardUnavailable, IssuerGateway, NotEligible,
                                              ServiceUnavailable)
from cardwise.services.storage import Storage


@pytest.fixture()
def gateway():
    return IssuerGateway(Catalog(), Storage(":memory:"))


def test_eligibility_lookup(gateway):
    r = gateway.check_eligibility("OR-VOY", 70000)
    assert r["eligible"] and r["clause_id"] == "OR-VOY-7"
    assert not gateway.check_eligibility("OR-VOY", 50000)["eligible"]


def test_submit_and_lookup(gateway):
    rec = gateway.submit_application("s1", "NB-EVR", {"monthly_income": 40000})
    assert rec["app_id"].startswith("APP-") and rec["status"] == "SUBMITTED"
    assert gateway.get_application(rec["app_id"])["card_id"] == "NB-EVR"
    assert gateway.get_application("APP-20990101-NOPE00") is None


def test_gateway_rechecks_rules_server_side(gateway):
    with pytest.raises(CardUnavailable):
        gateway.submit_application("s1", "OR-ELT", {"monthly_income": 500000})
    with pytest.raises(NotEligible):
        gateway.submit_application("s1", "SF-SIG", {"monthly_income": 40000})
    with pytest.raises(CardNotFound):
        gateway.check_eligibility("XX-123", 40000)


def test_issuer_outage(gateway):
    gateway.failing_issuers = {"orion"}
    with pytest.raises(ServiceUnavailable):
        gateway.submit_application("s1", "OR-VOY", {"monthly_income": 90000})
    assert gateway.storage.count_applications() == 0
    gateway.check_eligibility("NB-EVR", 40000)   # other issuers unaffected


def test_outage_via_environment_variable(gateway, monkeypatch):
    monkeypatch.setenv("CARDWISE_FAIL_ISSUERS", "Saffron Bank")
    with pytest.raises(ServiceUnavailable):
        gateway.check_eligibility("SF-STR", 20000)


def test_storage_survives_reopen(tmp_path):
    db = tmp_path / "cw.db"
    Storage(db).save_session("abc", {"phase": "recommended"})
    assert Storage(db).load_session("abc") == {"phase": "recommended"}


@pytest.fixture()
def client(tmp_path):
    return TestClient(create_app(db_path=tmp_path / "api.db"))


def test_health(client):
    j = client.get("/health").json()
    assert j["status"] == "ok" and j["cards"] == 10 and j["terms_clauses"] == 90


def test_chat_flow_over_http(client):
    sid = client.post("/api/sessions").json()["session_id"]
    turns = ["I spend 40k a month, 15k on dining, fee up to 1000", "apply for the first one", "income 60k", "yes"]
    for t in turns:
        r = client.post("/api/chat", json={"session_id": sid, "message": t})
        assert r.status_code == 200
    body = r.json()
    assert body["phase"] == "completed"
    app_id = body["state"]["application"]["app_id"]
    assert client.get(f"/api/applications/{app_id}").json()["card_id"] == body["state"]["application"]["card_id"]
    assert len(client.get(f"/api/sessions/{sid}").json()["turns"]) == 4


def test_session_persists_across_server_restart(tmp_path):
    db = tmp_path / "restart.db"
    c1 = TestClient(create_app(db_path=db))
    sid = c1.post("/api/chat", json={"message": "I spend 30k a month mostly on fuel"}).json()["session_id"]
    c2 = TestClient(create_app(db_path=db))
    r = c2.post("/api/chat", json={"session_id": sid, "message": "no fee"}).json()
    assert r["state"]["monthly_spend"] == 30000 and r["phase"] == "recommended"


def test_api_errors(client):
    assert client.post("/api/chat", json={"session_id": "doesnotexist", "message": "hi"}).status_code == 404
    assert client.post("/api/chat", json={"session_id": None}).status_code == 422
    assert client.get("/api/cards/XX-000").status_code == 404
    assert client.get("/api/applications/APP-20990101-NOPE00").status_code == 404


def test_web_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "CardWise" in r.text
