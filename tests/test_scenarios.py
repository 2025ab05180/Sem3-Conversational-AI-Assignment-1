"""End-to-end scenario tests: the six use cases (UC1-UC6) and the negative/edge
cases (N1-N8) from evaluation/scenarios.json. Each step's expected intent,
phase, tool calls, reply text and dialogue state are checked."""
import pytest

from evaluation.runner import TurnRecord, load_scenarios, run_scenario

DATA = load_scenarios()
ALL = DATA["use_cases"] + DATA["edge_cases"]


@pytest.mark.parametrize("scenario", ALL, ids=[s["id"] for s in ALL])
def test_scenario(scenario):
    run = run_scenario(scenario)
    failures = []
    for t in run.turns:
        if isinstance(t, TurnRecord):
            failures += [f"[{t.user[:60]}] {name} (got {got})" for name, ok, got in t.checks if not ok]
    failures += [f"success: {name} (got {got})" for name, ok, got in run.success_checks if not ok]
    assert not failures, "\n".join(failures)
