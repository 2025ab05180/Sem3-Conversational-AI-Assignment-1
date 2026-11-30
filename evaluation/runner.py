"""Runs the scripted conversations in evaluation/scenarios.json against a fresh
DialogueManager and checks every expectation. Shared by the pytest suite, the
transcript generator and the evaluation script."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from cardwise.bootstrap import build_manager

SCENARIO_PATH = Path(__file__).resolve().parent / "scenarios.json"
LONG_TEXT = "I would like a card " * 40  # 800 characters
_MISSING = object()


def load_scenarios(path: Path = SCENARIO_PATH) -> Dict[str, List[Dict[str, Any]]]:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_path(data: Dict[str, Any], path: str) -> Any:
    """'last_recommendation[0]' or 'pending_failure.action' -> value (or _MISSING)."""
    cur: Any = data
    for part in path.split("."):
        idx = None
        if part.endswith("]"):
            part, idx = part[:-1].split("[")
        if not isinstance(cur, dict) or part not in cur:
            return _MISSING if cur is not None else None
        cur = cur[part]
        if idx is not None:
            if not isinstance(cur, list) or int(idx) >= len(cur):
                return _MISSING
            cur = cur[int(idx)]
    return cur


@dataclass
class TurnRecord:
    user: str
    bot: str
    intent: str
    phase: str
    actions: List[Dict[str, Any]]
    latency_ms: float
    checks: List[Tuple[str, bool, str]] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(ok for _, ok, _ in self.checks)


@dataclass
class ScenarioRun:
    scenario_id: str
    title: str
    turns: List[Any]  # TurnRecord or harness note (str)
    final_state: Dict[str, Any]
    success_checks: List[Tuple[str, bool, str]]

    @property
    def steps_passed(self) -> bool:
        return all(t.passed for t in self.turns if isinstance(t, TurnRecord))

    @property
    def success(self) -> bool:
        return self.steps_passed and all(ok for _, ok, _ in self.success_checks)

    @property
    def user_turns(self) -> int:
        return sum(1 for t in self.turns if isinstance(t, TurnRecord))


def check_step(expect: Dict[str, Any], reply: str, intent: str, phase: str, actions: List[Dict[str, Any]],
               state: Dict[str, Any]) -> List[Tuple[str, bool, str]]:
    checks: List[Tuple[str, bool, str]] = []
    tools = [a.get("tool") for a in actions]
    if "intent" in expect:
        checks.append((f"intent == {expect['intent']}", intent == expect["intent"], intent))
    if "phase" in expect:
        checks.append((f"phase == {expect['phase']}", phase == expect["phase"], phase))
    if "action" in expect:
        checks.append((f"called {expect['action']}", expect["action"] in tools, str(tools)))
    if "no_action" in expect:
        checks.append((f"did not call {expect['no_action']}", expect["no_action"] not in tools, str(tools)))
    for s in expect.get("contains", []):
        checks.append((f"reply contains '{s}'", s in reply, ""))
    for s in expect.get("not_contains", []):
        checks.append((f"reply does not contain '{s}'", s not in reply, ""))
    for path, want in expect.get("state", {}).items():
        got = resolve_path(state, path)
        if got is _MISSING:
            got = None
        checks.append((f"state.{path} == {want!r}", got == want, repr(got)))
    return checks


def run_scenario(scenario: Dict[str, Any], db_path: str = ":memory:", manager=None) -> ScenarioRun:
    if manager is None:
        manager, _ = build_manager(db_path)
    manager.gateway.failing_issuers = set()
    state = manager.new_state(f"test-{scenario['id'].lower()}")
    turns: List[Any] = []
    for step in scenario["steps"]:
        if "harness" in step:
            issuers = step["harness"].get("fail_issuers", [])
            manager.gateway.failing_issuers = set(issuers)
            turns.append(f"[test harness] mock issuer API down for: {', '.join(issuers) or 'none (all services back up)'}")
            continue
        text = LONG_TEXT if step["user"] == "@@LONG@@" else step["user"]
        t0 = time.perf_counter()
        result = manager.handle(state, text)
        latency = (time.perf_counter() - t0) * 1000
        rec = TurnRecord(text, result.reply, result.intent, result.phase, result.actions, latency)
        rec.checks = check_step(step.get("expect", {}), result.reply, result.intent, result.phase, result.actions,
                                state.to_dict())
        turns.append(rec)
    manager.gateway.failing_issuers = set()

    final = state.to_dict()
    success_checks: List[Tuple[str, bool, str]] = []
    crit = scenario.get("success", {})
    if "phase" in crit:
        success_checks.append((f"final phase == {crit['phase']}", final["phase"] == crit["phase"], final["phase"]))
    if "application_card" in crit:
        app = final.get("application") or {}
        record = manager.gateway.get_application(app["app_id"]) if app.get("app_id") else None
        ok = bool(record) and record["card_id"] == crit["application_card"]
        success_checks.append((f"application stored for {crit['application_card']}", ok, str(app)))
    return ScenarioRun(scenario["id"], scenario.get("title", ""), turns, final, success_checks)
