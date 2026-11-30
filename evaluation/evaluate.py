"""Evaluation script for Phase I.

    python evaluation/evaluate.py [--repeats 5]

Metrics (see the report, section 8, for why each one was chosen):
  1. Intent accuracy and macro-F1 on the held-out set in nlu_testset.json
  2. Slot extraction precision / recall / F1 on the same file
  3. Task success rate over the scripted use cases and edge cases
  4. Citation validity: every [CLAUSE-ID] in every bot reply exists in the terms file
     and the ids inside one bracket all belong to the same card
  5. Action groundedness: every reply that announces a reference number matches a
     successful submit call and a stored record; failed calls never show one
  6. Per-turn latency of the full pipeline, repeated N times (median / p95 / max)
Writes evaluation/results/metrics.json and evaluation/results/metrics.md.
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cardwise.bootstrap import build_manager  # noqa: E402
from cardwise.knowledge.catalog import Catalog  # noqa: E402
from cardwise.nlu import NLU  # noqa: E402
from evaluation.runner import TurnRecord, load_scenarios, run_scenario  # noqa: E402

HERE = Path(__file__).resolve().parent
CITE_RE = re.compile(r"\[([A-Z]{2}-[A-Z]{3}-\d(?:, [A-Z]{2}-[A-Z]{3}-\d)*)\]")
APP_RE = re.compile(r"APP-\d{8}-[A-Z0-9]{6}")


def intent_metrics(nlu: NLU, items):
    gold, pred, errors = [], [], []
    for it in items:
        p = nlu.parse(it["text"]).intent.name
        gold.append(it["intent"])
        pred.append(p)
        if p != it["intent"]:
            errors.append({"text": it["text"], "expected": it["intent"], "got": p})
    labels = sorted(set(gold) | set(pred))
    f1s = []
    for lab in labels:
        tp = sum(g == lab and p == lab for g, p in zip(gold, pred))
        fp = sum(g != lab and p == lab for g, p in zip(gold, pred))
        fn = sum(g == lab and p != lab for g, p in zip(gold, pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    acc = sum(g == p for g, p in zip(gold, pred)) / len(gold)
    return {"n": len(gold), "accuracy": round(acc, 3), "macro_f1": round(sum(f1s) / len(f1s), 3), "errors": errors}


def _slot_pairs(d):
    """Flatten a slot dict into comparable (slot, value) pairs."""
    pairs = set()
    for k, v in d.items():
        if isinstance(v, dict):
            pairs |= {(f"{k}.{ck}", cv) for ck, cv in v.items()}
        elif isinstance(v, list):
            pairs |= {(k, x) for x in v}
        elif v is not None and v is not False:
            pairs.add((k, v))
        elif v is False and k == "wants_lounge":
            pairs.add((k, False))
    return pairs


def slot_metrics(nlu: NLU, items):
    keys = ["monthly_spend", "monthly_income", "fee_tolerance", "category_amounts", "mentioned_categories",
            "excluded_categories", "wants_lounge", "general_pattern", "bare_amounts"]
    tp = fp = fn = 0
    errors = []
    for it in items:
        e = nlu.parse(it["text"]).entities
        got = _slot_pairs({k: getattr(e, k) for k in keys})
        want = _slot_pairs(it["slots"])
        tp += len(got & want)
        fp += len(got - want)
        fn += len(want - got)
        if got != want:
            errors.append({"text": it["text"], "missing": sorted(map(str, want - got)), "extra": sorted(map(str, got - want))})
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"n": len(items), "precision": round(p, 3), "recall": round(r, 3),
            "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0, "errors": errors}


def scenario_metrics(repeats: int):
    data = load_scenarios()
    scenarios = data["use_cases"] + data["edge_cases"]
    terms = json.loads((ROOT / "data" / "card_terms.json").read_text(encoding="utf-8"))
    clause_card = {c["clause_id"]: c["card_id"] for c in terms["clauses"]}

    latencies = []
    results = {}
    cites_total = cites_bad = mixed_groups = 0
    claims = claims_grounded = failed_calls = failed_with_ref = 0
    turns_to_complete = []
    for rep in range(repeats):
        manager, storage = build_manager(":memory:")
        for sc in scenarios:
            run = run_scenario(sc, manager=manager)
            for t in run.turns:
                if not isinstance(t, TurnRecord):
                    continue
                latencies.append(t.latency_ms)
                if rep:
                    continue
                for m in CITE_RE.finditer(t.bot):
                    ids = m.group(1).split(", ")
                    cites_total += len(ids)
                    cites_bad += sum(1 for c in ids if c not in clause_card)
                    if len({clause_card.get(c) for c in ids}) > 1:
                        mixed_groups += 1
                submits = [a for a in t.actions if a.get("tool") == "issuer.submit_application"]
                if "Your reference is" in t.bot or "Existing reference" in t.bot:
                    claims += 1
                    ref = APP_RE.search(t.bot)
                    ok_call = any(a.get("ok") and a.get("app_id") == (ref.group(0) if ref else None) for a in submits)
                    if ref and ok_call and manager.gateway.get_application(ref.group(0)):
                        claims_grounded += 1
                for a in submits:
                    if not a.get("ok"):
                        failed_calls += 1
                        if APP_RE.search(t.bot):
                            failed_with_ref += 1
            if rep == 0:
                results[sc["id"]] = {"title": sc.get("title", ""), "success": run.success, "user_turns": run.user_turns}
                if sc["id"].startswith("UC") and run.final_state.get("phase") == "completed":
                    turns_to_complete.append(run.user_turns)

    lat_sorted = sorted(latencies)
    p95 = lat_sorted[int(0.95 * (len(lat_sorted) - 1))]
    uc = [v for k, v in results.items() if k.startswith("UC")]
    neg = [v for k, v in results.items() if k.startswith("N")]
    return {
        "scenarios": results,
        "task_success_use_cases": f"{sum(v['success'] for v in uc)}/{len(uc)}",
        "task_success_edge_cases": f"{sum(v['success'] for v in neg)}/{len(neg)}",
        "avg_user_turns_to_completed_request": round(statistics.mean(turns_to_complete), 2) if turns_to_complete else None,
        "citations": {"total": cites_total, "invalid_ids": cites_bad, "brackets_mixing_cards": mixed_groups,
                      "validity": round(1 - cites_bad / cites_total, 3) if cites_total else None},
        "groundedness": {"reference_claims": claims, "claims_backed_by_service_and_record": claims_grounded,
                         "failed_service_calls": failed_calls, "failed_calls_showing_a_reference": failed_with_ref},
        "latency_ms": {"turns_measured": len(latencies), "repeats": repeats,
                       "median": round(statistics.median(latencies), 3), "p95": round(p95, 3),
                       "max": round(max(latencies), 3)},
    }


def to_markdown(m) -> str:
    s = m["scenario"]
    lines = [
        f"# CardWise evaluation results", "",
        f"Run: {m['run_at']} | Python {m['python']} | {m['platform']} | catalogue {m['catalog_version']}", "",
        "| Metric | Value |", "|---|---|",
        f"| Intent accuracy (n={m['intent']['n']}) | {m['intent']['accuracy']:.3f} |",
        f"| Intent macro-F1 | {m['intent']['macro_f1']:.3f} |",
        f"| Slot precision / recall / F1 (n={m['slots']['n']}) | {m['slots']['precision']:.3f} / {m['slots']['recall']:.3f} / {m['slots']['f1']:.3f} |",
        f"| Task success - use cases | {s['task_success_use_cases']} |",
        f"| Task success - negative/edge cases | {s['task_success_edge_cases']} |",
        f"| Avg user turns to a submitted request | {s['avg_user_turns_to_completed_request']} |",
        f"| Citations checked / invalid ids / brackets mixing two cards | {s['citations']['total']} / {s['citations']['invalid_ids']} / {s['citations']['brackets_mixing_cards']} |",
        f"| Reference numbers shown / backed by service + stored record | {s['groundedness']['reference_claims']} / {s['groundedness']['claims_backed_by_service_and_record']} |",
        f"| Failed service calls / of which showed a reference | {s['groundedness']['failed_service_calls']} / {s['groundedness']['failed_calls_showing_a_reference']} |",
        f"| Turn latency median / p95 / max (ms, {s['latency_ms']['turns_measured']} turns, {s['latency_ms']['repeats']} repeats) | {s['latency_ms']['median']} / {s['latency_ms']['p95']} / {s['latency_ms']['max']} |",
        "", "## Scenario results", "", "| ID | Title | User turns | Result |", "|---|---|---|---|"]
    for sid, v in s["scenarios"].items():
        lines.append(f"| {sid} | {v['title']} | {v['user_turns']} | {'PASS' if v['success'] else 'FAIL'} |")
    if m["intent"]["errors"]:
        lines += ["", "## Intent errors", ""] + [f"- \"{e['text']}\": expected {e['expected']}, got {e['got']}" for e in m["intent"]["errors"]]
    if m["slots"]["errors"]:
        lines += ["", "## Slot errors", ""] + [f"- \"{e['text']}\": missing {e['missing']}, extra {e['extra']}" for e in m["slots"]["errors"]]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()
    testset = json.loads((HERE / "nlu_testset.json").read_text(encoding="utf-8"))
    catalog = Catalog()
    nlu = NLU(catalog)
    metrics = {
        "run_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "catalog_version": catalog.version,
        "intent": intent_metrics(nlu, testset["intent_items"]),
        "slots": slot_metrics(nlu, testset["slot_items"]),
        "scenario": scenario_metrics(args.repeats),
    }
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out / "metrics.md").write_text(to_markdown(metrics), encoding="utf-8")
    print(to_markdown(metrics))


if __name__ == "__main__":
    main()
