# CardWise evaluation results

Run: 2026-11-30 12:19 | Python 3.13.5 | Windows-11-10.0.26300-SP0 | catalogue 2026.11-phase1

| Metric | Value |
|---|---|
| Intent accuracy (n=48) | 1.000 |
| Intent macro-F1 | 1.000 |
| Slot precision / recall / F1 (n=20) | 0.970 / 0.970 / 0.970 |
| Task success - use cases | 6/6 |
| Task success - negative/edge cases | 8/8 |
| Avg user turns to a submitted request | 6.75 |
| Citations checked / invalid ids / brackets mixing two cards | 211 / 0 / 0 |
| Reference numbers shown / backed by service + stored record | 4 / 4 |
| Failed service calls / of which showed a reference | 2 / 0 |
| Turn latency median / p95 / max (ms, 265 turns, 5 repeats) | 0.314 / 0.716 / 1.423 |

## Scenario results

| ID | Title | User turns | Result |
|---|---|---|---|
| UC1 | Several details in one message, recommendation, application with confirmation | 5 | PASS |
| UC2 | Missing details collected turn by turn, context-resolved numbers, invalid value re-asked | 9 | PASS |
| UC3 | User correction after a card is offered: dependent values re-checked | 6 | PASS |
| UC4 | Questions on card terms answered from the terms document with citations; context carried by 'it' | 5 | PASS |
| UC5 | Ambiguous reference, unavailable card, unknown card and out-of-scope request | 5 | PASS |
| UC6 | Mock issuer service failure, honest error, retry, and lookup of a non-existent record | 7 | PASS |
| N1 | Empty and whitespace-only input | 1 | PASS |
| N2 | Gibberish input | 1 | PASS |
| N3 | Out-of-range values rejected and re-asked | 2 | PASS |
| N4 | Income below the selected card's minimum: request blocked, eligible cards offered | 3 | PASS |
| N5 | User says no at the confirmation step | 4 | PASS |
| N6 | Over-long input | 1 | PASS |
| N7 | Confirmation and ordinal with nothing pending | 2 | PASS |
| N8 | No card satisfies the constraints | 2 | PASS |

## Slot errors

- "about 35,000 monthly, mostly groceries": missing ["('monthly_spend', 35000)"], extra ["('bare_amounts', 35000)"]
