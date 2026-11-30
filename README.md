# CardWise - Credit Card Product Advisor

Conversational AI (S1-26_AIMLCZG521) - Assignment 1, Phase I - **Group 153**

| Member | Registration No. |
|---|---|
| Aswathy H | 2025ab05203 |
| Srineveda R S | 2025ab05206 |
| Arthika G | 2025ab05180 |
| Jyoti | 2025aa05803 |

CardWise asks about a user's monthly card spend, where it goes and how much annual fee they will pay,
compares the 10 cards in a fixed synthetic catalogue (with clause-level citations to the card terms),
updates the recommendation when the user changes their mind, and files a mock pre-approval request
with the card issuer only after the user confirms. All banks, cards and terms are fictional.

---

## 1. Requirements

- Python 3.9 or newer (developed and tested on Python 3.13.5)
- No API keys, no internet access and no GPU needed

## 2. Setup

```bash
git clone https://github.com/2025ab05180/Sem3-Conversational-AI-Assignment-1.git
cd Sem3-Conversational-AI-Assignment-1
git checkout assignment-1          # the Phase I snapshot

python -m venv .venv
# Linux / macOS / Prayogshala terminal:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

## 3. Run the assistant

### Option A - web chat + REST API

```bash
python -m cardwise.api --port 8000
```

Open http://127.0.0.1:8000 for the chat page (the right-hand panel shows the live dialogue state and the
tool calls made in each turn). Interactive API docs are at http://127.0.0.1:8000/docs.
On a remote machine such as Prayogshala use `--host 0.0.0.0` and open the forwarded port.

Quick API check with curl:

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/api/chat -H "Content-Type: application/json" \
     -d '{"message": "I spend 40k a month, mostly on dining, fee up to 1000"}'
# the response contains a session_id - pass it back to continue the same conversation
curl -X POST http://127.0.0.1:8000/api/chat -H "Content-Type: application/json" \
     -d '{"session_id": "<id from above>", "message": "apply for the first one"}'
```

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | service status, catalogue version, number of cards / clauses |
| POST | `/api/sessions` | start a session, returns the greeting |
| POST | `/api/chat` | one turn: `{"session_id": "...", "message": "..."}` (omit `session_id` to start a new one) |
| GET | `/api/sessions/{id}` | dialogue state and full turn log of a session |
| GET | `/api/cards`, `/api/cards/{card_id}` | catalogue and the card's terms clauses |
| GET | `/api/applications/{app_id}` | look up a submitted mock application |

### Option B - terminal chat

```bash
python -m cardwise.cli            # plain chat
python -m cardwise.cli --debug    # also prints intent, extracted entities and tool calls per turn
```

Inside the chat, `/state` prints the dialogue state and `/quit` exits.

### Simulating an issuer outage (failure handling demo)

```bash
python -m cardwise.cli --fail-issuer orion
# or, for the web/API server:
CARDWISE_FAIL_ISSUERS=orion python -m cardwise.api          # Linux/macOS
$env:CARDWISE_FAIL_ISSUERS="orion"; python -m cardwise.api  # Windows PowerShell
```

Any call to Orion Bank's mock API then fails, and the assistant reports that nothing was submitted.

### Configuration (optional)

No configuration is required. Two environment variables can be set if needed:

| Variable | Default | Meaning |
|---|---|---|
| `CARDWISE_DB_PATH` | `runtime/cardwise.db` | SQLite file for sessions, turn logs and mock applications |
| `CARDWISE_FAIL_ISSUERS` | empty | comma-separated issuers whose mock API should fail (e.g. `orion`) |

## 4. Try these conversations

```
I spend about 40k a month, mostly on dining and online shopping. I'm okay with an annual fee up to 1000.
apply for the first one
my take home is 55k
actually make the fee limit 500          <- correction: the offered card no longer fits and is withdrawn
what's the late payment fee on the first one?
and does it have lounge access?          <- "it" = the card being discussed
compare it with Signature Travel
tell me about the platinum card          <- ambiguous: two cards match, the bot asks which
the nimbus one
apply for it
yes
status of my application
```

## 5. Tests

```bash
python -m pytest -v
```

105 tests: NLU (`tests/test_nlu.py`), recommender and terms retrieval (`tests/test_knowledge.py`),
dialogue state and manager (`tests/test_dialogue.py`), mock services and REST API
(`tests/test_services_api.py`), and the end-to-end scenarios (`tests/test_scenarios.py`), which replay
the six use cases UC1-UC6 and the eight negative/edge cases N1-N8 defined in `evaluation/scenarios.json`.

## 6. Transcripts and evaluation

```bash
python scripts/run_transcripts.py        # writes transcripts/UC1.md ... N8.md from real runs
python evaluation/evaluate.py --repeats 5  # writes evaluation/results/metrics.md and metrics.json
```

The evaluation reports intent accuracy / macro-F1 and slot F1 on a held-out labelled set,
task success over the scenarios, citation validity, action groundedness and per-turn latency.

Diagrams in `docs/diagrams/` can be regenerated with `pip install matplotlib` and
`python docs/diagrams/make_diagrams.py`.

## 7. Repository layout

```
cardwise/
  config.py               settings, assumptions, validation ranges
  bootstrap.py            wires all components together
  nlu/entities.py         slot / entity extraction (amounts, categories, fee, income, cards, ordinals)
  nlu/intent.py           rule-based intents + TF-IDF nearest-neighbour fallback
  dialogue/state.py       DialogueState, spend breakdown, slot validation
  dialogue/manager.py     dialogue policy: update, re-check, clarify, confirm, act
  dialogue/responses.py   response templates with clause citations
  knowledge/catalog.py    card catalogue loader and alias index
  knowledge/recommender.py  net-annual-value scoring and filters
  knowledge/retriever.py  BM25 search over card terms clauses
  services/issuer_gateway.py  mock issuer API (eligibility lookup, application write, status lookup)
  services/storage.py     SQLite persistence
  api/app.py              FastAPI app;  api/__main__.py  server entry point
  cli.py                  terminal client
data/                     card_catalog.json, card_terms.json, intent_examples.json (all synthetic)
web/index.html            chat page
tests/                    pytest suite
evaluation/               scenarios.json, runner.py, evaluate.py, nlu_testset.json, results/
scripts/run_transcripts.py
transcripts/              generated conversation transcripts
docs/diagrams/, docs/screenshots/
```
