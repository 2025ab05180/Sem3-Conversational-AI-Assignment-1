"""Draws the report diagrams (PNG) with matplotlib.

    pip install matplotlib
    python docs/diagrams/make_diagrams.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent
MEMBER_COLOURS = {
    "M1": "#d8ecff",  # Aswathy - NLU
    "M2": "#ffe8cc",  # Srineveda - dialogue
    "M3": "#dcf5dc",  # Arthika - knowledge
    "M4": "#f3e0f7",  # Jyoti - services / API
    "X": "#eeeeee",
}


def box(ax, x, y, w, h, text, colour="#ffffff", fs=9, bold=False, edge="#334155"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=colour, ec=edge, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True,
            fontweight="bold" if bold else "normal")


def arrow(ax, x1, y1, x2, y2, label="", fs=7.5, style="-|>", colour="#334155", rad=0.0, lx=0, ly=0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12, color=colour, lw=1.1,
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, fontsize=fs, ha="center", va="center",
                bbox=dict(fc="white", ec="none", pad=0.5))


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / name, dpi=170, bbox_inches="tight")
    plt.close(fig)


def high_level():
    fig, ax = canvas(13, 8.2)
    ax.text(6.5, 7.95, "Figure 1. CardWise high-level architecture", ha="center", fontsize=12, fontweight="bold")
    # clients
    box(ax, 0.4, 6.6, 2.6, 0.8, "Web chat page\n(web/index.html)", MEMBER_COLOURS["M4"])
    box(ax, 3.3, 6.6, 2.6, 0.8, "Any HTTP client\n(curl / Swagger /docs)", MEMBER_COLOURS["X"])
    box(ax, 6.2, 6.6, 2.6, 0.8, "Terminal client\n(cardwise/cli.py)", MEMBER_COLOURS["M4"])
    # api
    box(ax, 0.4, 5.2, 5.5, 0.9, "REST API - FastAPI (cardwise/api/app.py)\n/api/sessions  /api/chat  /api/sessions/{id}\n/api/cards  /api/applications/{id}  /health",
        MEMBER_COLOURS["M4"], fs=8)
    for x in (1.7, 4.6):
        arrow(ax, x, 6.6, x, 6.1, "HTTP/JSON" if x == 1.7 else "", fs=6.5, lx=0.45)
    arrow(ax, 7.5, 6.6, 7.5, 4.8, "in-process\ncall", fs=7, lx=0.55)
    # dialogue manager
    box(ax, 0.4, 2.35, 8.4, 2.45, "", "#fff7ee")
    ax.text(4.6, 4.6, "Dialogue Manager (cardwise/dialogue/manager.py)", ha="center", fontsize=9.5, fontweight="bold")
    box(ax, 0.6, 3.35, 2.4, 1.0, "NLU\nentities.py + intent.py\n(rules + TF-IDF 1-NN)", MEMBER_COLOURS["M1"], fs=8)
    box(ax, 3.4, 3.35, 2.4, 1.0, "Dialogue state\nstate.py\n(slots, phase, context)", MEMBER_COLOURS["M2"], fs=8)
    box(ax, 6.2, 3.35, 2.4, 1.0, "Policy / action selection\nmanager.py\n(validate, re-check, confirm)", MEMBER_COLOURS["M2"], fs=8)
    box(ax, 3.4, 2.5, 2.4, 0.65, "Response templates (NLG)\nresponses.py", MEMBER_COLOURS["M2"], fs=8)
    arrow(ax, 3.0, 3.85, 3.4, 3.85)
    arrow(ax, 5.8, 3.85, 6.2, 3.85)
    arrow(ax, 6.6, 3.35, 5.8, 2.85, rad=-0.2)
    arrow(ax, 3.2, 5.2, 3.2, 4.8, "1 turn", fs=7, lx=0.35)
    # knowledge + services
    box(ax, 9.3, 5.2, 3.4, 1.25, "Card catalogue\ncatalog.py\ndata/card_catalog.json (10 cards)", MEMBER_COLOURS["M3"], fs=8)
    box(ax, 9.3, 3.7, 3.4, 1.25, "Recommender\nrecommender.py\n(net annual value, filters)", MEMBER_COLOURS["M3"], fs=8)
    box(ax, 9.3, 2.2, 3.4, 1.25, "Terms retriever (BM25)\nretriever.py\ndata/card_terms.json (90 clauses)", MEMBER_COLOURS["M3"], fs=8)
    box(ax, 0.4, 0.4, 4.0, 1.4, "SQLite storage\nstorage.py\nsessions | turns | applications", MEMBER_COLOURS["M4"], fs=8)
    box(ax, 4.8, 0.4, 4.0, 1.4, "Mock issuer API\nissuer_gateway.py\ncheck_eligibility (lookup)\nsubmit_application (write)\nget_application (lookup)",
        MEMBER_COLOURS["M4"], fs=8)
    arrow(ax, 8.6, 4.05, 9.3, 4.3, "rank", fs=7, ly=0.15)
    arrow(ax, 8.6, 3.55, 9.3, 2.8, "search", fs=7, ly=-0.05, lx=0.1)
    arrow(ax, 11.0, 5.2, 11.0, 4.95)
    arrow(ax, 7.4, 3.35, 7.4, 1.8, "tool calls\n(write only\nafter 'yes')", fs=7, lx=0.75)
    arrow(ax, 4.8, 1.1, 4.4, 1.1)
    arrow(ax, 0.42, 5.4, 0.42, 1.8, "", rad=0.0)
    ax.text(0.25, 3.6, "load / save state, log turn", rotation=90, fontsize=7, va="center", ha="center",
            bbox=dict(fc="white", ec="none", pad=0.5))
    # legend
    lx = 9.3
    ax.text(lx, 1.6, "Module owner", fontsize=8.5, fontweight="bold")
    for i, (k, name) in enumerate([("M1", "Aswathy H - NLU"), ("M2", "Srineveda R S - dialogue"),
                                   ("M3", "Arthika G - knowledge/retrieval"), ("M4", "Jyoti - services/API/UI")]):
        ax.add_patch(FancyBboxPatch((lx, 1.25 - i * 0.3), 0.3, 0.2, boxstyle="round,pad=0.01", fc=MEMBER_COLOURS[k], ec="#334155"))
        ax.text(lx + 0.45, 1.35 - i * 0.3, name, fontsize=8, va="center")
    save(fig, "fig1_high_level_architecture.png")


def pipeline():
    fig, ax = canvas(13, 4.6)
    ax.text(6.5, 4.35, "Figure 2. User-to-response pipeline for one turn", ha="center", fontsize=12, fontweight="bold")
    steps = [
        ("1. Input guard\nempty / >600 chars", "M2"),
        ("2. Normalise\nlower-case, Rs, &,\n'per month'", "M1"),
        ("3. Remove refs\nAPP-ids, card names\n(alias index)", "M1"),
        ("4. Slot extraction\namounts -> category /\nfee / income / spend", "M1"),
        ("5. Intent\nrules first, then\nTF-IDF 1-NN >= 0.45", "M1"),
        ("6. Pending\nclarification?\n(ambiguity / amount)", "M2"),
    ]
    steps2 = [
        ("7. Update + validate\nslots, change log", "M2"),
        ("8. Re-check\ndependents\n(selection, eligibility)", "M2"),
        ("9. Act\nrank / search terms /\ncompare / issuer API", "M3"),
        ("10. Confirm gate\nwrite only after 'yes'", "M4"),
        ("11. Respond\ntemplates + [clause ids]", "M2"),
        ("12. Persist\nstate + turn log\n(SQLite)", "M4"),
    ]
    w, h = 1.85, 1.15
    for i, (t, m) in enumerate(steps):
        x = 0.3 + i * 2.1
        box(ax, x, 2.75, w, h, t, MEMBER_COLOURS[m], fs=7.8)
        if i:
            arrow(ax, x - 0.25, 3.32, x, 3.32)
    for i, (t, m) in enumerate(reversed(steps2)):
        x = 0.3 + i * 2.1
        box(ax, x, 0.7, w, h, t, MEMBER_COLOURS[m], fs=7.8)
        if i:
            arrow(ax, x, 1.27, x - 0.25, 1.27)
    arrow(ax, 0.3 + 5 * 2.1 + w / 2, 2.75, 0.3 + 5 * 2.1 + w / 2, 1.85)
    ax.text(6.5, 0.3, "Every factual line in step 11 carries the clause id it came from; step 9 only writes to the mock issuer "
            "when the user has said yes to a summary of exactly what will be sent (step 10).", ha="center", fontsize=8.5,
            style="italic")
    save(fig, "fig2_turn_pipeline.png")


def state_machine():
    fig, ax = canvas(13, 5.6)
    ax.text(6.5, 5.35, "Figure 3. Dialogue phases and transitions (DialogueState.phase)", ha="center", fontsize=12, fontweight="bold")
    boxes = {"collecting": (0.4, 1.9), "recommended": (3.1, 1.9), "card_selected": (5.8, 1.9),
             "awaiting_confirmation": (8.5, 2.3), "completed": (11.2, 1.6)}
    y, h = 2.6, 0.9
    for name, (x, w) in boxes.items():
        box(ax, x, y, w, h, name, MEMBER_COLOURS["M2"], fs=9, bold=True)
    mid = y + h / 2
    forward = [(2.3, 3.1, "spend, pattern\nand fee known"), (5.0, 5.8, "user picks\na card"),
               (7.7, 8.5, "income known,\neligible (lookup)"), (10.8, 11.2, "'yes' and\nsubmit OK")]
    for x1, x2, lab in forward:
        arrow(ax, x1, mid, x2, mid)
        ax.text((x1 + x2) / 2, 4.05, lab, ha="center", va="center", fontsize=7.5)
    # self loop on awaiting_confirmation
    arrow(ax, 10.2, y + h, 9.1, y + h, rad=0.9)
    ax.text(9.65, 4.65, "issuer API down: nothing written,\nstays here until 'retry'", ha="center", fontsize=7.5)
    # back edges (drawn below the boxes)
    arrow(ax, 9.4, y, 4.6, y, rad=-0.35)
    arrow(ax, 6.7, y, 4.4, y, rad=-0.45)
    ax.text(6.9, 0.95, "back to recommended: a correction makes the card unfit, the user says 'no',\n"
            "or the issuer says not eligible (nothing is submitted)", ha="center", fontsize=7.5)
    arrow(ax, 3.6, y, 1.4, y, rad=-0.5)
    ax.text(1.7, 1.35, "no card fits:\nask to relax a limit", ha="center", fontsize=7.5)
    ax.text(6.5, 0.2, "Corrections are accepted in every phase; after any slot change the manager re-runs the recommendation "
            "and re-checks the selected card (fee limit, income) before asking for confirmation again.", ha="center",
            fontsize=8.5, style="italic")
    save(fig, "fig3_dialogue_states.png")


def data_flow():
    fig, ax = canvas(13, 5.6)
    ax.text(6.5, 5.35, "Figure 4. Data flow and persistence", ha="center", fontsize=12, fontweight="bold")
    box(ax, 0.3, 3.7, 2.8, 0.9, "data/card_catalog.json\nfees, rates, caps, lounge,\nforex, min income, status", "#fffbe6", fs=7.8)
    box(ax, 0.3, 2.3, 2.8, 0.9, "data/card_terms.json\n90 MITC-style clauses\n<CARD>-<1..9>", "#fffbe6", fs=7.8)
    box(ax, 0.3, 0.9, 2.8, 0.9, "data/intent_examples.json\nlabelled utterances", "#fffbe6", fs=7.8)
    box(ax, 4.0, 3.7, 2.4, 0.9, "Catalog\n(alias index)", MEMBER_COLOURS["M3"], fs=8.5)
    box(ax, 4.0, 2.3, 2.4, 0.9, "TermsRetriever\n(BM25 index)", MEMBER_COLOURS["M3"], fs=8.5)
    box(ax, 4.0, 0.9, 2.4, 0.9, "ExampleIntentModel\n(TF-IDF vectors)", MEMBER_COLOURS["M1"], fs=8.5)
    for y in (4.15, 2.75, 1.35):
        arrow(ax, 3.1, y, 4.0, y, "load at start", fs=6.5, ly=0.18)
    box(ax, 7.3, 2.0, 2.4, 1.6, "DialogueManager\n+ DialogueState\n(one per session)", MEMBER_COLOURS["M2"], fs=8.5)
    arrow(ax, 6.4, 4.15, 7.3, 3.3)
    arrow(ax, 6.4, 2.75, 7.3, 2.75)
    arrow(ax, 6.4, 1.35, 7.3, 2.2)
    box(ax, 10.5, 3.6, 2.3, 1.2, "sessions\nsession_id, state_json,\nupdated_at", MEMBER_COLOURS["M4"], fs=7.8)
    box(ax, 10.5, 2.0, 2.3, 1.2, "turns\nuser_text, bot_text,\nintent, latency_ms", MEMBER_COLOURS["M4"], fs=7.8)
    box(ax, 10.5, 0.4, 2.3, 1.2, "applications\napp_id, card_id, status,\npayload_json", MEMBER_COLOURS["M4"], fs=7.8)
    ax.text(11.65, 4.95, "SQLite: runtime/cardwise.db", ha="center", fontsize=8.5, fontweight="bold")
    arrow(ax, 9.7, 3.2, 10.5, 4.1, "state JSON, loaded and saved\nby API/CLI every turn", fs=6.5, ly=0.25)
    arrow(ax, 9.7, 2.6, 10.5, 2.6, "append (API/CLI)", fs=6.5, ly=0.15)
    arrow(ax, 9.7, 2.1, 10.5, 1.0, "via IssuerGateway\n(write after 'yes',\nlookup by app id)", fs=6.5, lx=-0.3, ly=-0.1)
    ax.text(6.5, 0.05, "No personal identifiers are collected: an application stores only the card, income, spend profile and fee limit.",
            ha="center", fontsize=8.5, style="italic")
    save(fig, "fig4_data_flow.png")


if __name__ == "__main__":
    high_level()
    pipeline()
    state_machine()
    data_flow()
    print("diagrams written to", OUT)
