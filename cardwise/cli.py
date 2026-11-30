"""Terminal chat client.

    python -m cardwise.cli                      # normal run
    python -m cardwise.cli --debug              # also print intent, entities and tool calls
    python -m cardwise.cli --fail-issuer orion  # simulate Orion Bank's API being down

Commands inside the chat: /state (dump dialogue state), /quit
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid

from cardwise.bootstrap import build_manager


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="CardWise credit card advisor - terminal chat")
    parser.add_argument("--db", default=None, help="SQLite file (default: runtime/cardwise.db)")
    parser.add_argument("--fail-issuer", action="append", default=[], help="issuer whose mock API should fail")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    manager, storage = build_manager(args.db, args.fail_issuer)
    state = manager.new_state("cli-" + uuid.uuid4().hex[:8])
    print(f"[session {state.session_id}]  type /quit to exit, /state to see the dialogue state\n")
    print("Bot:", manager.greeting(), "\n")
    while True:
        try:
            text = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not sys.stdin.isatty():
            print(text)  # echo scripted input so saved logs read like a conversation
        if text.strip() == "/quit":
            break
        if text.strip() == "/state":
            print(json.dumps(state.to_dict(), indent=2), "\n")
            continue
        result = manager.handle(state, text)
        storage.save_session(state.session_id, state.to_dict())
        storage.log_turn(state.session_id, state.turn_count, text, result.reply, result.intent, 0.0)
        if args.debug:
            ent = {k: v for k, v in result.nlu.get("entities", {}).items() if v not in (None, False, [], {})}
            print(f"  [intent={result.intent} phase={result.phase} entities={ent} actions={result.actions}]")
        print("Bot:", result.reply, "\n")
        if result.intent == "goodbye":
            break


if __name__ == "__main__":
    main()
