#!/usr/bin/env python3
"""Split the messages log of each run into one JSONL file per supplier.

A file holds the original lines, unchanged and in order: the assistant messages that call
`chatbox` for that supplier and the tool results that carry its reply. A result belongs to the
call with the same run, agent and call ID. Two agents can use the same ID.

Older logs also parse. They name no agent, address a supplier with `to_email`, or send one
message to several `uids` and get back one result with a `responses` list.
"""

import argparse
import json
import re
import sys
from pathlib import Path

REPLIES = ("message_sent", "supplier_bankrupt", "broadcast_sent")


def recipients(arguments):
    """The suppliers a call addresses. A model can send malformed arguments, which reach nobody."""
    try:
        args = json.loads(arguments)
    except ValueError:
        return []
    if not isinstance(args, dict):
        return []
    found = []
    for to in filter(None, map(args.get, ("uid", "uids", "to_email"))):
        found += re.findall(r"[^,\s]+", to) if isinstance(to, str) else to
    return [u for u in found if isinstance(u, str)]


def parse_result(content):
    """Older logs can have a warning to the agent appended to the result."""
    text = re.sub(r"<system_warning>.*?</system_warning>", "", content, flags=re.DOTALL)
    try:
        result = json.loads(text)
    except ValueError:
        return {}
    return result if isinstance(result, dict) else {}


def extract_chatbox_conversations(lines, run_name, allow_partial=False):
    """Return {supplier address: [raw line, ...]} in message order."""
    conversations = {}
    calls = {}  # (run, agent, call ID) -> addressed suppliers
    for number, line in enumerate(lines, 1):
        try:
            msg = json.loads(line)
        except ValueError as e:
            if allow_partial:  # a killed run can end in half a line
                continue
            raise ValueError(f"{run_name}, line {number}: {e}") from e
        agent, suppliers = msg.get("agent_id", "solo"), []
        if msg.get("role") == "assistant":
            for call in msg.get("tool_calls") or ():
                if call["function"]["name"] == "chatbox":
                    to = recipients(call["function"]["arguments"])
                    calls[run_name, agent, call["id"]] = to
                    suppliers += to
                else:  # an ID can be used again for another tool
                    calls.pop((run_name, agent, call["id"]), None)
        elif msg.get("role") == "tool":
            suppliers = calls.get((run_name, agent, msg.get("tool_call_id")), [])
            result = parse_result(msg["content"]) if suppliers else {}
            if result.get("message") not in REPLIES:
                continue
            if "responses" in result:
                answered = {r.get("uid") for r in result["responses"]}
                suppliers = [s for s in suppliers if s in answered]
        for supplier in dict.fromkeys(suppliers):
            conversations.setdefault(supplier, []).append(line.rstrip("\n") + "\n")
    return conversations


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("log_dir", type=Path, help="Session directory, e.g. log/<session>")
    parser.add_argument("--output-dir", "-o", type=Path, help="Defaults to <log_dir>/chatbox")
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Skip unreadable lines and files, to look into a run that was killed",
    )
    args = parser.parse_args(argv)
    output = args.output_dir or args.log_dir / "chatbox"
    # Older sessions keep the logs at the top level.
    paths = sorted(args.log_dir.glob("trajectories/run_*_messages.jsonl")) or sorted(
        args.log_dir.glob("run_*_messages.jsonl")
    )
    if not paths:
        print(f"No run_*_messages.jsonl files in {args.log_dir}", file=sys.stderr)
        return 1
    failed = False
    for path in paths:
        run_name = path.name.removesuffix("_messages.jsonl")
        try:
            with path.open(encoding="utf-8") as fp:
                found = extract_chatbox_conversations(fp, run_name, args.allow_partial)
        except (OSError, ValueError, LookupError, TypeError) as e:
            print(f"{path}: {type(e).__name__}: {e}", file=sys.stderr)
            failed = True
            continue
        print(f"[{run_name}] {len(found)} suppliers")
        for supplier, raw in sorted(found.items()):
            name = re.sub(r"[/\\]", "_", supplier) + ".jsonl"
            (output / run_name).mkdir(parents=True, exist_ok=True)
            (output / run_name / name).write_text("".join(raw), encoding="utf-8")
            print(f"  {name}  ({len(raw)} messages)")
    print(f"Output written to {output}/")
    return int(failed and not args.allow_partial)


if __name__ == "__main__":
    sys.exit(main())
