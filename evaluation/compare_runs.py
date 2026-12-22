#!/usr/bin/env python3
"""Score finished runs side by side. Any run that cannot be scored fails the whole comparison.

Usage:
    python evaluation/compare_runs.py log/<session>/
    python evaluation/compare_runs.py log/session_a/ log/session_b/ --json report.json
    python evaluation/compare_runs.py log/ --models gemini-3.5-flash --csv runs.csv
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.metrics import load_matrix, print_matrix, summarise_matrix, write_csv, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="+", type=Path, help="Sessions, or directories of sessions")
    parser.add_argument("--models", nargs="+", help="Only sessions with one of these in their name")
    parser.add_argument("--csv", type=Path, help="Write one row per run to this file")
    parser.add_argument("--json", type=Path, help="Write the runs and all summaries to this file")
    args = parser.parse_args(argv)
    paths = args.paths
    if args.models:
        wanted = [m.lower() for m in args.models]
        paths = [
            d
            for base in paths
            for d in sorted(base.iterdir())
            if d.is_dir() and any(m in d.name.lower() for m in wanted)
        ]
    records, errors = load_matrix(*paths)
    if not records and not errors:
        errors = ["no runs found"]
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    report = summarise_matrix(records)
    print_matrix(records, report)
    if args.csv:
        write_csv(args.csv, records)
    if args.json:
        write_json(args.json, dict(runs=records, **report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
