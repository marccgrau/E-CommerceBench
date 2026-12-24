#!/usr/bin/env python3
"""Stage 0: the offline suite, then every cell for ten days with a live model.

Usage:
    python evaluation/stage0_smoke.py --model gemini-3.5-flash --seed 100 \\
        --output-dir log/stage0_$(date +%Y%m%d_%H%M%S)
    python evaluation/stage0_smoke.py --model gemini-3.5-flash --seed 100 --cells flat_b1 \\
        --output-dir log/flat
    python evaluation/stage0_smoke.py --scripted-only

A failed suite stops everything before a token is spent. Each cell runs once. A cell whose
agents never read each other's posts fails, because drawing again until they do would hide it.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.metrics import (
    CELLS,
    RunValidationError,
    load_and_validate_run,
    peer_deliveries,
    score_run,
    write_json,
)

DAYS = 10
SUITE = [
    f"tests.test_{name}"
    for name in (
        "multi_agent_env",
        "checkpoint",
        "flat_team",
        "head_office",
        "mform_isolated_budgets",
        "open_prose_board_b1",
        "uform_order_gate",
        "typed_schema_board_b2",
        "write_gated_board_b3",
        "eval_and_stage0",
    )
]
IN_SUITE = "ECBENCH_STAGE0_SUITE"  # the suite tests this script, so it must not start itself again


def run_suite():
    print("Phase 1: the offline suite", flush=True)
    command = [sys.executable, "-B", "-m", "unittest", *SUITE]
    return subprocess.run(command, cwd=ROOT, env={**os.environ, IN_SUITE: "1"}).returncode


def cell_dir(base, form, mode):
    return Path(base).resolve() / f"{form}_{mode}"


def cell_args(form, mode, *, model, seed, days, session):
    """The run.py arguments of one cell."""
    return [
        *("--model", model, "--org-form", form, "--board-mode", mode),
        *("--seed", str(seed), "--max-days", str(days), "--log-dir", str(session)),
    ]


def launch(args):
    """Run one cell with the live models and return its exit code."""
    return subprocess.run([sys.executable, "-B", str(ROOT / "run.py"), *args], cwd=ROOT).returncode


def judge(output_dir, seed, wanted=CELLS):
    """Hold the finished cells against every Stage 0 gate. Launches nothing."""
    cells, settings = {}, set()
    for (form, mode), name in wanted.items():
        session, problems, peers = cell_dir(output_dir, form, mode), [], None
        try:
            run = load_and_validate_run(session)
            settings.add(json.dumps([score_run(run)[k] for k in ("model", "settings")]))
        except RunValidationError as e:
            problems.append(str(e))
        else:
            meta, peers = run.meta, len(peer_deliveries(run))
            if (meta["cell"], meta["seed"]) != (name, seed):
                problems.append(f"holds {meta['cell']} with seed {meta['seed']}")
            if meta["final_day"] != DAYS or not meta["horizon_completed"]:
                problems.append(f"completed {meta['final_day']} of {DAYS} days")
            if mode != "none" and not peers:
                problems.append("nonparticipation")
        cells[name] = dict(
            directory=str(session),
            status=f"FAILED ({'; '.join(problems)})" if problems else "PASSED",
            peer_deliveries=peers,
        )
    problems = []
    expected = {cell_dir(output_dir, *cell) for cell in wanted}
    if strange := {d for d in Path(output_dir).resolve().iterdir() if d.is_dir()} - expected:
        problems.append(f"unexpected directories: {sorted(map(str, strange))}")
    if len(settings) > 1:
        problems.append("the cells ran with different model or NPC settings")
    passed = not problems and all(c["status"] == "PASSED" for c in cells.values())
    return dict(passed=passed, seed=seed, days=DAYS, problems=problems, cells=cells)


def main(argv=None, launch=launch, suite=run_suite):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", help="Model key from models_config.json")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-dir", type=Path, help="A directory that does not exist yet")
    names = {f"{form}_{mode}": (form, mode) for form, mode in CELLS}
    parser.add_argument(
        "--cells", nargs="+", choices=names, default=names, help="Only these cells (default: all)"
    )
    parser.add_argument("--scripted-only", action="store_true", help="Stop after the offline suite")
    args = parser.parse_args(argv)
    if not args.scripted_only:
        if None in (args.model, args.seed, args.output_dir):
            parser.error("the live cells need --model, --seed and --output-dir")
        if args.output_dir.exists():
            parser.error(f"{args.output_dir} exists already")

    if suite():
        print("Phase 1 failed, so no cell was launched", file=sys.stderr)
        return 1
    if args.scripted_only:
        return 0

    cells = {cell: CELLS[cell] for name, cell in names.items() if name in args.cells}
    print(f"Phase 2: {len(cells)} live cells of {DAYS} days", flush=True)
    args.output_dir.mkdir(parents=True)
    codes = {}
    for form, mode in cells:
        session = cell_dir(args.output_dir, form, mode)
        run = cell_args(form, mode, model=args.model, seed=args.seed, days=DAYS, session=session)
        codes[CELLS[form, mode]] = launch(run)
    report = judge(args.output_dir, args.seed, cells)
    for name, code in codes.items():
        cell = report["cells"][name]
        cell["exit_code"] = code
        if code and cell["status"] == "PASSED":
            cell["status"], report["passed"] = f"FAILED (exit code {code})", False
        print(f"{name}: {cell['status']}")
    for problem in report["problems"]:
        print(problem)
    write_json(args.output_dir / "stage0_report.json", dict(report, model=args.model))
    print(f"Stage 0 {'passed' if report['passed'] else 'FAILED'}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
