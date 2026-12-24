#!/usr/bin/env python3
"""Launch one stage of the paired experiment with live models, then summarise it.

Usage:
    python evaluation/run_matrix.py --stage 1 --models M1 --seeds 1 --output-dir log/stage1
    python evaluation/run_matrix.py --stage 2 --models M1 M2 --seeds 1 2 3 --output-dir log/stage2
    python evaluation/run_matrix.py --stage 3 --models M1 M2 --seeds 4 5 6 --output-dir log/stage3 \\
        --stage2-dir log/stage2

Stages 1 and 2 run the eight cells of the board experiment. Stage 3 runs the cells that the
Stage 2 results select.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.ecommerce_agent import load_models_config
from evaluation.metrics import (
    BOARD_CELLS,
    load_matrix,
    print_matrix,
    select_stage3_cells,
    summarise_matrix,
    write_csv,
    write_json,
)
from evaluation.stage0_smoke import cell_args, cell_dir, launch
from run import LONGEST_YEAR

STAGES = {1: (90, 1), 2: (90, 3), 3: (365, 3)}  # stage -> days, seeds
MAX_TURNS = 22000  # 365 days x 20 calls x 3 replies at worst, rounded up


def pin(models):
    """What the block runs on, and a hash to notice a change. Neither shows a key or an address."""
    config = load_models_config()
    entries = dict({m: config["models"][m] for m in models}, npc_tools=config["npc_tools"])
    for entry in entries.values():
        entry.pop("api_key", None)  # may be rotated during a stage
    text = json.dumps(entries, sort_keys=True)
    for entry in entries.values():
        entry.pop("base_url", None)
    npc = entries.pop("npc_tools")
    return dict(
        models=entries, npc_tools=npc, config_sha256=hashlib.sha256(text.encode()).hexdigest()
    )


def stage3_cells(stage2_dir, models, seeds):
    """Check Stage 2 again from its logs and select from that, not from its summary file."""
    manifest = json.loads((stage2_dir / "matrix_manifest.json").read_text(encoding="utf-8"))
    if manifest["stage"] != 2 or set(manifest["models"]) != set(models):
        raise ValueError(f"{stage2_dir} is not a Stage 2 block of these models")
    if used := set(manifest["seeds"]) & set(seeds):
        raise ValueError(f"Stage 3 needs fresh seeds, but Stage 2 used {sorted(used)}")
    records, errors = load_matrix(stage2_dir)
    expected = len(BOARD_CELLS) * len(models) * len(manifest["seeds"])
    if errors or len(records) != expected:
        raise ValueError("\n".join([f"Stage 2 has {len(records)}/{expected} valid runs", *errors]))
    names = select_stage3_cells(records, manifest["seeds"])["cells"]
    return [cell for cell, name in BOARD_CELLS.items() if name in names]


def main(argv=None, launch=launch):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", type=int, choices=STAGES, required=True)
    parser.add_argument("--models", nargs="+", required=True, help="One or two model families")
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="Must not exist yet")
    parser.add_argument("--max-days", type=int, choices=(90, 365), help="Default: by stage")
    parser.add_argument("--max-turns", type=int, default=MAX_TURNS)
    parser.add_argument("--stage2-dir", type=Path, help="Finished Stage 2 block, for Stage 3")
    args = parser.parse_args(argv)
    days, n_seeds = STAGES[args.stage]
    days = args.max_days or days
    if len(set(args.models)) != len(args.models) or len(args.models) > 2:
        parser.error("--models takes one or two different models")
    if len(set(args.seeds)) != len(args.seeds) or len(args.seeds) != n_seeds:
        parser.error(f"Stage {args.stage} takes {n_seeds} different --seeds")
    if args.max_turns <= LONGEST_YEAR:
        parser.error(f"--max-turns must be over {LONGEST_YEAR}")
    if (args.stage == 3) != (args.stage2_dir is not None):
        parser.error("--stage2-dir belongs to Stage 3, which needs it")
    if args.output_dir.exists():
        parser.error(f"{args.output_dir} exists already")
    try:
        pinned = pin(args.models)
        cells = list(BOARD_CELLS)
        if args.stage == 3:
            cells = stage3_cells(args.stage2_dir, args.models, args.seeds)
    except (OSError, LookupError, ValueError) as e:
        parser.error(f"{type(e).__name__}: {e}")

    plan = [
        dict(
            cell=BOARD_CELLS[cell],
            args=cell_args(
                *cell,
                model=model,
                seed=seed,
                days=days,
                session=cell_dir(args.output_dir / f"model_{i}" / f"seed_{seed}", *cell),
            )
            + ["--max-turns", str(args.max_turns)],
        )
        for seed in args.seeds
        for i, model in enumerate(args.models, 1)
        for cell in cells
    ]
    args.output_dir.mkdir(parents=True)
    write_json(
        args.output_dir / "matrix_manifest.json",
        dict(
            stage=args.stage,
            seeds=args.seeds,
            max_days=days,
            max_turns=args.max_turns,
            cells=[BOARD_CELLS[cell] for cell in cells],
            **pinned,
            runs=plan,
        ),
    )
    errors = []
    # ponytail: one run at a time. Run them in parallel if a stage takes too long.
    for n, run in enumerate(plan, 1):
        if pin(args.models) != pinned:
            errors.append(f"the model config changed, so run {n} and later were not launched")
            break
        print(f"[{n}/{len(plan)}] run.py {' '.join(run['args'])}", flush=True)
        if code := launch(run["args"]):
            errors.append(f"run {n} ({run['cell']}) ended with exit code {code}")

    records, invalid = load_matrix(args.output_dir)
    errors += invalid
    if len(records) != len(plan):
        errors.append(f"{len(records)}/{len(plan)} runs are valid")
    report = dict(summarise_matrix(records, args.seeds), errors=errors)
    write_json(args.output_dir / "matrix_summary.json", dict(runs=records, **report))
    write_csv(args.output_dir / "matrix_summary.csv", report["summary"])
    print_matrix([], report)
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
