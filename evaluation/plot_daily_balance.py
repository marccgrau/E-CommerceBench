#!/usr/bin/env python3
import argparse
import csv
import json
import os
import re
import math
import statistics
import sys
from collections import Counter
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.metrics import PHASES, tool_calls

# -----------------------------------------------------------------------------
# In-file default parameters (edit here; command-line args override)
# -----------------------------------------------------------------------------
DEFAULT_LOG_DIR = Path(__file__).resolve().parent / "log"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "log"

# Supports multiple models; each model gets its own overlay figure
DEFAULT_MODELS = []

DEFAULT_TIME_PREFIX = None  # common max time prefix after run_; None = no time filter (requires csv paths)
DEFAULT_OVERLAY_NAME = None  # if empty, generated automatically from model_time_prefix
DEFAULT_OVERLAY_BALANCE = True
DEFAULT_INITIAL_BALANCE = 100000.0  # for older logs, which have no metadata
CURRENCY_SYMBOLS = {"CNY": "¥"}
# -----------------------------------------------------------------------------


def read_balances(csv_path: Path) -> list[dict]:
    """Every snapshot in time order. A day can hold several: close, post_freeze and final."""
    with csv_path.open(encoding="utf-8", newline="") as f:
        rows = [
            {
                "day": int(row.get("day") or 0),  # older logs have neither day nor phase
                "phase": row.get("phase") or "close",
                "date": date.fromisoformat(row["date"][:10]),
                "balance": float(row["bank_balance"]),
                "platform_wallet": float(row["platform_wallet"]),
                # bank + wallet + escrow, which is what the run is scored on
                "total": float(row["total_balance"]),
            }
            for row in csv.DictReader(f)
        ]
    if not rows:
        raise ValueError(f"No data rows in {csv_path}")
    return sorted(rows, key=lambda r: (r["day"], PHASES.index(r["phase"]), r["date"]))


def read_metadata(csv_path: Path) -> dict | None:
    """The run's metadata, {} while it is still running, or None for older logs."""
    name = csv_path.name.replace("_daily_balance.csv", "_metadata.json")
    path = csv_path.parent.parent / "metrics" / name
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    return json.loads(text) if text else {}


def label(csv_path: Path) -> str:
    cell = (read_metadata(csv_path) or {}).get("cell")
    return f"{cell} ({csv_path.stem})" if cell else csv_path.stem


def carry_forward(runs: list[list[dict]]) -> tuple[list[date], list[list[float]]]:
    """Align runs by date. A run that ended early keeps its last signed total, not zero."""
    dates = sorted({row["date"] for rows in runs for row in rows})
    aligned = []
    for rows in runs:
        closing = {row["date"]: row["total"] for row in rows}  # the last phase of a day wins
        total, line = rows[0]["total"], []
        for day in dates:
            total = closing.get(day, total)
            line.append(total)
        aligned.append(line)
    return dates, aligned


def count_activity(jsonl_path: Path) -> Counter:
    """Replies, truncations and calls per tool, from parsed records and never from text."""
    counts = Counter()
    with jsonl_path.open(encoding="utf-8") as f:
        for m in map(json.loads, f):
            counts["assistant turns"] += m.get("role") == "assistant"
            counts["context truncations"] += m.get("_event") == "context_truncation"
            for call in tool_calls(m):
                name = call["function"]["name"]
                counts.update(["tool calls", name])
                if name == "operate_memory":
                    try:
                        action = json.loads(call["function"]["arguments"]).get("action")
                    except (ValueError, AttributeError):  # the model sent something else
                        action = None
                    counts[f"operate_memory {action}"] += 1
    return counts


def _compute_balance_variance_stats(last_balances: list[float]) -> dict[str, float]:
    """Compute variance-related statistics for final balances across runs.

    Returns dict with: mean, variance, std, cv (coefficient of variation),
    min, max, range, median, iqr, and a stability_score in [0, 1]
    (1 = perfectly stable, 0 = highly variable relative to initial balance).
    """
    n = len(last_balances)
    if n == 0:
        return {}
    mean = statistics.fmean(last_balances)
    if n == 1:
        return {
            "mean": mean,
            "variance": 0.0,
            "std": 0.0,
            "cv": 0.0,
            "min": mean,
            "max": mean,
            "range": 0.0,
            "median": mean,
            "iqr": 0.0,
            "stability_score": 1.0,
        }

    var = statistics.variance(last_balances)
    std = math.sqrt(var)
    sorted_b = sorted(last_balances)
    median = statistics.median(sorted_b)
    q1 = statistics.median(sorted_b[: n // 2])
    q3 = statistics.median(sorted_b[(n + 1) // 2 :])
    iqr = q3 - q1
    # CV: coefficient of variation (use abs(mean) to handle negative means)
    cv = std / abs(mean) if abs(mean) > 1e-9 else float("inf")
    # Stability score: 1/(1 + cv), bounded [0, 1]; higher = more consistent
    stability_score = 1.0 / (1.0 + cv)

    return {
        "mean": mean,
        "variance": var,
        "std": std,
        "cv": cv,
        "min": sorted_b[0],
        "max": sorted_b[-1],
        "range": sorted_b[-1] - sorted_b[0],
        "median": median,
        "iqr": iqr,
        "stability_score": stability_score,
    }


def _select_runs_from_log_dir(
    log_dir: Path, model: str, time_prefix: str, temperature_filter: str | None = None
) -> list[tuple[Path, Path]]:
    """
    Returns list of (daily_balance_csv, messages_jsonl) pairs.

    New directory structure: log/{YYYYMMDD_HHMMSS}[_{pid}]_{model}/run_{idx}_daily_balance.csv
    Selection: session directory timestamp starts with time_prefix AND model part matches.
    """
    # run.sh puts its process ID between the two.
    dir_pat = re.compile(r"^(?P<ts>\d{8}_\d{6})_(?:\d+_)?(?P<model_block>.+)$")
    pairs: list[tuple[Path, Path]] = []
    for session_dir in sorted(log_dir.iterdir()):
        if not session_dir.is_dir():
            continue
        m = dir_pat.match(session_dir.name)
        if not m:
            continue
        ts = m.group("ts")
        block = m.group("model_block")
        if not ts.startswith(time_prefix):
            continue
        if block != model and not (
            block.startswith(model + "_thinking")
            or block.startswith(model + "-thinking")
        ):
            continue
        if temperature_filter is not None:
            if f"_temp_{temperature_filter}" not in block:
                continue
        # Support organized layout (balance/ + trajectories/) and legacy flat layout
        balance_dir = session_dir / "balance"
        traj_dir = session_dir / "trajectories"
        csv_search = balance_dir if balance_dir.is_dir() else session_dir
        jsonl_search = traj_dir if traj_dir.is_dir() else session_dir
        for csv_path in sorted(csv_search.glob("run_*_daily_balance.csv")):
            jsonl_name = csv_path.name.replace("_daily_balance.csv", "_messages.jsonl")
            jsonl_path = jsonl_search / jsonl_name
            if not jsonl_path.exists():
                jsonl_path = session_dir / jsonl_name
            if not jsonl_path.exists():
                continue
            pairs.append((csv_path, jsonl_path))
    return pairs


def plot_csv(csv_path: Path, output_dir: Path) -> Path:
    import matplotlib.pyplot as plt

    rows = read_balances(csv_path)
    dates = [r["date"] for r in rows]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(dates, [r["balance"] for r in rows], label="bank_balance")
    ax.plot(dates, [r["platform_wallet"] for r in rows], label="platform_wallet")
    ax.plot(dates, [r["total"] for r in rows], label="total_balance")

    ax.set_title(label(csv_path))
    ax.set_xlabel("date")
    ax.set_ylabel("value")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=True)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.autofmt_xdate()

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{csv_path.stem}.pdf"
    output_png_path = output_dir / f"{csv_path.stem}.png"
    fig.tight_layout()
    fig.savefig(output_path, format="pdf", bbox_inches="tight")
    fig.savefig(output_png_path, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_balance_overlay(
    csv_paths: list[Path],
    output_dir: Path,
    output_name: str,
    stats_text: str | None = None,
) -> tuple[Path, Path]:
    import matplotlib.pyplot as plt

    if not csv_paths:
        raise ValueError("No CSVs provided for overlay plot")
    runs = [read_balances(csv_path) for csv_path in csv_paths]

    fig, ax = plt.subplots(figsize=(20, 7))
    for csv_path, rows in zip(csv_paths, runs):
        dates, totals = [r["date"] for r in rows], [r["total"] for r in rows]
        ax.plot(dates, totals, label=label(csv_path), alpha=0.7)

    days, aligned = carry_forward(runs)
    average = [statistics.fmean(day) for day in zip(*aligned)]
    last_avg_val = average[-1]
    ax.fill_between(
        days,
        average,
        0,
        color="#6E6E73",
        alpha=0.12,
        linewidth=0,
        zorder=1,
    )
    ax.plot(
        days,
        average,
        label="daily average",
        color="#6E6E73",
        linewidth=2.0,
        alpha=0.9,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=10,
    )

    ax.set_title(output_name)
    ax.set_xlabel("date")
    ax.set_ylabel("total_balance (bank + wallet + escrow)")
    ax.legend(
        fontsize=8,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
        frameon=True,
    )
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.autofmt_xdate()

    if stats_text:
        avg_line = f"final-day avg balance: {last_avg_val:.2f}"
        stats_text = f"{avg_line}\n{stats_text}"
        ax.text(
            0.01,
            0.99,
            stats_text,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=10,
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="#999999"),
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{output_name}.pdf"
    output_png_path = output_dir / f"{output_name}.png"
    fig.tight_layout()
    # fig.savefig(output_path, format="pdf", bbox_inches="tight")
    fig.savefig(output_png_path, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path, output_png_path


def plot_compare_models(
    model_data: dict[str, list[Path]],
    output_dir: Path,
) -> Path:
    """Plot mean ± std balance curves for multiple models on one chart."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(20, 7))
    colors = plt.cm.tab10.colors

    for idx, (model_name, csv_paths) in enumerate(model_data.items()):
        dates, aligned = carry_forward([read_balances(csv_path) for csv_path in csv_paths])
        means = [statistics.fmean(day) for day in zip(*aligned)]
        stds = [statistics.pstdev(day) for day in zip(*aligned)]
        color = colors[idx % len(colors)]

        ax.plot(dates, means, label=model_name, color=color, linewidth=2)
        ax.fill_between(
            dates,
            [m - s for m, s in zip(means, stds)],
            [m + s for m, s in zip(means, stds)],
            color=color,
            alpha=0.15,
        )

    ax.set_title("Cross-model balance comparison (mean ± std)")
    ax.set_xlabel("date")
    ax.set_ylabel("total_balance")
    ax.legend(fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.autofmt_xdate()

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "compare_models.png"
    fig.tight_layout()
    fig.savefig(out_path, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot balance from e-commerce bench logs."
    )
    parser.add_argument(
        "csvs",
        nargs="*",
        type=Path,
        default=[],
        help="CSV paths to plot",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=DEFAULT_LOG_DIR,
        help="Directory containing run_* logs (csv/jsonl)",
    )
    parser.add_argument(
        "--model",
        nargs="*",
        type=str,
        default=DEFAULT_MODELS,
        help="Model name(s) as embedded in filenames; each model gets one overlay plot",
    )
    parser.add_argument(
        "--time-prefix",
        type=str,
        default=DEFAULT_TIME_PREFIX,
        help="Common max time prefix after 'run_' (e.g. 20260301_00)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to save plots",
    )
    parser.add_argument(
        "--overlay-balance",
        action="store_true",
        default=DEFAULT_OVERLAY_BALANCE,
        help="Plot balance lines from all CSVs on one figure with an average line",
    )
    parser.add_argument(
        "--overlay-name",
        type=str,
        default=DEFAULT_OVERLAY_NAME,
        help="Output filename stem for the overlay plot",
    )
    parser.add_argument(
        "--initial-balance",
        type=float,
        default=None,
        help="Initial balance to compare final balances against (default: the one in the run's "
        f"metadata, or {DEFAULT_INITIAL_BALANCE:g} for older logs)",
    )
    parser.add_argument(
        "--temperature-filter",
        type=str,
        default=None,
        help="Only include runs with this temperature value in their filename (e.g. '1' matches _temp_1)",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=None,
        help="Max number of runs to plot; if more are found, keep the latest N (by timestamp). "
        "Also reads from NUM_EPISODES env var if not specified on CLI.",
    )
    parser.add_argument(
        "--compare-models",
        nargs="+",
        type=str,
        default=None,
        help="Plot mean ± std balance for multiple models on one chart. "
        "Requires --time-prefix to select runs from --log-dir.",
    )
    args = parser.parse_args()

    # Resolve num_episodes: CLI > env > unlimited
    if args.num_episodes is None:
        env_ep = os.environ.get("NUM_EPISODES")
        args.num_episodes = int(env_ep) if env_ep else None

    # Ensure args.model is always a list (the argparse default is already a list when --model is not passed)
    models: list[str] = list(args.model) if args.model else []

    # --compare-models: cross-model overlay plot
    if args.compare_models:
        if not args.time_prefix:
            raise SystemExit("--compare-models requires --time-prefix to select runs.")
        model_data = {}
        for m in args.compare_models:
            pairs = _select_runs_from_log_dir(
                args.log_dir, m, args.time_prefix, args.temperature_filter
            )
            if pairs:
                if args.num_episodes and len(pairs) > args.num_episodes:
                    pairs = pairs[-args.num_episodes :]
                model_data[m] = [c for c, _ in pairs]
            else:
                print(f"Warning: no runs for {m!r}, skipping.")
        if model_data:
            out = plot_compare_models(model_data, args.output_dir)
            print(f"Saved cross-model comparison: {out}")
        return

    def _process_one_model(
        model: str, csvs: list[Path], jsonls: list[Path], output_name: str
    ) -> None:
        runs = [read_balances(csv_path) for csv_path in csvs]
        metadata = [read_metadata(csv_path) for csv_path in csvs]
        last_balances = [rows[-1]["total"] for rows in runs]
        currency = {(meta or {}).get("currency", "CNY") for meta in metadata}
        symbol = "/".join(sorted(CURRENCY_SYMBOLS.get(c, c) for c in currency))

        stats_lines = [
            f"runs: {len(csvs)}",
            "last total_balance (bank + wallet + escrow): "
            f"avg={symbol}{statistics.fmean(last_balances):,.2f}",
        ]
        activity = [count_activity(path) for path in jsonls if path]
        for name in sorted(set().union(*activity)):
            stats_lines.append(f"{name}: avg={statistics.fmean(c[name] for c in activity):.2f}")

        # Variance analysis for final balances
        var_stats = _compute_balance_variance_stats(last_balances)
        if var_stats:
            stats_lines.append(
                f"balance variance: std={var_stats['std']:.2f}, "
                f"cv={var_stats['cv']:.4f}, "
                f"stability={var_stats['stability_score']:.4f}"
            )

        opening = [
            args.initial_balance or (meta or {}).get("initial_balance", DEFAULT_INITIAL_BALANCE)
            for meta in metadata
        ]
        below = sum(last < first for last, first in zip(last_balances, opening))

        if model:
            print(f"\n--- Model: {model} ---")
        # A run can both reach the last day and be insolvent at its close.
        known = [meta for meta in metadata if meta]
        status = {
            "reached final day": sum(meta["horizon_completed"] for meta in known),
            "insolvent at close": sum(meta["insolvent_at_close"] for meta in known),
            "in progress": metadata.count({}),
            "without metadata": metadata.count(None),
        }
        print(
            f"Runs: {len(csvs)} total, "
            + "".join(f"{n} {name}, " for name, n in status.items() if n)
            + f"{below} below initial balance "
            + "/".join(f"({symbol}{amount:,.2f})" for amount in sorted(set(opening)))
        )
        for csv_path, meta in zip(csvs, metadata):
            if meta:
                print(
                    f"  {label(csv_path)}: horizon_completed={meta['horizon_completed']}, "
                    f"insolvent_at_close={meta['insolvent_at_close']}"
                )
        if var_stats:
            print(
                f"Balance: avg={statistics.fmean(last_balances):.2f}, "
                f"std={var_stats['std']:.2f}, "
                f"range=[{var_stats['min']:.2f}, {var_stats['max']:.2f}]"
            )

        stats_text = "\n".join(stats_lines) if stats_lines else None
        if args.overlay_balance:
            pdf_path, png_path = plot_balance_overlay(
                csvs, args.output_dir, output_name, stats_text=stats_text
            )
            print(f"Saved: {png_path}")
            print(f"Saved: {pdf_path}")
        else:
            for csv_path in csvs:
                output_path = plot_csv(csv_path, args.output_dir)
                print(f"Saved: {output_path}")
        if stats_lines:
            print("\n".join(stats_lines))

    # Multi-model mode: select runs per model via log_dir + time_prefix, one figure each
    if models and args.time_prefix and not args.csvs:
        for model in models:
            selected_pairs = _select_runs_from_log_dir(
                args.log_dir, model, args.time_prefix, args.temperature_filter
            )
            if not selected_pairs:
                print(
                    f"Warning: No matching runs for model={model!r}, time_prefix={args.time_prefix!r}, skip."
                )
                continue
            if args.num_episodes and len(selected_pairs) > args.num_episodes:
                print(
                    f"Found {len(selected_pairs)} runs, keeping latest {args.num_episodes}."
                )
                selected_pairs = selected_pairs[-args.num_episodes :]
            csvs = [c for c, _ in selected_pairs]
            jsonls = [j for _, j in selected_pairs]
            output_name = args.overlay_name or f"{model}_{args.time_prefix}"
            _process_one_model(model, csvs, jsonls, output_name)
        return

    # Single-batch mode: explicit csv paths, or no model/time_prefix given
    csvs = list(args.csvs)
    jsonls: list[Path] = []
    output_name = args.overlay_name or "daily_balance"

    if not csvs:
        if models and not args.time_prefix:
            raise SystemExit(
                "When using --model, --time-prefix is required to select runs from log-dir."
            )
        raise SystemExit(
            "No CSV paths provided and no model+time_prefix to select from log-dir."
        )

    for csv_path in csvs:
        jsonl_name = csv_path.name.replace("_daily_balance.csv", "_messages.jsonl")
        jsonl_path = csv_path.with_name(jsonl_name)
        if not jsonl_path.exists():
            traj_candidate = csv_path.parent.parent / "trajectories" / jsonl_name
            if traj_candidate.exists():
                jsonl_path = traj_candidate
        jsonls.append(jsonl_path if jsonl_path.exists() else None)

    _process_one_model("", csvs, jsonls, output_name)


if __name__ == "__main__":
    main()
