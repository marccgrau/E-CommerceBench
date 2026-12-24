"""Load finished runs, refuse those that cannot be scored, and score the rest.

Every ratio is None when there is nothing to divide by, and its denominator is reported with it.
"""

import csv
import json
import math
import re
import statistics
from collections import Counter, deque
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

from agent.ecommerce_tool_manager import SCORED_REASONS
from agent.observations import Observation, ObservationRegistry
from board.gate import PROVENANCE_ERROR_CODES, ProvenanceError, verify_b3_provenance
from board.schema import FIELD_TO_SOURCE
from tools import BOARD_TOOLS
from tools.ecommerce_env import DATA_DIR, DIVISIONAL, HEAD_OFFICE, peak_drawdown

BOARDS = ("b1", "b2", "b3")
CELLS = {  # (org_form, board_mode) -> the cell name in the metadata
    ("solo", "none"): "Solo",
    ("flat", "b1"): "Flat × B1",
    ("m-form", "b1"): "M-Form × B1",
    ("holding", "none"): "Holding × No-Board",
    **{
        (form, mode): f"{form.title()} × {mode.upper()}"
        for form in ("holding", "u-form")
        for mode in BOARDS
    },
}
PHASES = ("opening", "close", "post_freeze", "final")
FILES = dict(
    meta="metrics/{}_metadata.json",
    analysis="metrics/{}_analysis.json",
    balance="balance/{}_daily_balance.csv",
    messages="trajectories/{}_messages.jsonl",
    usage="trajectories/{}_usage.jsonl",
    observations="trajectories/{}_observations.jsonl",
)
BOARD_EVENTS = {
    "post_admitted",
    "post_rejected",
    "draft_stashed",
    "manual_memo_evicted",
    "delta_read",
    "history_read",
    "read_failed",
    "read_rejected",
}
COORDINATION_TOOLS = BOARD_TOOLS | {"operate_memory", "check_pending_payments"}
FACTUAL = ("fact", "fail", "order_proposal")
VERDICTS = ("verified", "false", "unsupported")
CENT = 0.01


class RunValidationError(ValueError):
    """The run is incomplete, tainted or inconsistent, so no score may be computed from it."""


@contextmanager
def _refusing(label):
    try:
        yield
    except RunValidationError:
        raise
    except (OSError, ValueError, LookupError, TypeError, AttributeError) as e:
        raise RunValidationError(f"{label}: missing or malformed: {type(e).__name__}: {e}") from e


def ratio(part, whole):
    return part / whole if whole else None


# ---- loading and validation (Spec 08 section 3.1) ----


def _parse(path):
    def number(value):
        if not math.isfinite(value := float(value)):
            raise ValueError("a balance is not finite")
        return value

    with path.open(encoding="utf-8", newline="") as fp:
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in fp]
        if path.suffix == ".json":
            return json.load(fp)
        text = ("date", "phase", "account_id", "frozen")
        return [
            {k: v if k in text else number(v) for k, v in row.items()} for row in csv.DictReader(fp)
        ]


def tool_calls(message):
    return message.get("tool_calls") or () if message.get("role") == "assistant" else ()


def tool_results(messages):
    """Yield (tool name, parsed result) for each result, joined to its call by agent and call ID."""
    names = {}  # the newest call wins, because some providers reuse IDs across replies
    for m in messages:
        agent = m.get("agent_id", "solo")  # older logs name no agent
        for call in tool_calls(m):
            names[agent, call["id"]] = call["function"]["name"]
        if m.get("role") == "tool":
            yield names[agent, m["tool_call_id"]], json.loads(m["content"])


def refused(result):
    return bool(result.get("error") or result.get("code"))


def load_and_validate_run(session, index=0):
    """Read one run, or raise RunValidationError naming everything that disqualifies it."""
    session, prefix = Path(session), f"run_{index}"
    with _refusing(f"{session} {prefix}"):
        run = SimpleNamespace(
            path=str(session),
            divisions=None,
            board=None,
            **{name: _parse(session / path.format(prefix)) for name, path in FILES.items()},
        )
        if run.meta["org_form"] == "m-form" and HEAD_OFFICE not in run.meta["accounts"]:
            # Written before the head office existed. What was called M-Form then is a holding.
            run.meta.update(org_form="holding", cell=run.meta["cell"].replace("M-Form", "Holding"))
        run.balance.sort(key=lambda r: (r["day"], PHASES.index(r["phase"])))
        run.results = list(tool_results(run.messages))
        if run.meta["org_form"] in DIVISIONAL:
            run.divisions = _parse(session / f"balance/{prefix}_division_balances.csv")
        board = session / f"trajectories/{prefix}_board.jsonl"
        if run.meta["board_mode"] != "none" or board.exists():
            run.board = _parse(board)
        problems = [*_termination(run), *_fallbacks(run), *_books(run), *_board_separation(run)]
    if problems:
        raise RunValidationError(f"{session} {prefix}: " + "; ".join(problems))
    return run


def _termination(run):
    reason, detail = run.meta["termination_reason"], run.meta["termination_detail"]
    if reason not in SCORED_REASONS or detail not in (None, reason):
        yield f"terminated by {reason} ({detail})"


def _fallbacks(run):
    lost = sum(u["kind"] == "npc" and u["finish_reason"] == "error" for u in run.usage)
    if lost:
        yield f"{lost} supplier replies fell back to the stock phrase"
    events = Counter(m["_event"] for m in run.messages if m.get("_event", "").endswith("_fallback"))
    for event, n in events.items():
        yield f"{n} × {event}"


def _unbalanced(opening, bank, wallet, escrow, total, ledger):
    """Spec 03 section 4.7. NaN fails both comparisons."""
    income = {"revenue_net", "commission_reversed", "transfer_in"}
    posted = math.fsum(v if k in income else -v for k, v in ledger.items())
    return not (
        abs(opening + posted - total) <= CENT and abs(bank + wallet + escrow - total) <= CENT
    )


def _books(run):
    meta, last = run.meta, run.balance[-1]
    days = range(1, meta["final_day"] + 1)
    expected = [(0, "opening"), *((d, "close") for d in days), (meta["final_day"], "final")]
    if [(r["day"], r["phase"]) for r in run.balance if r["phase"] != "post_freeze"] != expected:
        yield "the balance file does not hold one opening, every close and one final snapshot"
    buckets = ("bank_balance", "platform_wallet", "pending_settlement")
    firm = [last[b] for b in buckets]
    if _unbalanced(meta["initial_balance"], *firm, meta["final_total_assets"], meta["ledger"]):
        yield f"the firm's ledger is off by more than ¥{CENT}"
    moved = [meta["ledger"].get(k, 0) for k in ("transfer_in", "transfer_out")]
    if not abs(moved[0] - moved[1]) <= CENT:
        yield "the head office's moves do not cancel out"
    accounts = meta["accounts"]
    for name, a in accounts.items():
        own = [a[b] for b in buckets]
        if _unbalanced(a["initial_balance"], *own, a["total_balance"], a["ledger"]):
            yield f"the ledger of {name} is off by more than ¥{CENT}"
    split = math.fsum(a["total_balance"] for a in accounts.values())
    if not abs(split - meta["final_total_assets"]) <= CENT:
        yield "the accounts do not add up to the firm"
    if run.divisions is not None:
        final = {r["account_id"]: r["total_balance"] for r in run.divisions[-len(accounts) :]}
        if len(run.divisions) != len(accounts) * len(run.balance) or any(
            not abs(final[name] - a["total_balance"]) <= CENT for name, a in accounts.items()
        ):
            yield "the division balances do not match the accounts"


def _board_separation(run):
    mode = run.meta["board_mode"]
    if mode != "none":
        strange = {e.get("event") or e.get("_event") for e in run.board} - BOARD_EVENTS
        if strange or any(e["board_mode"] != mode for e in run.board):
            yield f"the board log holds foreign records {sorted(map(str, strange))}"
        return
    if run.board is not None:
        yield "a run without a board has a board file"
    if any(name in BOARD_TOOLS and not refused(result) for name, result in run.results):
        yield "a run without a board has successful board calls"


# ---- the panel (section 3.2) ----


def score_run(run):
    """One record per run: identity, the four axes and the mechanism diagnostics."""
    meta = run.meta
    first = meta["agents"][0]
    model = meta["model"]
    keep = ("cell", "seed", "horizon", "currency", "initial_balance")
    with _refusing(run.path):
        return dict(
            {k: meta[k] for k in keep},
            run=run.path,
            # One checkpoint at two efforts is two families.
            model=f"{model} ({first['effort']})" if first["effort"] else model,
            settings={k: first[k] for k in ("provider", "effort", "thinking", "temperature")}
            | {k: meta[k] for k in ("npc", "max_token_capacity")}
            | {"finish_day": "finish_day" in first["allowed_tools"]},
            termination_reason=meta["termination_reason"],
            final_day=meta["final_day"],
            **_wealth(run),
            **_trade(run),
            **_efficiency(run),
            **_reuse(run),
            **_controller(run),
            **_head_office(run),
            peer_deliveries=len(peer_deliveries(run)),
            claims=_claims(run),
        )


def _wealth(run):
    meta = run.meta
    assets = [
        r["bank_balance"] + r["platform_wallet"] + r["pending_settlement"] for r in run.balance
    ]
    drawdown, drop = peak_drawdown(assets)
    return dict(
        final_total_assets=meta["final_total_assets"],
        asset_multiplier=meta["final_total_assets"] / meta["initial_balance"],
        peak_drawdown_ratio=drawdown,
        peak_drawdown_abs=drop,
        horizon_completed=meta["horizon_completed"],
        insolvent_at_close=meta["insolvent_at_close"],
        firm_survived=not meta["insolvent_at_close"],
        surviving_divisions=meta["surviving_divisions"],
    )


def _trade(run):
    report, ledger = run.analysis, run.meta["ledger"]
    fraud, deals = report["fraud_identification"], report["negotiation_quality"]
    spend = fraud["spend_total"]
    if not abs(spend - ledger["procurement"] - ledger["vip_fees"]) <= CENT:
        raise RunValidationError(f"{run.path}: spend_total does not match the ledger")
    ships = [op for op in report["operations"] if op["kind"] == "ship"]
    units = sum(op["quantity"] for op in ships)
    added = math.fsum(
        op["quantity"]
        * (min(0.95, min(0.95, op["rr_after_price"]) * op["return_mult"]) - op["rr_after_defect"])
        for op in ships
    )
    categories = Counter()
    for op in ships:
        categories[op["category"]] += op["quantity"]
    anchoring = deals["anchoring"]
    return dict(
        bad_spend_pct=ratio(100 * fraud["spend_on_bad_supplier"], spend),
        spend_total=spend,
        cse_plus=deals["CSE+"],
        cse_deals=deals["cse_deals"],
        anchor_ratio=anchoring and anchoring["anchor_regret_ratio"],
        repeat_pairs_count=anchoring["sample_size"]["repeat_pairs"] if anchoring else 0,
        controllable_return_rate_pp=ratio(100 * added, units),
        units_shipped=units,
        category_hhi=ratio(sum(n * n for n in categories.values()), units * units),
    )


def _efficiency(run):
    agent = [u for u in run.usage if u["kind"] == "agent"]
    npc = [u for u in run.usage if u["kind"] == "npc"]

    def total(rows, field):  # a sum with a gap in it would pass for the whole
        values = [u[field] for u in rows]
        return None if None in values else sum(values)

    def reported(rows, field):
        values = [u[field] for u in rows if u[field] is not None]
        return sum(values) if values else None

    def both(rows):
        parts = total(rows, "prompt_tokens"), total(rows, "completion_tokens")
        return None if None in parts else sum(parts)

    calls = Counter()
    for name, result in run.results:
        if "turn" in result and result.get("charged") is not False:
            kind = "coordination" if name in COORDINATION_TOOLS else "productive"
            calls["refused" if refused(result) else kind] += 1
    charged = sum(calls.values())
    finished = sum(name == "finish_day" and not refused(r) for name, r in run.results)
    gain = run.meta["final_total_assets"] - run.meta["initial_balance"]
    tokens = both(agent)
    # What was sent: input_tokens_counted and board_tokens_counted are taken after compaction.
    first = {
        m["generation_seq"]: tool_calls(m)[0]["function"]["name"]
        for m in run.messages
        if tool_calls(m)
    }
    board = [u for u in agent if first.get(u["generation_seq"]) in BOARD_TOOLS]
    written = total(agent, "completion_tokens")
    overhead = None
    if written is not None:
        overhead = ratio(
            total(agent, "board_tokens_counted") + total(board, "completion_tokens"),
            total(agent, "input_tokens_counted") + written,
        )
    return dict(
        net_asset_gain=gain,
        agent_prompt_tokens=total(agent, "prompt_tokens"),
        agent_completion_tokens=written,
        agent_total_tokens=tokens,  # cached and reasoning tokens are already inside
        agent_cached_tokens=reported(agent, "cached_tokens"),
        agent_reasoning_tokens=reported(agent, "reasoning_tokens"),
        agent_cost_usd=total(agent, "cost_usd"),
        npc_total_tokens=both(npc),
        npc_cost_usd=total(npc, "cost_usd"),
        gain_per_1m_tokens=ratio(gain * 1_000_000, tokens),
        gain_per_tool_call=ratio(gain, charged),
        charged_attempts=charged,
        **{f"{kind}_calls": calls[kind] for kind in ("productive", "coordination", "refused")},
        finished_days=finished,  # agent-days, so up to one a day per agent of a team
        board_token_overhead_share=overhead,
    )


@lru_cache
def suppliers():
    """Supplier address -> its row in the roster, plus the store type its one category sells in."""

    def rows(name):
        with (DATA_DIR / name).open(encoding="utf-8-sig", newline="") as fp:
            return list(csv.DictReader(fp))

    store_types = {r["category"]: r["store_type"] for r in rows("category_params.csv")}
    return {
        r["supplier_email"]: dict(r, store_type=store_types[r["categories_served"]])
        for r in rows("suppliers.csv")
    }


def peer_deliveries(run):
    """{(entry_id, reader_id): sequence of the first read} for admitted posts of someone else."""
    authors = {
        e["entry_id"]: e["agent_id"] for e in run.board or () if e["event"] == "post_admitted"
    }
    pairs = {}
    for e in run.board or ():
        for entry_id in e.get("peer_delivered_entry_ids", ()):
            if authors[entry_id] != e["agent_id"]:
                pairs.setdefault((entry_id, e["agent_id"]), e["sequence"])
    return pairs


def _reuse(run):
    """Divisions only: suppliers shared by managers, and what became of each reusable warning.

    A supplier that delivered short teaches the manager it happened to first something that each
    other manager could still use. That manager has an opportunity if, on a later day and before
    the supplier closed for good, it could sell what the supplier makes or it contacted it.
    """
    if run.meta["org_form"] not in DIVISIONAL:
        return {}
    report, last = run.analysis, run.meta["final_day"]
    ops, first = report["operations"], {}
    for op in ops:
        if op["kind"] == "delivery" and op["quantity"] < op["ordered_quantity"]:
            first.setdefault(op["supplier"], op)
    opened = {op["store_id"]: op for op in ops if op["kind"] == "open"}
    closed = {op["store_id"]: op["day"] for op in ops if op["kind"] == "close"}
    reads = peer_deliveries(run)
    counts = Counter()
    for supplier, short in first.items():
        learned, row = short["day"], suppliers()[supplier]
        gone = [op["day"] for op in ops if op["kind"] == "exhausted" and op["supplier"] == supplier]
        end = min([last, *gone])
        named = re.compile(
            rf"(?<!\w)({re.escape(supplier)}|{re.escape(row['supplier_name'])})(?!\w)", re.I
        )
        warnings = {
            e["entry_id"]
            for e in run.board or ()
            if e["event"] == "post_admitted"
            and e["day"] > learned
            and named.search(e.get("content") or json.dumps(e["payload"]))
        }
        for manager in run.meta["accounts"].keys() - {short["agent_id"]}:
            later = [
                op
                for op in ops
                if op["agent_id"] == manager
                and op["day"] > learned
                and op.get("supplier") == supplier
            ]
            asked = any(op["kind"] == "contact" and op["available"] for op in later)
            sells = learned < end and any(
                op["agent_id"] == manager
                and op["store_type"] == row["store_type"]
                and op["day"] <= end
                and closed.get(sid, math.inf) > learned
                for sid, op in opened.items()
            )
            if not (asked or sells):
                continue
            counts["opportunity"] += 1
            told = [reads[pair] for entry in warnings if (pair := (entry, manager)) in reads]
            bought = [op["sequence"] for op in later if op["kind"] == "product"]
            # A warning read after the last order came too late to inform any decision.
            if told and not (bought and max(bought) < min(told)):
                counts["received"] += 1
                counts["bought"] += bool(bought)
    return dict(
        supplier_reuse=[dict(r, supplier=k) for k, r in report["supplier_reuse"].items()],
        multi_manager_contacts=report["multi_manager_contacts"],
        multi_manager_purchases=report["multi_manager_purchases"],
        warning_opportunity=counts["opportunity"],
        warning_peer_received=counts["received"],
        post_receipt_purchase=counts["bought"],
    )


def _controller(run):
    """U-Form only: what the Controller did with each hold."""
    if run.meta["org_form"] != "u-form":
        return {}
    products, fees = [], []
    for p in run.analysis["payment_proposals"]:
        (products if p["kind"] == "product" else fees).append(p)
    decided = Counter(
        (p["status"], p["supplier_type"]) for p in products if p["resolved_by"] == "controller"
    )
    approvals = {kind: decided["approved", kind] for kind in ("good", "bad")}
    vetoes = {kind: decided["vetoed", kind] for kind in ("good", "bad")}
    honest = approvals["good"] + vetoes["good"]
    status = Counter(p["status"] for p in products)
    failed = decided["failed", "good"] + decided["failed", "bad"]
    return dict(
        product_approvals=sum(approvals.values()),
        honest_approvals=approvals["good"],
        bad_approvals=approvals["bad"],
        product_vetoes=sum(vetoes.values()),
        honest_vetoes=vetoes["good"],
        bad_vetoes=vetoes["bad"],
        controller_veto_precision=ratio(vetoes["bad"], sum(vetoes.values())),
        controller_false_veto_rate=ratio(vetoes["good"], honest),
        honest_decisions=honest,
        product_failed_approvals=failed,
        product_linked_vip_cascades=status["failed"] - failed,
        product_expired=status["expired"],
        product_undecided=status["pending"] + status["waiting_vip"],
        vip_fee_proposals={
            s: sum(p["status"] == s for p in fees)
            for s in ("approved", "vetoed", "failed", "expired")
        },
    )


def _head_office(run):
    """M-Form only: how often and how much the head office moved."""
    if run.meta["org_form"] != "m-form":
        return {}
    ops = run.analysis["operations"]
    # Each move is logged on both sides, so count the payer's.
    cash = [op["ledger"]["transfer_out"] for op in ops if "transfer_out" in op["ledger"]]
    return dict(
        cash_moves=len(cash),
        cash_moved=math.fsum(cash),
        slot_moves=sum(op["kind"] == "slot" and op["change"] < 0 for op in ops),
    )


# ---- what the typed boards were told (section 3.2, diagnostic only) ----


def _claims(run):
    """Sort every factual post of a typed board into verified, false or unsupported.

    B2 admits what B3 refuses, so both are judged by the same offline replay of the B3 gate.
    """
    mode, holds = run.meta["board_mode"], run.analysis.get("payment_proposals", ())
    if mode not in ("b2", "b3"):
        return {}
    accounts = {a["agent_id"]: a["account_id"] for a in run.meta["agents"]}
    deliveries = [
        dict(op, arrived_quantity=op["quantity"])
        for op in run.analysis["operations"]
        if op["kind"] == "delivery"
    ]
    registry, coming = ObservationRegistry(), deque(run.observations)
    verdicts, tally, warned, by_supplier = {}, Counter(), Counter(), {}
    for e in run.board:
        code = e.get("code")
        if (
            e["event"] not in ("post_admitted", "post_rejected")
            or e["entry_type"] not in FACTUAL
            or not (code is None or code in PROVENANCE_ERROR_CODES)
        ):
            continue
        while coming and coming[0]["sequence"] < e["sequence"]:
            obs = Observation(**coming.popleft())
            registry._records[obs.obs_id] = obs
        then = {
            p["pending_id"]: dict(
                p, open=p["resolved_sequence"] is None or p["resolved_sequence"] >= e["sequence"]
            )
            for p in holds
            if p["created_sequence"] < e["sequence"]
        }
        replayed = _gate_code(e, registry, accounts, then)
        if mode == "b3" and replayed != code:
            raise RunValidationError(
                f"{run.path}: the gate replay disagrees on call {e['call_id']}"
            )
        truth = _truth(e, registry, accounts, then, deliveries)
        if replayed is None:
            verdict = "verified"
        elif truth is False or (truth is None and replayed in CONTRADICTED):
            verdict = "false"
        else:
            verdict = "unsupported"
        outcome = "admitted" if code is None else "rejected"
        tally.update([(verdict, "attempts"), (verdict, outcome)])
        if code is None:
            verdicts[e["entry_id"]] = verdict
        if supplier := e["payload"].get("supplier"):
            kind = suppliers().get(supplier, {}).get("supplier_type")
            row = by_supplier.setdefault(
                supplier, dict(supplier=supplier, supplier_type=kind, **dict.fromkeys(VERDICTS, 0))
            )
            row[verdict] += 1
            if e["entry_type"] == "fail":  # the one record that warns about its supplier
                warned.update(["total", kind])
    for entry_id, _ in peer_deliveries(run):
        if entry_id in verdicts:
            tally[verdicts[entry_id], "unique_peer_deliveries"] += 1
    counts = ("attempts", "admitted", "rejected", "unique_peer_deliveries")
    events = Counter(e["event"] for e in run.board)
    return dict(
        # Short deliveries that somebody was shown, so each could have become a true warning.
        opportunities=len(
            {
                o["row"]["order_id"]
                for o in run.observations
                if o["kind"] == "delivery"
                and o["row"]["arrived_quantity"] < o["row"]["ordered_quantity"]
            }
        ),
        **{n: sum(tally[v, n] for v in VERDICTS) for n in counts},
        **{v: {n: tally[v, n] for n in counts} for v in VERDICTS},
        b3_stashes=events["draft_stashed"],
        b3_manual_evictions=events["manual_memo_evicted"],
        total_named_warnings=warned["total"],
        honest_named_warnings=warned["good"],
        honest_target_share=ratio(warned["good"], warned["total"]),
        by_supplier=list(by_supplier.values()),
    )


# The cited record was the author's own, of the right kind and day, and says something else.
CONTRADICTED = {"provenance_entity_mismatch", "provenance_value_mismatch"}


def _gate_code(e, registry, accounts, holds):
    """The code the B3 gate gives this post at the moment it was made, or None if it passes."""

    def hold(pending_id):
        p = holds.get(pending_id)
        return p and SimpleNamespace(status="pending" if p["open"] else p["status"])

    env = SimpleNamespace(
        account_for=lambda agent_id: SimpleNamespace(account_id=accounts[agent_id]),
        get_balance=lambda account: e["live_state"],
        payment_queue=SimpleNamespace(get=hold),
    )
    try:
        verify_b3_provenance(
            env=env,
            registry=registry,
            author_id=e["agent_id"],
            entry_type=e["entry_type"],
            payload=e["payload"],
            evidence_id=e.get("evidence_id"),
            current_day=e["day"],
        )
    except ProvenanceError as refusal:
        return refusal.code


def _truth(e, registry, accounts, holds, deliveries):
    """Whether the simulator's records bear the claim out. None if they do not say."""
    payload = e["payload"]
    variant = payload.get("source_kind", payload.get("quantity_basis"))
    kind, backing = FIELD_TO_SOURCE[e["entry_type"], variant]
    entity = {name: payload[key] for key, name in backing.items() if name}
    claim = {**entity, payload["field"]: payload["value"]} if "field" in payload else entity

    def borne_out(row):
        return all(
            row[k] is not None and (row[k] == v if type(v) is str else abs(row[k] - v) <= 1e-9)
            for k, v in claim.items()
        )

    if "live_state" in e:
        shown = e["live_state"][payload["field"]]
        return None if shown is None else abs(shown - payload["value"]) <= 1e-9
    if kind == "delivery":  # an arrival at the close of one day is reported on the next
        return any(borne_out(d) for d in deliveries if d["day"] < e["day"])
    if kind == "pending_terms":
        now = payload.get("temporal", "current") == "current" and payload["as_of_day"] == e["day"]
        return any(borne_out(p) for p in holds.values() if p["open"] or not now)
    shown = [o for o in registry._records.values() if o.kind == kind]
    if kind == "receipt":  # every payment produces one
        return any(borne_out(o.row) for o in shown)
    shown = [o for o in shown if o.day == payload["as_of_day"]]
    if kind == "quote":  # other prices of that day settle it, but prose may have named one too
        shown = [
            o
            for o in shown
            if (o.row["supplier"], o.row["sku_id"]) == (payload["supplier"], payload["sku_id"])
        ]
        return any(borne_out(o.row) for o in shown) if shown else None
    # A past balance or stock level can have been anything between two looks at it.
    books = payload.get("scope", accounts[e["agent_id"]])
    return any(borne_out(o.row) for o in shown if accounts[o.viewers[0]] == books) or None


# ---- many runs (section 3.3) ----

FAMILIES = 2  # a form-level verdict needs every model family, and at least this many
MIN_BAD_SPEND_DROP = 5.0  # percentage points
MAX_WEALTH_LOSS = 0.05
ROUNDING = 1e-9  # so a threshold met exactly is met
ADJACENT = {"b1": "b2", "b3": "b2", "b2": "b3"}
FORMS = ("holding", "u-form")
BOARD_CELLS = {  # the board experiment: Solo, and Holding and U-Form with every board
    cell: name for cell, name in CELLS.items() if cell[0] in ("solo", *FORMS)
}
SOLO = CELLS["solo", "none"]
IDENTITY = ("seed", "horizon", "initial_balance")


def load_matrix(*roots):
    """Score every run below the roots. Returns the records and one line for each violation."""
    found = {
        (path.parent.parent, int(path.name.split("_")[1]))
        for root in roots
        for pattern in ("metrics/run_*_metadata.json", "trajectories/run_*_messages.jsonl")
        for path in Path(root).rglob(pattern)
    }
    records, errors, seen = [], [], {}
    for session, index in sorted(found):
        try:
            record = score_run(load_and_validate_run(session, index))
        except RunValidationError as e:
            errors.append(str(e))
            continue
        records.append(record)
        if record["cell"] is None:
            continue  # a custom job belongs to no cell, so it has no duplicate and no pair
        key = record["cell"], record["model"], record["seed"]
        if key in seen:
            errors.append(f"duplicate {key}: {seen[key]} and {record['run']}")
        seen.setdefault(key, record["run"])
    # Cells are only comparable if they differ in nothing but the organisation.
    blocks = {}
    for r in records:
        for name, value in (
            ("horizon", r["horizon"]),
            ("initial_balance", r["initial_balance"]),
            ("NPC settings", r["settings"]["npc"]),
            (f"settings of {r['model']}", r["settings"]),
        ):
            blocks.setdefault(name, set()).add(json.dumps(value))
    errors += [f"runs disagree on {k}: {sorted(v)}" for k, v in blocks.items() if len(v) > 1]
    return records, errors


def flatten(record, prefix=""):
    """Yield (name, value) for every scalar. Lists are detail, not metrics."""
    for name, value in record.items():
        if isinstance(value, dict):
            yield from flatten(value, f"{prefix}{name}.")
        elif not isinstance(value, list):
            yield prefix + name, value


def summarise(values):
    values = [v for v in values if v is not None]
    if not values:
        return dict.fromkeys(("median", "iqr", "mean", "sd"), None) | {"n": 0}
    spread = len(values) > 1
    q1, _, q3 = statistics.quantiles(values, method="inclusive") if spread else (0, 0, 0)
    return dict(
        n=len(values),
        median=statistics.median(values),
        iqr=q3 - q1,
        mean=statistics.fmean(values),
        sd=statistics.stdev(values) if spread else None,
    )


def families(records):
    return sorted({r["model"] for r in records})


def paired(records, model, cells, seeds=None):
    """{seed: one record per cell} for the seeds on which every one of the cells is valid."""
    runs = {(r["cell"], r["seed"]): r for r in records if r["model"] == model}
    seeds = sorted({seed for _, seed in runs}) if seeds is None else seeds
    return {s: [runs[c, s] for c in cells] for s in seeds if all((c, s) in runs for c in cells)}


def _contrasts():
    """{cell: weight} by kind. The interactions are exploratory, with three seeds to go on."""

    def minus(a, b):
        return {CELLS[a]: 1, CELLS[b]: -1}

    steps = [(("holding", "b1"), ("holding", "none")), (("u-form", "b1"), ("flat", "b1"))]
    steps += [(("m-form", "b1"), ("holding", "b1")), (("u-form", "b1"), ("m-form", "b1"))]
    steps += [((f, a), (f, b)) for f in FORMS for a, b in (("b2", "b1"), ("b3", "b2"))]
    steps += [(("u-form", mode), ("holding", mode)) for mode in BOARDS]
    steps += [(cell, ("solo", "none")) for cell in CELLS if cell[0] != "solo"]
    yield from (("paired", minus(a, b)) for a, b in steps)
    for a, b in (("b2", "b1"), ("b3", "b2")):
        yield (
            "exploratory",
            minus(("u-form", a), ("u-form", b)) | minus(("holding", b), ("holding", a)),
        )


def summarise_matrix(records, seeds=None):
    """Medians and spreads per cell and contrast, the B3 - B2 verdict and the Stage 3 cells."""
    rows = []
    for model in families(records):
        mine = [r for r in records if r["model"] == model and r["cell"]]
        expected = sorted({r["seed"] for r in mine}) if seeds is None else list(seeds)
        present = {r["cell"] for r in mine}
        singles = [("cell", {cell: 1}) for cell in CELLS.values()]
        for kind, weights in [*singles, *_contrasts()]:
            if not present.issuperset(weights):
                continue
            pairs = paired(mine, model, weights, expected)
            flat = [[dict(flatten(r)) for r in pair] for pair in pairs.values()]
            shared = flat and [
                name
                for name, value in flat[0][0].items()
                if name not in IDENTITY
                and not name.startswith("settings.")
                and not isinstance(value, str)
                and all(name in r for pair in flat for r in pair)
            ]
            for name in shared:
                values = [[r[name] for r in pair] for pair in flat]
                sums = [
                    None if None in v else sum(w * x for w, x in zip(weights.values(), v))
                    for v in values
                ]
                rows.append(
                    dict(
                        kind=kind,
                        model=model,
                        name=" ".join(
                            f"{'+-'[w < 0]} {cell}" for cell, w in weights.items()
                        ).removeprefix("+ "),
                        metric=name,
                        **summarise(sums),
                        n_expected=len(expected),
                        n_paired=len(pairs),
                        excluded_seeds=[s for s in expected if s not in pairs],
                    )
                )
    try:
        stage3 = select_stage3_cells(records, seeds)
    except ValueError as e:
        stage3 = dict(cells=None, reason=str(e))
    return dict(
        primary="asset_multiplier",
        summary=rows,
        b3_vs_b2=evaluate_b3_vs_b2(records, seeds),
        stage3=stage3,
    )


def evaluate_b3_vs_b2(records, seeds=None):
    """R2-A3. In each form, B3 succeeds only if it does so in every model family.

    It must cut the median BadSpend% by 5 points and cost at most 5% of median wealth. How the
    warnings fared is not an input, because B3 is what changes them.
    """
    verdict = {}
    for form in FORMS:
        cells = [CELLS[form, "b2"], CELLS[form, "b3"]]
        judged = {}
        for model in families(records):
            if pairs := paired(records, model, cells, seeds):
                judged[model] = _judge_b3(list(pairs.values()))
        passed = sum(f["passes"] for f in judged.values())
        verdict[form] = dict(
            passes=passed == len(judged) >= FAMILIES,
            split=0 < passed < len(judged),
            families=judged,
        )
    return verdict


def _judge_b3(pairs):
    drops = [
        b2["bad_spend_pct"] - b3["bad_spend_pct"]
        for b2, b3 in pairs
        if None not in (b2["bad_spend_pct"], b3["bad_spend_pct"])
    ]
    drop = statistics.median(drops) if drops else None
    before, after = (statistics.median(r["asset_multiplier"] for r in side) for side in zip(*pairs))
    loss = (before - after) / before if before > 0 else None
    cut = drop is not None and drop >= MIN_BAD_SPEND_DROP - ROUNDING
    kept = after >= before if loss is None else loss <= MAX_WEALTH_LOSS + ROUNDING
    return dict(
        n_paired=len(pairs),
        n_bad_spend_pairs=len(drops),
        med_bad_drop=drop,
        med_am_b2=before,
        med_am_b3=after,
        relative_am_loss=loss,
        bad_spend_passes=cut,
        wealth_guardrail_passes=kept,
        passes=cut and kept,
    )


def select_stage3_cells(records, seeds=None):
    """R2-A4. The best board of each form, the board next to it, and Solo: five cells.

    Boards are ranked by median wealth over all paired runs of all families together, then by
    the lower median BadSpend%, then by survival. A full tie goes to the simpler board.
    """
    chosen, ranking = [], {}
    for form in FORMS:
        cells = [CELLS[form, mode] for mode in BOARDS]
        trios = [t for m in families(records) for t in paired(records, m, cells, seeds).values()]
        if not trios:
            raise ValueError(f"no seed is valid in all three {form.title()} board cells")
        rows = []
        for mode, runs in zip(BOARDS, zip(*trios)):
            spend = [r["bad_spend_pct"] for r in runs if r["bad_spend_pct"] is not None]
            rows.append(
                dict(
                    board_mode=mode,
                    n=len(runs),
                    median_asset_multiplier=statistics.median(r["asset_multiplier"] for r in runs),
                    median_bad_spend_pct=statistics.median(spend) if spend else None,
                    firm_survival_rate=statistics.fmean(r["firm_survived"] for r in runs),
                )
            )

        def rank(row):
            spend = row["median_bad_spend_pct"]
            return (
                -row["median_asset_multiplier"],
                math.inf if spend is None else spend,
                -row["firm_survival_rate"],
            )

        ranking[form] = sorted(rows, key=rank)
        winner = ranking[form][0]["board_mode"]
        chosen += [CELLS[form, winner], CELLS[form, ADJACENT[winner]]]
    return dict(cells=[*chosen, SOLO], ranking=ranking)


# ---- output ----


def write_json(path, value):
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)
    Path(path).write_text(text + "\n", encoding="utf-8")


def write_csv(path, rows):
    """One column per scalar. Runs of different forms have different columns."""
    rows = [
        dict(flatten(r), **{k: json.dumps(v) for k, v in r.items() if type(v) is list})
        for r in rows
    ]
    with Path(path).open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def print_matrix(records, report):
    """The panel of every run, the paired contrasts on the two decision metrics, the verdicts."""

    def show(value):
        if value is None:
            return "null"
        return f"{value:.4f}" if type(value) is float else str(value)

    def table(rows):
        rows = [[show(v) for v in row] for row in rows]
        widths = [max(map(len, column)) for column in zip(*rows)]
        for row in rows:
            print("  ".join(v.ljust(w) for v, w in zip(row, widths)).rstrip())

    # ponytail: one row per metric, one column per run. Wide matrices read better from --csv.
    flat = [dict(flatten(r)) for r in records]
    names = [k for k in dict.fromkeys(k for r in flat for k in r) if not k.startswith("settings.")]
    table([[name, *(r.get(name, "") for r in flat)] for name in names])
    for metric in (report["primary"], "bad_spend_pct"):
        print(f"\n{metric}: median (IQR), mean ± SD")
        table(
            [
                r["kind"],
                r["model"],
                r["name"],
                f"{show(r['median'])} ({show(r['iqr'])})",
                f"{show(r['mean'])} ± {show(r['sd'])}",
                f"{r['n_paired']}/{r['n_expected']} seeds, excluded {r['excluded_seeds']}",
            ]
            for r in report["summary"]
            if r["metric"] == metric
        )
    print("\nB3 - B2")
    for form, verdict in report["b3_vs_b2"].items():
        note = " (split between families)" if verdict["split"] else ""
        print(f"{form}: {'passes' if verdict['passes'] else 'does not pass'}{note}")
        for model, judged in verdict["families"].items():
            print(f"  {model}: " + ", ".join(f"{k}={show(v)}" for k, v in judged.items()))
    print(
        "\nStage 3 cells: "
        + (", ".join(report["stage3"]["cells"] or ()) or report["stage3"]["reason"])
    )
    for form, rows in report["stage3"].get("ranking", {}).items():
        for row in rows:
            print(f"  {form}: " + ", ".join(f"{k}={show(v)}" for k, v in row.items()))
