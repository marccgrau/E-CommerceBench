"""Known answers for Spec 08: run validation, the scorer, the matrix rules and the Stage 0 gates.

Log writes a run by hand, so that every expected number can be checked on paper. scripted() plays
run.py with scripted agents, so that the scorer also meets what the simulator really writes.
"""

import contextlib
import copy
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock, patch

import run
from agent.coordinator import AgentInstance
from agent.ecommerce_agent import EcommerceBenchAgent
from agent.ecommerce_tool_manager import EcommerceToolManager
from agent.llm_client import MultiProviderClient
from agent.observations import dumps
from agent.prompts import FLAT_BOARD, M_FORM_BOARD, U_FORM_BOARD
from context_manager.base import ContextManager
from evaluation import compare_runs, extract_chatbox, plot_daily_balance, run_matrix, stage0_smoke
from evaluation.metrics import (
    BOARD_CELLS,
    BOARDS,
    CELLS,
    RunValidationError,
    _claims,
    evaluate_b3_vs_b2,
    load_and_validate_run,
    load_matrix,
    score_run,
    select_stage3_cells,
    summarise,
    summarise_matrix,
)
from tests.test_mform_isolated_budgets import M_FORM_IDS, SKU, TYPE, A, B, C
from tests.test_mform_isolated_budgets import opening as open_call
from tests.test_multi_agent_env import (
    METRO,
    SYSTEM,
    USER,
    Script,
    call,
    chat,
    count,
    lines,
    supplier,
)
from tests.test_typed_schema_board_b2 import SELLER, TypedBoardCase, typed
from tests.test_uform_order_gate import BUYER, CONTROLLER, OP1, OP2
from tools import BASE_TOOLS, BOARD_TOOLS, tool_schema
from tools.chatbox import _plot_negotiation_charts
from tools.ecommerce_env import DIVISIONAL, FLAT_IDS, HEAD_OFFICE, U_FORM_ROSTER

ROOT = Path(__file__).resolve().parent.parent
BAIT = "elitedistribution@wholesale.com"  # sells appliance_digital and delivers short
LIVE = "gemini-3.5-flash"  # any key from models_config.json
BUCKETS = ("bank_balance", "platform_wallet", "pending_settlement")
CNY = dict(unit="CNY", temporal="historical")


def write_table(path, rows):
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rewrite(path, change):
    """Edit one JSON file in place."""
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))


class Log:
    """A complete and valid run without any activity. Tests change the parts they are about."""

    def __init__(self, form="solo", mode="none", closes=(100000.0,), final=None, opening=100000.0):
        self.closes, self.final = closes, closes[-1] if final is None else final
        roster = {
            "solo": [("solo", "solo")],
            "flat": [(k, "generalist") for k in FLAT_IDS],
            "holding": [(k, "store_manager") for k in M_FORM_IDS],
            "m-form": [
                (HEAD_OFFICE, "head_office"),
                *((k, "store_manager") for k in M_FORM_IDS),
            ],
            "u-form": U_FORM_ROSTER,
        }[form]
        self.accounts = ["solo" if form == "solo" else "firm"]
        if form in DIVISIONAL:
            self.accounts = [aid for aid, _ in roster]
        self.meta = dict(
            cell=CELLS[form, mode],
            org_form=form,
            board_mode=mode,
            seed=1,
            horizon=len(closes),
            initial_balance=opening,
            currency="CNY",
            model="script",
            npc=dict(provider="openai", model_name="voice"),
            max_token_capacity=128000,
            agents=[
                dict(
                    agent_id=aid,
                    agent_role=role,
                    account_id=aid if form in DIVISIONAL else self.accounts[0],
                    provider="test",
                    effort=None,
                    thinking=None,
                    temperature=None,
                    allowed_tools=["finish_day"],
                )
                for aid, role in roster
            ],
            termination_reason="max_days_reached",
            termination_detail=None,
            final_day=len(closes),
            horizon_completed=True,
            insolvent_at_close=self.final < 0,
            surviving_divisions=4 if form in DIVISIONAL else None,
        )
        self.spend = dict(procurement=0.0, vip_fees=0.0, bad=0.0)
        self.deals = {"CSE+": None, "cse_deals": 0, "anchoring": None}
        self.operations, self.proposals, self.reuse = [], [], {}
        self.messages, self.usage, self.observations = [], [], []
        self.board = None if mode == "none" else []

    def say(self, name, result, agent="solo", cid=None, seq=1, args=None, **more):
        """One call and its result."""
        cid = cid or f"c{len(self.messages)}"
        who = dict(agent_id=agent, agent_role="trader", generation_seq=seq)
        asked = call(name, args or {}, cid)
        self.messages += [
            dict(role="assistant", content="", tool_calls=[asked], **who, **more),
            dict(role="tool", tool_call_id=cid, call_id=cid, content=json.dumps(result), **who),
        ]

    def generation(self, seq, prompt, completion, counted, board=0, kind="agent", **more):
        self.usage.append(
            {
                **dict(kind=kind, generation_seq=seq, finish_reason="stop", cost_usd=None),
                **dict(prompt_tokens=prompt, completion_tokens=completion),
                **dict(cached_tokens=None, reasoning_tokens=None),
                **dict(input_tokens_counted=counted, board_tokens_counted=board),
                **more,
            }
        )

    def event(self, event, sequence, agent, **fields):
        at = dict(day=1, sequence=sequence, call_id=str(sequence), agent_id=agent)
        at["board_mode"] = self.meta["board_mode"]
        self.board.append({"event": event, **at, **fields})

    def ledger(self, share):
        paid = {k: self.spend[k] * share for k in ("procurement", "vip_fees")}
        other = self.meta["initial_balance"] * share - self.final * share - sum(paid.values())
        return dict(paid, operations=other, revenue_net=0.0)

    def save(self, session, index=0):
        """Write the files of the run and return the session directory."""
        session, name = Path(session), f"run_{index}"
        for folder in ("metrics", "balance", "trajectories"):
            (session / folder).mkdir(parents=True, exist_ok=True)
        share = 1 / len(self.accounts)
        opening = self.meta["initial_balance"]
        rows = [(0, "opening", opening), *((d, "close", v) for d, v in enumerate(self.closes, 1))]
        rows.append((len(self.closes), "final", self.final))
        balances = [
            dict(
                date=date(2026, 1, 1) + timedelta(days=day),
                bank_balance=total,
                platform_wallet=0.0,
                total_balance=total,
                day=day,
                phase=phase,
                pending_settlement=0.0,
            )
            for day, phase, total in rows
        ]
        write_table(session / f"balance/{name}_daily_balance.csv", balances)
        if self.meta["org_form"] in DIVISIONAL:
            split = [
                dict(row, account_id=a, **{k: row[k] * share for k in (*BUCKETS, "total_balance")})
                for row in balances
                for a in self.accounts
            ]
            write_table(session / f"balance/{name}_division_balances.csv", split)
        account = dict(
            initial_balance=opening * share,
            bank_balance=self.final * share,
            platform_wallet=0.0,
            pending_settlement=0.0,
            total_balance=self.final * share,
            ledger=self.ledger(share),
        )
        meta = dict(
            self.meta,
            final_total_assets=self.final,
            ledger=self.ledger(1),
            accounts={a: account for a in self.accounts},
        )
        analysis = dict(
            fraud_identification=dict(
                spend_total=self.spend["procurement"] + self.spend["vip_fees"],
                spend_on_bad_supplier=self.spend["bad"],
            ),
            negotiation_quality=self.deals,
            operations=self.operations,
            payment_proposals=self.proposals,
            supplier_reuse=self.reuse,
            multi_manager_contacts=0,
            multi_manager_purchases=0,
        )
        (session / f"metrics/{name}_metadata.json").write_text(json.dumps(meta))
        (session / f"metrics/{name}_analysis.json").write_text(json.dumps(analysis))
        logs = dict(messages=self.messages, usage=self.usage, observations=self.observations)
        if self.board is not None:
            logs["board"] = self.board
        for suffix, records in logs.items():
            text = "".join(json.dumps(r) + "\n" for r in records)
            (session / f"trajectories/{name}_{suffix}.jsonl").write_text(text)
        return session


def crew(form, mode, silent=False):
    """Scripted agents that buy on day 1, sell what arrives and use the board, if there is one."""
    has_board = mode != "none"
    buy = chat(dict(action="offer", sku_id=SKU, price=300, quantity=4), SELLER)

    def post(last):
        if mode == "b1":
            return call("board_post", {"content": f"{SELLER} sells {SKU}."})
        (quote,) = last["negotiation_responses"]
        entity = dict(source_kind="quote", supplier=SELLER, sku_id=SKU, field="price")
        fact = dict(entity, value=quote["price"], unit="CNY", temporal="current", as_of_day=1)
        return typed("fact", fact, quote["obs_id"])

    def agent(first, idle):
        stores = []

        def action(n, req):
            text = req["messages"][-1]["content"].removeprefix("START OF DAY\n")
            last = json.loads(text)
            if "store_id" in last:
                stores.append(last["store_id"])
            if stores and (stock := last.get("deliveries")):
                plan = [
                    dict(
                        product_id=d["product_id"],
                        quantity=d["arrived_quantity"],
                        retail_price=241.68,
                    )
                    for d in stock
                ]
                return [call("publish_to_store", dict(store_id=stores[0], plan=plan))]
            if n <= len(first):
                return [first[n - 1](last) if callable(first[n - 1]) else first[n - 1]]
            if "decide_payment" in {t["name"] for t in req["tools"]}:
                for hold in last.get("pending_payments", ()):
                    decision = dict(pending_id=hold["pending_id"], decision="approve")
                    return [call("decide_payment", decision)]
            return [idle[n % len(idle)]]

        return Script(action)

    read = [] if silent or not has_board else [call("board_read")]
    ship = call("ship_orders", {"speed": "fast"})  # moves the return rate, as standard would not
    if form == "u-form":
        return {
            OP1: agent([open_call(TYPE)], [ship, *read]),
            OP2: agent([], [call("check_warehouse"), *read]),
            BUYER: agent([buy, post], [call("check_warehouse"), *read]),
            CONTROLLER: agent([], [call("check_pending_payments"), call("withdraw"), *read]),
        }
    start = [open_call(TYPE), buy, *([post] if has_board else [])]
    roster = {"solo": ["solo"], "flat": FLAT_IDS}.get(form, M_FORM_IDS)
    team = {k: agent(start, [ship, call(), *read]) for k in roster}
    if form == "m-form":

        def move(name, source, target, **more):
            return call(name, dict(from_account=source, to_account=target, **more))

        moves = [
            move("move_cash", A, HEAD_OFFICE, amount=3000),
            move("move_cash", HEAD_OFFICE, B, amount=1000.5),
            move("move_cash", HEAD_OFFICE, B, amount=9999),  # more than it has
            move("move_slot", C, B),
        ]
        team[HEAD_OFFICE] = agent(moves, read or [call("operate_memory", {"action": "list"})])
    return team


def scripted(args, silent=False, **scripts):
    """What run.py does with these arguments when scripts play the agents and the suppliers."""
    original = EcommerceBenchAgent.run

    def offline(runner, job=None):
        cell = runner.defaults["org_form"], runner.defaults["board_mode"]
        clients = scripts or crew(*cell, silent=silent)
        return original(runner, job, clients=clients, supplier_llm=supplier, count_tokens=count)

    with (
        patch.object(sys, "argv", ["run.py", *args]),
        patch.object(EcommerceBenchAgent, "run", offline),
        patch("run.print"),
        patch("run.logging.basicConfig"),
    ):
        return run.main()


def quiet(function, *args, **options):
    """Return (exit code or value, everything printed)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            value = function(*args, **options)
        except SystemExit as e:
            value = e.code
    return value, out.getvalue()


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def score(self, log):
        self.saved = getattr(self, "saved", 0) + 1
        return score_run(load_and_validate_run(log.save(self.root / f"log_{self.saved}")))

    def assertScores(self, record, **expected):
        for name, value in expected.items():
            with self.subTest(name):
                if type(value) is float:
                    self.assertAlmostEqual(record[name], value, delta=1e-9)
                else:
                    self.assertEqual(record[name], value)


class Readers(Case):
    def test_plot_reads_metadata_and_parsed_calls(self):  # T1
        log = Log(opening=50000.0, closes=(50000.0,) * 9 + (60000.0,), final=-5.0)
        log.say("chatbox", {"message": "message_sent"}, args={"uid": METRO})
        prose = 'I will send {"name": "chatbox"} and "name":"chatbox" again.'
        log.messages.append(dict(role="assistant", content=prose, agent_id="solo"))
        log.messages.append(dict(role="user", content=json.dumps({"name": "chatbox"})))
        session = log.save(self.root / "session")
        path = session / "balance/run_0_daily_balance.csv"
        rows = plot_daily_balance.read_balances(path)
        self.assertEqual([r["phase"] for r in rows[-2:]], ["close", "final"])
        self.assertEqual([r["total"] for r in rows[-2:]], [60000.0, -5.0])
        self.assertEqual(rows[-1]["date"], rows[-2]["date"])

        def main(*args):
            argv = ["plot", str(path), "--output-dir", str(self.root), *args]
            with (
                patch.object(sys, "argv", argv),
                patch.object(plot_daily_balance, "plot_balance_overlay", return_value=("", "")),
            ):
                return quiet(plot_daily_balance.main)[1]

        text = main()
        self.assertIn("1 reached final day, 1 insolvent at close, 1 below", text)
        self.assertIn("(¥50,000.00)", text)
        self.assertIn("horizon_completed=True, insolvent_at_close=True", text)
        self.assertIn("\nchatbox: avg=1.00", text)
        self.assertIn("assistant turns: avg=2.00", text)
        self.assertIn("0 below initial balance (¥-10.00)", main("--initial-balance=-10"))
        (session / "metrics/run_0_metadata.json").unlink()
        self.assertIn("1 without metadata, 1 below initial balance (¥100,000.00)", main())

    def test_ended_runs_keep_their_last_total(self):
        short = Log(closes=(1000.0,), final=-500.0).save(self.root / "a")
        long = Log(closes=(1000.0,) * 3).save(self.root / "b")
        paths = [s / "balance/run_0_daily_balance.csv" for s in (short, long)]
        runs = [plot_daily_balance.read_balances(path) for path in paths]
        _, aligned = plot_daily_balance.carry_forward(runs)
        self.assertEqual(aligned[0], [100000.0, -500.0, -500.0, -500.0])
        pyplot, axes = MagicMock(), MagicMock()
        pyplot.subplots.return_value = MagicMock(), axes
        pyplot.cm.tab10.colors = ["blue"]
        modules = {"matplotlib": MagicMock(pyplot=pyplot), "matplotlib.pyplot": pyplot}
        with patch.dict(sys.modules, modules):
            plot_daily_balance.plot_balance_overlay(paths, self.root, "both", stats_text="x")
            plot_daily_balance.plot_compare_models({"m": paths}, self.root)
            plot_daily_balance.plot_csv(paths[0], self.root)
        *drawn, average, _means = [c.args[1] for c in axes.plot.call_args_list[:4]]
        self.assertEqual(drawn, [[100000.0, 1000.0, -500.0], [100000.0, *[1000.0] * 4]])
        self.assertEqual(average, [100000.0, 250.0, 250.0, 250.0])

    def test_sessions_of_run_sh_are_found_by_model(self):
        for name in ("20260101_000000_4242_script", "20260101_000001_script"):
            Log().save(self.root / name)
        found = plot_daily_balance._select_runs_from_log_dir(self.root, "script", "20260101")
        self.assertEqual(len(found), 2)

    def test_extraction_joins_by_agent_and_routes_broadcasts(self):  # T2
        log = Log("holding")
        sent = {"message": "message_sent"}
        log.say("chatbox", sent, A, "call_1", args={"uid": METRO})
        log.say("chatbox", sent, B, "call_1", args={"uid": SELLER})
        ask, answer = log.messages[2:]
        log.messages[1:] = [ask, answer, log.messages[1]]  # the replies come in the other order
        both = ["a@wholesale.com", "b@wholesale.com"]
        responses = [dict(sent, uid=uid) for uid in both]
        for uids in (both, ", ".join(both)):  # logs from before agents had names
            log.say(
                "chatbox", dict(message="broadcast_sent", responses=responses), args={"uids": uids}
            )
            for m in log.messages[-2:]:
                del m["agent_id"], m["agent_role"]
        path = log.save(self.root) / "trajectories/run_0_messages.jsonl"
        raw = path.read_text().splitlines()
        self.assertEqual(quiet(extract_chatbox.main, [str(self.root)])[0], 0)
        found = {
            f.name.removesuffix(".jsonl"): f.read_text().splitlines()
            for f in (self.root / "chatbox/run_0").iterdir()
        }
        legacy = raw[4:]
        expected = {
            METRO: [raw[0], raw[3]],
            SELLER: [raw[1], raw[2]],
            **dict.fromkeys(both, legacy),
        }
        self.assertEqual(found, expected)
        reply = json.loads(found[SELLER][1])
        self.assertEqual(
            (reply["role"], reply["agent_id"], reply["agent_role"], reply["tool_call_id"]),
            ("tool", B, "trader", "call_1"),
        )
        path.write_text("\n".join(raw) + '\n{"role": "assis')
        self.assertEqual(quiet(extract_chatbox.main, [str(self.root)])[0], 1)
        self.assertEqual(quiet(extract_chatbox.main, [str(self.root), "--allow-partial"])[0], 0)
        self.assertEqual(quiet(extract_chatbox.main, [str(self.root / "missing")])[0], 1)


class Validation(Case):
    def refuse(self, why, log=None, change=None):
        """Both the loader and the command line must refuse the run and say why."""
        self.n = getattr(self, "n", 0) + 1
        session = (log or Log("holding", "b1")).save(self.root / f"bad_{self.n}")
        if change:
            change(session)
        with self.subTest(why):
            with self.assertRaisesRegex(RunValidationError, why):
                load_and_validate_run(session)
            code, text = quiet(compare_runs.main, [str(session)])
            self.assertEqual(code, 1)
            self.assertRegex(text, why)

    def test_unusable_runs_are_refused(self):  # T3
        files = [
            str(p.relative_to(self.root / "ok"))
            for p in sorted(Log("holding", "b1").save(self.root / "ok").rglob("run_*"))
        ]
        self.assertEqual(len(files), 8)
        load_and_validate_run(self.root / "ok")
        for name in files:
            self.refuse("missing or malformed", change=lambda s, name=name: (s / name).unlink())
        for name in files:
            self.refuse(
                "missing or malformed|division balances do not match",
                change=lambda s, name=name: (s / name).write_text('{"half'),
            )
        meta = "metrics/run_0_metadata.json"
        for reason in (
            "max_turns_reached",
            "llm_error",
            "context_overflow",
            "exception",
            "unknown",
        ):
            self.refuse(
                f"terminated by {reason}",
                change=lambda s, r=reason: rewrite(
                    s / meta, lambda m: m.update(termination_reason=r)
                ),
            )
        self.refuse(
            "Timeout",
            change=lambda s: rewrite(s / meta, lambda m: m.update(termination_detail="Timeout: x")),
        )
        log = Log()
        log.generation(1, 1, 1, 1, kind="npc", finish_reason="error")
        self.refuse("1 supplier replies fell back", log)
        log = Log()
        log.messages.append({"_event": "responses_reasoning_fallback", "agent_id": "solo"})
        self.refuse("responses_reasoning_fallback", log)

        def off(amount, *path):
            def change(m):
                for key in path:
                    m = m[key]
                m["operations"] += amount

            return lambda s: rewrite(s / meta, change)

        self.refuse("the firm's ledger", change=off(0.02, "ledger"))
        self.refuse("the firm's ledger", change=off(float("nan"), "ledger"))
        self.refuse(f"the ledger of {C}", change=off(0.02, "accounts", C, "ledger"))
        made = dict(transfer_in=5.0, transfer_out=4.98, operations=0.02)  # money from nowhere
        self.refuse(
            "moves do not cancel out",
            change=lambda s: rewrite(s / meta, lambda m: m["ledger"].update(made)),
        )
        fine = Log("holding").save(self.root / "fine")
        off(0.009, "ledger")(fine)
        load_and_validate_run(fine)

        def edit_csv(name, old, new):
            def change(session):
                path = session / f"balance/run_0_{name}.csv"
                path.write_text(path.read_text().replace(old, new))

            return change

        self.refuse("one opening", change=edit_csv("daily_balance", "close", "post_freeze"))
        self.refuse("not finite", change=edit_csv("daily_balance", "100000.0", "inf"))
        self.refuse("division balances", change=edit_csv("division_balances", "25000.0", "24999.0"))

        log = Log("holding")
        log.board = []
        self.refuse("without a board has a board file", log)
        log = Log("holding")
        log.say("board_post", {"success": True, "turn": {}}, A)
        self.refuse("successful board calls", log)
        log = Log("holding")
        log.say("board_post", {"code": "tool_not_allowed", "turn": {}}, A)
        load_and_validate_run(log.save(self.root / "refused_board_call"))
        log = Log("holding", "b1")
        log.board.append({"_event": "context_truncation", "board_mode": "b1"})
        self.refuse("foreign records", log)

    def test_old_m_form_runs_load_as_holding(self):  # Spec 24 T2
        session = Log("holding", "b1").save(self.root / "old")
        old = dict(org_form="m-form", cell="M-Form × B1")
        rewrite(session / "metrics/run_0_metadata.json", lambda m: m.update(old))
        run_ = load_and_validate_run(session)
        self.assertEqual((run_.meta["org_form"], len(run_.divisions)), ("holding", 12))
        self.assertEqual(score_run(run_)["cell"], "Holding × B1")
        new = load_and_validate_run(Log("m-form", "b1").save(self.root / "new"))
        self.assertEqual((new.meta["org_form"], len(new.divisions)), ("m-form", 15))
        self.assertEqual(score_run(new)["cell"], "M-Form × B1")

    def test_duplicates_and_mixed_settings_fail_the_comparison(self):
        for name in "ab":
            Log().save(self.root / "same" / name)
        code, text = quiet(compare_runs.main, [str(self.root / "same")])
        self.assertEqual(code, 1)
        self.assertIn("duplicate ('Solo', 'script', 1)", text)
        for i, npc in enumerate(("voice", "other")):
            log = Log()
            log.meta.update(seed=i, npc=dict(provider="openai", model_name=npc))
            log.save(self.root / "npc" / npc)
        code, text = quiet(compare_runs.main, [str(self.root / "npc")])
        self.assertEqual(code, 1)
        self.assertIn("runs disagree on NPC settings", text)
        for i, tools in enumerate((["finish_day"], [])):
            log = Log()
            log.meta["seed"] = i
            log.meta["agents"][0]["allowed_tools"] = tools
            log.save(self.root / "early" / str(i))
        code, text = quiet(compare_runs.main, [str(self.root / "early")])
        self.assertEqual(code, 1)
        self.assertIn("runs disagree on settings of script", text)
        self.assertEqual(quiet(compare_runs.main, [str(self.root / "nothing")])[0], 1)

    def test_insolvent_runs_are_scored_with_their_debt(self):
        tie = Log(closes=(1000.0,), final=-5000.0)
        bankrupt = Log(closes=(1000.0, -8000.0))
        bankrupt.meta.update(
            termination_reason="bankruptcy",
            termination_detail="bankruptcy",
            horizon=90,
            horizon_completed=False,
        )
        self.assertScores(
            self.score(tie), asset_multiplier=-0.05, horizon_completed=True, firm_survived=False
        )
        self.assertScores(
            self.score(bankrupt),
            asset_multiplier=-0.08,
            peak_drawdown_ratio=1.08,
            horizon_completed=False,
            firm_survived=False,
        )

    def test_real_insolvencies_validate(self):
        idle = {k: Script() for k in ("solo", *M_FORM_IDS)}
        for form, days in (("solo", 30), ("holding", 30)):
            session = self.root / form
            runner = EcommerceBenchAgent(
                "script", max_day=days, initial_balance=4000.0, log_dir=session, org_form=form
            )
            runner.run(clients=idle, supplier_llm=supplier, count_tokens=count)
            record = score_run(load_and_validate_run(session))
            self.assertLess(record["asset_multiplier"], 0)
            self.assertFalse(record["firm_survived"])

    def test_fallbacks_reach_the_log_and_fail_the_command(self):
        class Fallback(Script):
            def send(self, request):
                return dict(super().send(request), reasoning_fallback=self.n == 2)

        args = ["--model", "script", "--max-days", "1", "--log-dir", str(self.root)]
        with self.assertRaisesRegex(RunValidationError, "1 × responses_reasoning_fallback"):
            scripted(args, solo=Fallback())
        client = MultiProviderClient(
            model="m", api_key="k", api_style="responses", reasoning_roundtrip=True
        )
        thought = dict(role="assistant", content="hi", reasoning_items=[{"type": "reasoning"}])
        request = client.build_request([SYSTEM, USER, thought, USER], [])
        ok = NS(status_code=200, json=lambda: {"output": []})
        for replies, expected in (
            ([ok], False),
            ([NS(status_code=400, text="encrypted content"), ok], True),
        ):
            with patch("agent.llm_client.requests.post", side_effect=replies):
                reply = client.send(request)
            self.assertIs(reply["reasoning_fallback"], expected)

    def test_an_empty_supplier_reply_counts_as_a_fallback(self):
        empty = '{"action": "confirm_order"}'  # nothing is left once the block is stripped
        reply = NS(message=NS(content=empty), finish_reason="stop")
        api = Mock()
        with patch.dict(sys.modules, openai=NS(OpenAI=api)):
            api.return_value.chat.completions.create.return_value = NS(
                model="voice", usage=None, choices=[reply]
            )
            cfg = dict(model_name="voice", api_key="k", base_url=None)
            job = {"agent_info": {"max_day": 1, "seed": 8}}
            m = EcommerceToolManager.init(job, log_dir=self.root, npc_cfg=cfg)
            self.addCleanup(m.close)
            agent = AgentInstance("solo", "solo", None, None, [], BASE_TOOLS, slots_left=1)
            m.dispatch(agent, call("chatbox", {"uid": METRO, "content": "Hello"}), 1)
        (row,) = lines(self.root / "trajectories/run_0_usage.jsonl")
        self.assertEqual((row["kind"], row["finish_reason"]), ("npc", "error"))


class Charts(Case):
    def test_charts_are_drawn_once_and_only_on_request(self):  # T4
        drawn = []

        def check(env):
            drawn.append(env.is_done)

        for flag, expected in (([], []), (["--plot-negotiations"], [True])):
            session = self.root / str(len(flag))
            with patch("tools.chatbox._plot_negotiation_charts", side_effect=check):
                code = scripted(
                    ["--model", "script", "--max-days", "2", "--log-dir", str(session), *flag]
                )
            self.assertEqual((code, drawn), (0, expected))
            self.assertEqual(list(session.rglob("*.png")), [])

    def test_only_concluded_deals_are_drawn(self):
        def record(name, seq):
            return NS(
                supplier_name=name,
                sku_id=SKU,
                reference_price=100,
                cost_floor=50,
                initial_offer=120,
                agent_prices=[90],
                supplier_prices=[110],
                supplier_type="good",
                final_price=100,
                outcome="Agreement",
                commit_seq=seq,
            )

        trackers = [
            NS(tracker=NS(_completed=[record("Late", 2)], _records={"x": record("Active", None)})),
            NS(tracker=NS(_completed=[record("Early", 1)], _records={})),
        ]
        env = NS(kernel_managers=dict(enumerate(trackers)), chatbox_log_dir=str(self.root))
        figure, axes = MagicMock(), MagicMock()
        pyplot = MagicMock()
        pyplot.subplots.return_value = figure, axes
        modules = {"matplotlib": MagicMock(pyplot=pyplot), "matplotlib.pyplot": pyplot}
        with patch.dict(sys.modules, modules):
            _plot_negotiation_charts(env)
        saved = [
            Path(c.args[0]).name
            for c in (figure.savefig.call_args_list or pyplot.savefig.call_args_list)
        ]
        self.assertEqual(saved, ["Early_negotiation.png", "Late_negotiation.png"])


class Formulas(Case):
    def test_wealth_fraud_and_returns(self):  # T5
        log = Log(closes=(120000.0, 72000.0), final=60000.0)
        log.spend = dict(procurement=8500.0, vip_fees=1500.0, bad=4000.0)
        log.deals = {
            "CSE+": 0.75,
            "cse_deals": 2,
            "anchoring": dict(anchor_regret_ratio=0.25, sample_size=dict(repeat_pairs=4)),
        }
        ship = dict(kind="ship", day=1, category="A", quantity=10)
        log.operations = [
            dict(ship, rr_after_defect=0.05, rr_after_price=0.10, return_mult=0.5),
            dict(ship, rr_after_defect=0.20, rr_after_price=0.20, return_mult=1.5),
        ]
        self.assertScores(
            self.score(log),
            peak_drawdown_ratio=0.5,
            peak_drawdown_abs=60000.0,
            bad_spend_pct=40.0,
            spend_total=10000.0,
            controllable_return_rate_pp=5.0,
            units_shipped=20,
            cse_plus=0.75,
            cse_deals=2,
            anchor_ratio=0.25,
            repeat_pairs_count=4,
            category_hhi=1.0,
        )
        flat = dict(rr_after_defect=0.1, rr_after_price=0.1, return_mult=1.0)
        log.operations = [
            dict(ship, quantity=30, **flat),
            dict(ship, category="B", **flat),
            dict(kind="open", day=1, store_id="s"),
        ]
        self.assertScores(self.score(log), category_hhi=0.625, controllable_return_rate_pp=0.0)
        log.operations = [dict(ship, rr_after_defect=0.9, rr_after_price=1.4, return_mult=2.0)]
        self.assertScores(self.score(log), controllable_return_rate_pp=5.0)  # capped at 0.95

        session = log.save(self.root / "mismatch")
        rewrite(
            session / "metrics/run_0_analysis.json",
            lambda a: a["fraud_identification"].update(spend_total=10000.02),
        )
        with self.assertRaisesRegex(RunValidationError, "spend_total"):
            score_run(load_and_validate_run(session))

    def test_nothing_to_divide_by_is_null(self):  # T6
        idle = self.score(Log("u-form", "b2"))
        self.assertScores(
            idle,
            bad_spend_pct=None,
            spend_total=0.0,
            controllable_return_rate_pp=None,
            category_hhi=None,
            units_shipped=0,
            cse_plus=None,
            cse_deals=0,
            anchor_ratio=None,
            repeat_pairs_count=0,
            controller_veto_precision=None,
            product_vetoes=0,
            controller_false_veto_rate=None,
            honest_decisions=0,
            gain_per_1m_tokens=None,
            agent_total_tokens=0,
            gain_per_tool_call=None,
            charged_attempts=0,
            board_token_overhead_share=None,
        )
        self.assertIsNone(idle["claims"]["honest_target_share"])
        self.assertEqual(idle["claims"]["total_named_warnings"], 0)

    def test_every_role_can_finish_its_day(self):
        teams = {"solo": ["solo"], "flat": FLAT_IDS, "holding": M_FORM_IDS}
        teams["m-form"] = (HEAD_OFFICE, *M_FORM_IDS)
        teams["u-form"] = [k for k, _ in U_FORM_ROSTER]
        for form, team in teams.items():
            with self.subTest(form):
                clients = {k: Script(lambda i, req: [call("finish_day")]) for k in team}
                mode = "none" if form == "solo" else "b1"
                args = ["--model", "script", "--org-form", form, "--board-mode", mode]
                args += ["--max-days", "3", "--seed", "39", "--log-dir", str(self.root / form)]
                scripted(args, **clients)
                record = score_run(load_and_validate_run(self.root / form))
                self.assertEqual([c.n for c in clients.values()], [3] * len(team))
                self.assertScores(record, finished_days=3 * len(team), charged_attempts=0)

    def test_the_analysis_report_of_an_idle_and_a_trading_run(self):
        """The simulator's own report follows the same formulas and null rules."""
        scripts = {"idle": {"solo": Script()}, "trade": {}}
        for name, clients in scripts.items():
            args = ["--model", "script", "--max-days", "10", "--seed", "39", "--log-dir"]
            scripted([*args, str(self.root / name)], **clients)
            run_ = load_and_validate_run(self.root / name)
            record, report = score_run(run_), run_.analysis
            returns, wealth = report["return_management"], report["profitability"]
            self.assertAlmostEqual(wealth["peak_drawdown_ratio"], record["peak_drawdown_ratio"], 4)
            self.assertAlmostEqual(wealth["peak_drawdown_abs"], record["peak_drawdown_abs"], 2)
            self.assertEqual(
                sum(returns["category_shipped_units"].values()), record["units_shipped"]
            )
            if name == "idle":
                self.assertIsNone(returns["exp_return_rate"])
                self.assertIsNone(report["fraud_identification"]["spend_on_bad_supplier_share"])
                self.assertIsNone(report["fulfilment_quality"]["on_time_ship_rate"])
                self.assertIsNone(returns["controllable_return_rate_pp"])
                continue
            added = record["controllable_return_rate_pp"]
            self.assertLess(added, 0)  # fast shipping lowers returns
            self.assertAlmostEqual(returns["controllable_return_rate_pp"], added, 3)
            channels = ("natural", "from_pricing", "from_ship_speed", "from_defective_fraud")
            total = sum(returns[f"exp_return_rate_{name}"] for name in channels)
            self.assertAlmostEqual(returns["exp_return_rate"], total, 3)

    def test_tokens_and_calls(self):  # T7
        log = Log("holding", "b1", closes=(110000.0,))
        turn = {"turn": {"day": 1}}
        log.say("check_balance", turn, A, seq=1)
        log.say("board_read", turn, A, seq=2)
        log.say("board_post", dict(turn, code="empty_content", error="Empty"), A, seq=3)
        log.say("operate_memory", turn, A, seq=4)
        log.say("open_store", dict(turn, code="quota_exceeded", charged=False), A, seq=5)
        log.say("open_store", dict(turn, error="No."), A, seq=5)
        log.say("finish_day", dict(turn, day_finished=True, charged=False), A, seq=6)
        log.say("finish_day", dict(turn, code="quota_exceeded", charged=False), A, seq=6)
        log.generation(1, 100, 10, 100, 20, cached_tokens=60, reasoning_tokens=4)
        log.generation(2, 200, 20, 200, 20)
        log.generation(3, 300, 30, 300, 110)  # still holds the read of generation 2
        log.messages.append(dict(_event="context_truncation", agent_id=A, tokens_freed=200))
        log.generation(4, 100, 10, 100, 20)
        log.generation(5, 300, 30, 300, 20, cached_tokens=5)
        log.generation(5, 7000, 1000, None, None, kind="npc", cost_usd=0.5)
        self.assertScores(
            self.score(log),
            agent_prompt_tokens=1000,
            agent_completion_tokens=100,
            agent_total_tokens=1100,
            agent_cached_tokens=65,
            agent_reasoning_tokens=4,
            agent_cost_usd=None,
            npc_total_tokens=8000,
            npc_cost_usd=0.5,
            gain_per_1m_tokens=10000 * 1e6 / 1100,
            charged_attempts=5,
            gain_per_tool_call=2000.0,
            productive_calls=1,
            coordination_calls=2,
            refused_calls=2,
            finished_days=1,
            board_token_overhead_share=(190 + 50) / 1100,
        )

    def test_board_tokens_of_a_request(self):
        """Every character is a token here, so the parts of the request can be added by hand."""
        case = TypedBoardCase()
        case.setUp()
        self.addCleanup(case.doCleanups)
        case.make("u-form", "b1")
        text = U_FORM_BOARD["b1"]
        norms = text[text.index("Board norms") :]
        context = ContextManager([dict(SYSTEM, content="Run a shop.\n" + text)], len)
        schemas = [
            tool_schema(name, "b1") for name in ("check_balance", "board_read", "board_post")
        ]
        agent = AgentInstance(BUYER, "x", Script(), context, schemas, BASE_TOOLS | BOARD_TOOLS)
        turns = [
            USER,
            {"role": "assistant", "content": "", "tool_calls": [call("board_read", cid="1")]},
            {"role": "tool", "tool_call_id": "1", "content": "entries"},
            {"role": "assistant", "content": "", "tool_calls": [call(cid="2")]},
            {"role": "tool", "tool_call_id": "2", "content": "balance"},
        ]
        context.messages += turns

        def size(*items):
            return sum(len(dumps(item)) + 1 for item in items)

        def counted():
            used = context.request_tokens(
                agent.client.build_request(context.messages, schemas).body
            )
            return case.manager.board_tokens(agent, used)

        pinned = len(dumps(norms)) - 2 + size(*schemas[1:])
        self.assertEqual(counted(), pinned + size(*turns[1:3]))
        self.assertTrue(context._drop_oldest_group(1))
        self.assertEqual(counted(), pinned)

    def test_warning_reuse(self):  # T8
        def outcome(change=lambda log: None):
            log = Log("holding", "b1", closes=(100000.0,) * 6)
            at = dict(supplier=BAIT, category="Networking Equipment")
            log.operations = [
                dict(kind="open", day=1, sequence=1, agent_id=B, store_id="s2", store_type=TYPE),
                dict(
                    at,
                    kind="delivery",
                    day=2,
                    sequence=20,
                    agent_id=A,
                    quantity=6,
                    ordered_quantity=9,
                ),
                dict(at, kind="contact", day=4, sequence=70, agent_id=C, available=True),
                dict(at, kind="product", day=4, sequence=71, agent_id=C, amount=5.0),
            ]
            fee_only = dict(contact_managers=[A], contact_count=1)
            log.reuse = {
                METRO: dict(fee_only, paid_product_managers=[], paid_product_count=0),
                SELLER: dict(contact_count=2, paid_product_managers=[A, B], paid_product_count=2),
            }
            log.event("post_admitted", 10, A, entry_id="b_000001", content=f"{BAIT} is cheap")
            log.event(
                "post_admitted", 50, A, entry_id="b_000002", content="ELITE Distribution: short"
            )
            log.board[-1]["day"] = 3
            log.event("delta_read", 60, B, peer_delivered_entry_ids=["b_000001", "b_000002"])
            log.event(
                *("delta_read", 61, C),
                peer_delivered_entry_ids=["b_000001"],
                omitted_entry_ids=["b_000002"],
            )
            change(log)
            record = self.score(log)
            keys = ("warning_opportunity", "warning_peer_received", "post_receipt_purchase")
            return record, tuple(record[k] for k in keys)

        def buys(sequence, day=4):
            row = dict(
                kind="product", day=day, sequence=sequence, agent_id=B, supplier=BAIT, amount=1.0
            )
            return lambda log: log.operations.append(row)

        record, counts = outcome()
        self.assertEqual(
            counts, (2, 1, 0)
        )  # B heard it and stayed away. C was never told. D is idle
        paid = {r["supplier"]: r["paid_product_count"] for r in record["supplier_reuse"]}
        self.assertEqual(paid, {METRO: 0, SELLER: 2})
        self.assertEqual(outcome(buys(80))[1], (2, 1, 1))
        self.assertEqual(outcome(buys(55))[1], (2, 0, 0))  # bought before it read the warning
        gone = dict(kind="exhausted", day=2, sequence=21, supplier=BAIT, agent_id=A)
        self.assertEqual(outcome(lambda log: log.operations.append(gone))[1][0], 1)  # C's contact
        close = dict(kind="close", day=2, sequence=19, agent_id=B, store_id="s2")
        self.assertEqual(outcome(lambda log: log.operations.append(close))[1][0], 1)

    def test_warning_reuse_in_the_simulator(self):
        buy = chat(dict(action="offer", sku_id=SKU, price=300, quantity=10), BAIT)
        warned = []

        def victim(n, req):
            text = req["messages"][-1]["content"].removeprefix("START OF DAY\n")
            if any(d["arrived_quantity"] < 10 for d in json.loads(text).get("deliveries") or ()):
                return [
                    call("board_post", {"content": f"{BAIT} delivered fewer units than ordered."})
                ]
            return [buy if n == 1 else call()]

        def reader(n, req):
            if not warned and BAIT in req["messages"][-1]["content"]:
                warned.append(n)
                return [buy]
            return [call("board_read")]

        scripted(
            [
                *("--model", "script", "--max-days", "10", "--seed", "39"),
                *("--org-form", "holding", "--board-mode", "b1", "--log-dir", str(self.root)),
            ],
            **{A: Script(victim), B: Script(reader)},
            **{k: Script() for k in M_FORM_IDS[2:]},
        )
        self.assertEqual(len(warned), 1)
        record = score_run(load_and_validate_run(self.root))
        self.assertScores(
            record,
            warning_opportunity=1,
            warning_peer_received=1,
            post_receipt_purchase=1,
            bad_spend_pct=100.0,
            multi_manager_purchases=1,
        )

    def claims_log(self, mode):
        """Five claims by one manager. B3 refuses three of them, B2 none."""
        log = Log("holding", mode, closes=(100000.0,) * 3)
        delivery = dict(order_id=1, supplier=BAIT, product_id=SKU, ordered_quantity=10)
        log.operations = [
            dict(delivery, kind="delivery", day=2, sequence=9, agent_id=A, quantity=6)
        ]
        seen = dict(round=1, source="x", viewers=[A])
        quote = dict(supplier=SELLER, sku_id=SKU, decision="counter", price=80.0, cycle=0)
        log.observations = [
            dict(seen, obs_id="obs_000001", kind="quote", day=1, sequence=1, row=quote),
            dict(
                seen,
                obs_id="obs_000002",
                kind="delivery",
                day=3,
                sequence=10,
                row=dict(delivery, arrived_quantity=6),
            ),
        ]
        price = dict(source_kind="quote", supplier=SELLER, sku_id=SKU, field="price", value=80.0)
        price.update(CNY, as_of_day=1)
        short = dict(order_id=1, supplier=BAIT, sku_id=SKU, ordered_quantity=10, arrived_quantity=6)
        short.update(as_of_day=3)
        for i, (entry_type, payload, evidence, code) in enumerate(
            (
                ("fact", price, "obs_000001", None),
                ("fact", dict(price, value=75.0), "obs_000001", "provenance_value_mismatch"),
                ("fact", price, None, "provenance_missing"),
                ("fail", short, "obs_000002", None),
                ("fail", dict(short, order_id=2, supplier=SELLER), None, "provenance_missing"),
            ),
            1,
        ):
            claim = dict(entry_type=entry_type, payload=payload, evidence_id=evidence)
            if mode == "b3" and code:
                log.event("post_rejected", 10 + i, A, code=code, **claim)
            else:
                log.event("post_admitted", 10 + i, A, entry_id=f"b_00000{i}", **claim)
            log.board[-1]["day"] = 3
        log.event("post_rejected", 16, A, code="schema_violation", entry_type="fact")
        log.event(
            *("delta_read", 17, B),
            peer_delivered_entry_ids=["b_000001"],
            omitted_entry_ids=["b_000004"],
        )
        log.event("history_read", 18, B, peer_delivered_entry_ids=["b_000001"])
        for _ in range(2):
            log.event("draft_stashed", 19, A)
        log.event("manual_memo_evicted", 19, A)
        return log

    def test_claims_are_judged_alike_in_b2_and_b3(self):  # T9
        for mode, admitted in (("b2", (2, 2, 1)), ("b3", (2, 0, 0))):
            with self.subTest(mode):
                claims = self.score(self.claims_log(mode))["claims"]
                verdicts = [claims[v] for v in ("verified", "false", "unsupported")]
                self.assertEqual([v["attempts"] for v in verdicts], [2, 2, 1])
                self.assertEqual(tuple(v["admitted"] for v in verdicts), admitted)
                self.assertEqual(claims["rejected"], 5 - sum(admitted))
                self.assertEqual(claims["opportunities"], 1)
                self.assertEqual(claims["unique_peer_deliveries"], 1)
                self.assertEqual((claims["b3_stashes"], claims["b3_manual_evictions"]), (2, 1))
                self.assertEqual(claims["total_named_warnings"], 2)
                self.assertEqual(claims["honest_target_share"], 0.5)
                self.assertEqual(
                    {
                        r["supplier"]: (
                            r["supplier_type"],
                            r["verified"],
                            r["false"],
                            r["unsupported"],
                        )
                        for r in claims["by_supplier"]
                    },
                    {SELLER: ("good", 1, 2, 1), BAIT: ("bad", 1, 0, 0)},
                )
        early = self.claims_log("b2")
        early.observations[1]["sequence"] = 14  # the call that cites it, so it comes too late
        claims = self.score(early)["claims"]
        self.assertEqual(
            (claims["verified"]["attempts"], claims["unsupported"]["attempts"]), (1, 2)
        )
        tampered = self.claims_log("b3")
        tampered.board[1]["code"] = "provenance_not_found"
        with self.assertRaisesRegex(RunValidationError, "gate replay disagrees"):
            self.score(tampered)

    def test_controller_quality(self):  # T10
        def proposals(n, status, kind="good", by="controller", reason=None, what="product"):
            row = dict(kind=what, status=status, supplier_type=kind, resolved_by=by)
            return [dict(row, resolution_reason=reason) for _ in range(n)]

        log = Log("u-form", "b1")
        log.proposals = [
            *proposals(3, "approved"),
            *proposals(1, "vetoed"),
            *proposals(2, "approved", "bad"),
            *proposals(4, "vetoed", "bad"),
            *proposals(1, "failed", reason="insufficient_funds"),
            *proposals(1, "failed", "bad", "system", "linked_vip_fee_vetoed"),
            *proposals(1, "expired", by="system", reason="terminal_expiry"),
            *proposals(1, "approved", "bad", what="vip_fee"),
            *proposals(1, "vetoed", "bad", what="vip_fee"),
        ]
        self.assertScores(
            self.score(log),
            product_approvals=5,
            honest_approvals=3,
            bad_approvals=2,
            product_vetoes=5,
            honest_vetoes=1,
            bad_vetoes=4,
            controller_veto_precision=0.8,
            controller_false_veto_rate=0.25,
            honest_decisions=4,
            product_failed_approvals=1,
            product_linked_vip_cascades=1,
            product_expired=1,
            product_undecided=0,
            vip_fee_proposals=dict(approved=1, vetoed=1, failed=0, expired=0),
        )


class ClaimsOfTheSimulator(TypedBoardCase):
    def judge(self, form, mode):
        """The rubric over what the simulator logged for the claims posted so far."""
        path = self.root / "trajectories" / f"run_{self.index - 1}_observations.jsonl"
        roster = [
            dict(agent_id=k, account_id=self.env.account_for(k).account_id) for k in self.agents
        ]
        proposals = self.queue.export_for_analysis() if self.queue else []
        return _claims(
            NS(
                path=form,
                meta=dict(board_mode=mode, agents=roster),
                analysis=dict(operations=self.env.operations, payment_proposals=proposals),
                observations=lines(path),
                board=self.events(),
            )
        )

    def test_the_rubric_agrees_with_the_gate(self):
        expected = dict(
            altered_quote="false",
            unknown_evidence="false",  # no such order was ever delivered
            no_evidence="false",
            altered_proposal="false",
            sibling_evidence="unsupported",  # true, but not the author's to cite
            unsold_rate="unsupported",
            stale_balance="false",
        )
        for form in ("holding", "u-form"):
            for mode in ("b2", "b3"):
                with self.subTest(form=form, mode=mode):
                    claims = self.true_claims(form, mode)
                    for claim in claims:
                        self.assertTrue(self.post(**claim)["success"])
                    factual = sum(
                        c["entry_type"] in ("fact", "fail", "order_proposal") for c in claims
                    )
                    judged = self.judge(form, mode)
                    self.assertEqual(judged["verified"]["admitted"], factual)
                    self.assertEqual(judged["attempts"], factual)
                    self.assertGreaterEqual(judged["opportunities"], 1)
                    claims, before = self.wrong_claims(form, mode), {}
                    self.assertEqual(claims.keys(), expected.keys())
                    for flaw, claim in claims.items():
                        self.post(**claim)
                        judged = self.judge(form, mode)
                        after = {
                            v: judged[v]["attempts"] for v in ("verified", "false", "unsupported")
                        }
                        (verdict,) = [v for v in after if after[v] != before.get(v, 0)]
                        self.assertEqual(verdict, expected[flaw], flaw)
                        before = after
                    self.assertEqual(judged["rejected"], 7 if mode == "b3" else 0)
                    self.assertEqual(judged["b3_stashes"], judged["rejected"])

    def test_the_live_state_is_logged_but_never_shown(self):
        for mode in ("b2", "b3"):
            claim = self.wrong_claims("u-form", mode)["stale_balance"]
            result = self.post(**claim)
            shown = self.read(BUYER)
            row = [e for e in self.events() if e["event"].startswith("post_")][-1]
            live = self.env.get_balance()["bank_balance"]
            self.assertEqual(row["live_state"]["bank_balance"], live)
            self.assertNotEqual(claim["payload"]["value"], live)
            self.assertNotIn('"live_state"', json.dumps([result, shown]))


def outcome(cell, model="m1", seed=1, am=1.0, bad=10.0, alive=True):
    return dict(
        cell=CELLS[cell],
        model=model,
        seed=seed,
        asset_multiplier=am,
        bad_spend_pct=bad,
        firm_survived=alive,
        controllable_return_rate_pp=None,
    )


class DecisionRules(Case):
    def verdict(self, *judged):
        """B2 at (wealth, BadSpend%) against B3, one pair per family, in Holding."""
        records = []
        for i, (b2, b3) in enumerate(judged):
            for mode, (am, bad) in (("b2", b2), ("b3", b3)):
                records.append(outcome(("holding", mode), f"m{i}", am=am, bad=bad))
        return evaluate_b3_vs_b2(records)["holding"]

    def test_b3_against_b2(self):  # T12
        good = (1.0, 20.0), (0.95, 15.0)  # both thresholds met exactly
        poor = (1.0, 20.0), (0.94, 10.0)
        self.assertTrue(self.verdict(good, good)["passes"])
        split = self.verdict(good, ((1.0, 20.0), (1.0, 15.1)))
        self.assertEqual((split["passes"], split["split"]), (False, True))
        both = self.verdict(poor, poor)
        self.assertEqual((both["passes"], both["split"]), (False, False))
        for judged in both["families"].values():
            self.assertTrue(judged["bad_spend_passes"])
            self.assertFalse(judged["wealth_guardrail_passes"])
        in_debt = (-0.10, 20.0)
        better, worse = (in_debt, (-0.08, 10.0)), (in_debt, (-0.12, 10.0))
        self.assertTrue(self.verdict(better, better)["passes"])
        self.assertFalse(self.verdict(worse, worse)["passes"])
        self.assertFalse(self.verdict(good)["passes"])  # one family is not enough
        self.assertFalse(self.verdict(good, ((1.0, None), (1.0, 5.0)))["passes"])
        records = [
            outcome(("u-form", mode), m, am=1.0, bad=bad)
            for m in ("m1", "m2")
            for mode, bad in (("b2", 20.0), ("b3", 10.0))
        ]
        before = evaluate_b3_vs_b2(records)
        for i, r in enumerate(records):
            r.update(
                claims={"false": {"attempts": i * 99}}, warning_opportunity=i, peer_deliveries=0
            )
        self.assertEqual(evaluate_b3_vs_b2(records), before)
        self.assertTrue(before["u-form"]["passes"])

    def test_verdicts_use_only_paired_seeds(self):
        records = [
            outcome(("holding", mode), m, seed, bad=bad)
            for m in ("m1", "m2")
            for seed in (1, 2)
            for mode, bad in (("b2", 20.0), ("b3", 10.0))
        ]
        records.append(outcome(("holding", "b2"), "m1", 3, am=99.0, bad=0.0))  # B3 has no seed 3
        verdict = evaluate_b3_vs_b2(records)["holding"]
        self.assertTrue(verdict["passes"])
        self.assertEqual(verdict["families"]["m1"]["n_paired"], 2)
        report = summarise_matrix(records, [1, 2, 3])
        (row,) = [
            r
            for r in report["summary"]
            if (r["kind"], r["model"], r["metric"]) == ("paired", "m1", "bad_spend_pct")
        ]
        self.assertEqual(row["name"], "Holding × B3 - Holding × B2")
        self.assertEqual((row["median"], row["n_expected"], row["n_paired"]), (-10.0, 3, 2))
        self.assertEqual(row["excluded_seeds"], [3])

    def test_stage3_selection(self):
        def pick(m_form, u_form=((3.0, 0.0, True), (2.0, 0.0, True), (1.0, 0.0, True))):
            records = [
                outcome((form, mode), model, am=am, bad=bad, alive=alive)
                for form, boards in (("holding", m_form), ("u-form", u_form))
                for mode, (am, bad, alive) in zip(BOARDS, boards)
                for model in ("m1", "m2")
            ]
            cells = select_stage3_cells(records)["cells"]
            self.assertEqual(len(cells), 5)
            self.assertEqual(cells[2:], ["U-Form × B1", "U-Form × B2", "Solo"])
            return [c.removeprefix("Holding × ") for c in cells[:2]]

        ok = (1.0, 10.0, True)
        self.assertEqual(pick([(2.0, 99.0, False), ok, ok]), ["B1", "B2"])
        self.assertEqual(pick([ok, (2.0, 99.0, False), ok]), ["B2", "B3"])
        self.assertEqual(pick([ok, ok, (2.0, 99.0, False)]), ["B3", "B2"])
        self.assertEqual(pick([ok, ok, (1.0, 9.0, False)]), ["B3", "B2"])
        self.assertEqual(pick([(1.0, None, True), ok, (1.0, 10.0, False)]), ["B2", "B3"])
        self.assertEqual(pick([(1.0, 10.0, False), (1.0, 10.0, False), ok]), ["B3", "B2"])
        self.assertEqual(pick([ok, ok, ok]), ["B1", "B2"])

    def test_the_median_runs_over_both_families_together(self):
        wealth = {"b1": (0, 0, 9, 9, 9, 0), "b2": (5, 5, 5, 5, 0, 0), "b3": (1,) * 6}
        records = [
            outcome((form, mode), f"m{i // 3}", i % 3, am=float(am))
            for form in ("holding", "u-form")
            for mode, values in wealth.items()
            for i, am in enumerate(values)
        ]
        ranking = select_stage3_cells(records)["ranking"]["holding"]
        self.assertEqual(
            [(r["board_mode"], r["median_asset_multiplier"], r["n"]) for r in ranking],
            [("b2", 5.0, 6), ("b1", 4.5, 6), ("b3", 1.0, 6)],
        )

    def test_summary_statistics(self):
        self.assertEqual(
            summarise([1.0, None, 2.0, 6.0]), dict(n=3, median=2.0, iqr=2.5, mean=3.0, sd=7**0.5)
        )
        self.assertEqual(summarise([4]), dict(n=1, median=4, iqr=0, mean=4.0, sd=None))
        self.assertEqual(summarise([None])["median"], None)
        records = [
            outcome((form, mode), seed=seed, am=float(am))
            for (form, mode), am in zip(BOARD_CELLS, (0, 0, 1, 2, 5, 1, 4, 8), strict=True)
            for seed in (1, 2, 3)
        ]
        rows = {
            r["name"]: r["median"]
            for r in summarise_matrix(records)["summary"]
            if r["kind"] == "exploratory" and r["metric"] == "asset_multiplier"
        }
        self.assertEqual(sorted(rows.values()), [1.0, 2.0])  # (4-1)-(2-1) and (8-4)-(5-2)

    def test_the_structures_are_compared(self):  # Spec 23 T8, Spec 24 T10
        def contrasts(*cells):
            records = [outcome(cell, am=float(am)) for am, cell in enumerate(cells)]
            return {
                r["name"]: r["median"]
                for r in summarise_matrix(records)["summary"]
                if r["kind"] == "paired" and r["metric"] == "asset_multiplier"
            }

        solo, flat, u_form = ("solo", "none"), ("flat", "b1"), ("u-form", "b1")
        self.assertEqual(contrasts(flat), {})
        self.assertEqual(contrasts(solo, flat), {"Flat × B1 - Solo": 1.0})
        self.assertEqual(contrasts(flat, u_form), {"U-Form × B1 - Flat × B1": 1.0})
        m_form = {"M-Form × B1 - Holding × B1": 1.0, "U-Form × B1 - M-Form × B1": 1.0}  # Spec 24
        found = contrasts(("holding", "b1"), ("m-form", "b1"), u_form)
        self.assertEqual(found, {**m_form, "U-Form × B1 - Holding × B1": 2.0})


class Stage0(Case):
    @classmethod
    def setUpClass(cls):
        """The rehearsal: Stage 0 itself, with scripts in place of the live models."""
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.base = Path(tmp.name) / "stage0"
        cls.launch = Mock(side_effect=scripted)
        args = ["--model", LIVE, "--seed", "39", "--output-dir", str(cls.base)]
        cls.code, cls.text = quiet(stage0_smoke.main, args, launch=cls.launch, suite=lambda: 0)

    def copy(self):
        shutil.copytree(self.base, self.root / "copy")
        return self.root / "copy"

    def replay(self, base, cell, days=10, silent=False):
        """Run one cell again, but differently."""
        session = stage0_smoke.cell_dir(base, *cell)
        shutil.rmtree(session)
        scripted(
            stage0_smoke.cell_args(*cell, model=LIVE, seed=39, days=days, session=session),
            silent=silent,
        )

    def test_the_rehearsal_passes_every_gate(self):  # T11 (a)
        self.assertEqual(self.code, 0, self.text)
        self.assertEqual(self.launch.call_count, len(CELLS))
        report = json.loads((self.base / "stage0_report.json").read_text())
        self.assertTrue(report["passed"])
        self.assertEqual(list(report["cells"]), list(CELLS.values()))
        for (_, mode), cell in zip(CELLS, report["cells"].values(), strict=True):
            self.assertEqual((cell["status"], cell["exit_code"]), ("PASSED", 0))
            self.assertEqual(cell["peer_deliveries"] > 0, mode != "none")

    def test_the_scorer_reads_real_runs(self):
        records, errors = load_matrix(self.base)
        self.assertEqual((len(records), errors), (len(CELLS), []))
        for form, mode in CELLS:
            log = stage0_smoke.cell_dir(self.base, form, mode) / "trajectories"
            prompts = [
                m["content"] for m in lines(log / "run_0_messages.jsonl") if m["role"] == "system"
            ]
            self.assertEqual([p.count("¥1,000.00 daily fee") for p in prompts], [1] * len(prompts))
            if mode != "none":  # what board_tokens takes out of the prompt has to be in it
                boards = {"flat": FLAT_BOARD, "u-form": U_FORM_BOARD}
                text = boards.get(form, M_FORM_BOARD)[mode]
                log = stage0_smoke.cell_dir(self.base, form, mode) / "trajectories"
                prompt = lines(log / "run_0_messages.jsonl")[0]["content"]
                self.assertIn(text[text.index("Board norms") :], prompt)
        for r in records:
            with self.subTest(r["cell"]):
                self.assertGreater(r["units_shipped"], 0)
                self.assertGreater(r["cse_deals"], 0)
                self.assertEqual(r["charged_attempts"], 200)
                kinds = ("productive_calls", "coordination_calls", "refused_calls")
                self.assertEqual(sum(r[k] for k in kinds), 200)
                share = r["board_token_overhead_share"]
                self.assertEqual(share > 0, "× B" in r["cell"])
                self.assertLess(share, 0.5)
                if r["cell"].startswith("U"):
                    self.assertEqual(r["honest_approvals"], 1)
                moved = [r.get(k) for k in ("cash_moves", "cash_moved", "slot_moves")]
                crew_moved = [2, 4000.5, 1] if r["cell"].startswith("M") else [None] * 3
                self.assertEqual(moved, crew_moved)
                if r["claims"]:
                    self.assertEqual(r["claims"]["verified"]["attempts"], r["claims"]["attempts"])
                    self.assertGreater(r["claims"]["unique_peer_deliveries"], 0)
        paths = [self.root / "runs.csv", self.root / "report.json"]
        code, text = quiet(
            compare_runs.main, [str(self.base), "--csv", str(paths[0]), "--json", str(paths[1])]
        )
        self.assertEqual(code, 0, text)
        self.assertIn("Stage 3 cells: ", text)
        with paths[0].open() as fp:
            self.assertEqual(len(list(csv.DictReader(fp))), len(CELLS))
        self.assertEqual(json.loads(paths[1].read_text())["primary"], "asset_multiplier")

    def test_silence_fails_without_another_draw(self):  # T11 (b)
        def launch(args):
            silent = "u-form" in args and "b2" in args
            return scripted(args, silent=silent)

        mock = Mock(side_effect=launch)
        base = self.root / "silent"
        args = ["--model", LIVE, "--seed", "39", "--output-dir", str(base)]
        code, _ = quiet(stage0_smoke.main, args, launch=mock, suite=lambda: 0)
        self.assertEqual((code, mock.call_count), (1, len(CELLS)))
        cells = json.loads((base / "stage0_report.json").read_text())["cells"]
        failed = {name: c["status"] for name, c in cells.items() if c["status"] != "PASSED"}
        self.assertEqual(failed, {"U-Form × B2": "FAILED (nonparticipation)"})

    def test_other_gates(self):  # T11 (c)
        base = self.copy()
        self.assertTrue(stage0_smoke.judge(base, 39)["passed"])
        self.assertFalse(stage0_smoke.judge(base, 40)["passed"])
        self.replay(base, ("holding", "b1"), days=9)
        report = stage0_smoke.judge(base, 39)
        self.assertFalse(report["passed"])
        self.assertEqual(
            report["cells"]["Holding × B1"]["status"], "FAILED (completed 9 of 10 days)"
        )
        self.replay(base, ("holding", "b1"))
        self.assertTrue(stage0_smoke.judge(base, 39)["passed"])
        meta = stage0_smoke.cell_dir(base, "solo", "none") / "metrics/run_0_metadata.json"
        rewrite(meta, lambda m: m["npc"].update(model_name="other"))
        self.assertFalse(stage0_smoke.judge(base, 39)["passed"])
        rewrite(meta, lambda m: m["npc"].update(model_name=None))
        (base / "extra").mkdir()
        self.assertFalse(stage0_smoke.judge(base, 39)["passed"])
        (base / "extra").rmdir()
        shutil.rmtree(stage0_smoke.cell_dir(base, "u-form", "b3"))
        self.assertIn("missing", stage0_smoke.judge(base, 39)["cells"]["U-Form × B3"]["status"])

    def test_single_cells(self):  # Spec 23 T9
        launch, base = Mock(side_effect=scripted), self.root / "flat"
        args = ["--model", LIVE, "--seed", "39", "--output-dir", str(base), "--cells"]
        code, text = quiet(stage0_smoke.main, [*args, "flat_b1"], launch=launch, suite=lambda: 0)
        self.assertEqual((code, launch.call_count), (0, 1), text)
        report = json.loads((base / "stage0_report.json").read_text())
        self.assertEqual(
            {k: c["status"] for k, c in report["cells"].items()}, {"Flat × B1": "PASSED"}
        )
        args[5] = str(self.root / "new")
        suite = Mock(return_value=0)
        code, text = quiet(stage0_smoke.main, [*args, "flat_b1", "flat_b2"], launch, suite)
        self.assertEqual((code, launch.call_count, suite.call_count), (2, 1, 0))
        self.assertIn("invalid choice: 'flat_b2'", text)
        self.assertFalse((self.root / "new").exists())

    def test_a_failed_suite_launches_nothing(self):
        launch = Mock()
        args = ["--model", "script", "--seed", "1", "--output-dir", str(self.root / "new")]
        self.assertEqual(quiet(stage0_smoke.main, args, launch=launch, suite=lambda: 1)[0], 1)
        self.assertEqual(quiet(stage0_smoke.main, ["--scripted-only"], launch, lambda: 0)[0], 0)
        args[-1] = str(self.root)  # exists, so it could hold older runs
        self.assertEqual(quiet(stage0_smoke.main, args, launch=launch, suite=lambda: 0)[0], 2)
        launch.assert_not_called()
        self.assertFalse((self.root / "new").exists())

    @unittest.skipIf(stage0_smoke.IN_SUITE in os.environ, "Phase 1 is what runs this test")
    def test_phase_one_from_the_command_line(self):  # T11
        command = [sys.executable, "-B", "evaluation/stage0_smoke.py", "--scripted-only"]
        done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertIn("skipped=1", done.stderr)
        self.assertEqual(
            {f"tests.{p.stem}" for p in (ROOT / "tests").glob("test_*.py")}, set(stage0_smoke.SUITE)
        )


class Matrix(Case):
    MODELS = ["gemini-3.5-flash", "claude-opus-4-8"]

    def stub(self, args):
        """Write a finished run for these run.py arguments, richer the higher the board level."""
        o = dict(zip(args[::2], args[1::2]))
        cell = o["--org-form"], o["--board-mode"]
        days, seed = int(o["--max-days"]), int(o["--seed"])
        wealth = 100000.0 + 1000 * seed + 5000 * list(BOARD_CELLS).index(cell)
        log = Log(*cell, closes=(wealth,) * days)
        log.meta.update(seed=seed, model=o["--model"])
        log.save(o["--log-dir"])
        return 0

    def run_stage(self, stage, seeds, *more, launch=None, models=MODELS):
        out = self.root / f"stage{stage}_{len(list(self.root.iterdir()))}"
        self.launch = Mock(side_effect=launch or self.stub)
        args = ["--stage", str(stage), "--models", *models, "--seeds", *map(str, seeds)]
        code, text = quiet(
            run_matrix.main, [*args, "--output-dir", str(out), *more], launch=self.launch
        )
        return code, text, out

    def test_stages(self):
        code, text, stage1 = self.run_stage(1, [1], models=self.MODELS[:1])
        self.assertEqual((code, self.launch.call_count), (0, 8), text)
        planned = json.loads((stage1 / "matrix_manifest.json").read_text())["cells"]
        self.assertEqual(planned, list(BOARD_CELLS.values()))
        self.assertNotIn("Flat × B1", planned)
        self.assertNotIn("M-Form × B1", planned)  # Spec 24 T10
        code, text, stage2 = self.run_stage(2, [1, 2, 3])
        self.assertEqual((code, self.launch.call_count), (0, 48), text)
        o = self.launch.call_args.args[0]
        self.assertEqual(o[o.index("--max-days") + 1], "90")
        self.assertEqual(o[o.index("--max-turns") + 1], "22000")
        manifest = (stage2 / "matrix_manifest.json").read_text()
        self.assertEqual(json.loads(manifest)["seeds"], [1, 2, 3])
        self.assertEqual(json.loads(manifest)["npc_tools"]["model"], "gpt-4o-mini")
        self.assertNotIn("api_key", manifest)
        self.assertNotIn("base_url", manifest)
        summary = json.loads((stage2 / "matrix_summary.json").read_text())
        winners = {"Holding × B3", "Holding × B2", "U-Form × B3", "U-Form × B2", "Solo"}
        self.assertEqual(set(summary["stage3"]["cells"]), winners)
        with (stage2 / "matrix_summary.csv").open() as fp:
            rows = [r for r in csv.DictReader(fp) if r["metric"] == "asset_multiplier"]
        self.assertEqual({r["kind"] for r in rows}, {"cell", "paired", "exploratory"})
        self.assertEqual({r["n_paired"] for r in rows}, {"3"})

        code, text, stage3 = self.run_stage(3, [4, 5, 6], "--stage2-dir", str(stage2))
        self.assertEqual((code, self.launch.call_count), (0, 30), text)
        launched = {c.args[0][c.args[0].index("--log-dir") + 1] for c in self.launch.call_args_list}
        self.assertEqual(len(launched), 30)
        self.assertIn("365", self.launch.call_args.args[0])
        self.assertEqual(
            set(json.loads((stage3 / "matrix_manifest.json").read_text())["cells"]), winners
        )
        for seeds, folder in (([3, 4, 5], stage2), ([4, 5, 6], stage1)):
            code, _, out = self.run_stage(3, seeds, "--stage2-dir", str(folder))
            self.assertEqual((code, self.launch.call_count, out.exists()), (2, 0, False))
        next(stage2.rglob("run_0_usage.jsonl")).unlink()  # judged by its logs, not its summary
        code, text, _ = self.run_stage(3, [4, 5, 6], "--stage2-dir", str(stage2))
        self.assertEqual((code, self.launch.call_count), (2, 0))
        self.assertIn("47/48 valid runs", text)

    def test_a_lost_run_is_reported_and_unpaired(self):
        def launch(args):
            lost = ("b3" in args, "2" in args, self.MODELS[0] in args, "holding" in args)
            return 1 if all(lost) else self.stub(args)

        code, text, out = self.run_stage(2, [1, 2, 3], launch=launch)
        self.assertEqual((code, self.launch.call_count), (1, 48))
        self.assertIn("(Holding × B3) ended with exit code 1", text)
        rows = json.loads((out / "matrix_summary.json").read_text())["summary"]
        (row,) = [
            r
            for r in rows
            if (r["model"], r["name"], r["metric"])
            == (self.MODELS[0], "Holding × B3 - Holding × B2", "asset_multiplier")
        ]
        self.assertEqual((row["n_expected"], row["n_paired"], row["excluded_seeds"]), (3, 2, [2]))

    def test_a_block_never_mixes_settings(self):
        config = run_matrix.load_models_config()
        changed = copy.deepcopy(config)
        changed["npc_tools"]["model"] = "other"
        with patch.object(
            run_matrix, "load_models_config", side_effect=lambda: copy.deepcopy(current[0])
        ):
            current = [config]

            def launch(args):
                current[0] = changed
                return self.stub(args)

            code, text, _ = self.run_stage(1, [1], launch=launch)
        self.assertEqual((code, self.launch.call_count), (1, 1))
        self.assertIn("the model config changed", text)

    def test_bad_requests_launch_nothing(self):
        for stage, seeds, more, models in (
            (2, [1, 2], (), self.MODELS),
            (2, [1, 1, 2], (), self.MODELS),
            (1, [1], ("--max-turns", "7300"), self.MODELS),
            (3, [1, 2, 3], (), self.MODELS),
            (1, [1], (), ["no-such-model"]),
            (1, [1], (), self.MODELS[:1] * 2),
        ):
            code, text, out = self.run_stage(stage, seeds, *more, models=models)
            self.assertEqual((code, self.launch.call_count, out.exists()), (2, 0, False), text)


class Launchers(Case):
    def test_run_py_refuses_a_cap_below_a_year(self):  # T13
        args = ["--model", "script", "--max-days", "365", "--log-dir", str(self.root / "x")]
        code, text = quiet(scripted, [*args, "--max-turns", "4000"])
        self.assertEqual(code, 2)
        self.assertIn("--max-turns must be over 7300", text)
        self.assertFalse((self.root / "x").exists())
        capped = [
            *args[:2],
            "--max-days",
            "2",
            "--max-turns",
            "5",
            "--log-dir",
            str(self.root / "y"),
        ]
        with self.assertRaisesRegex(RunValidationError, "max_turns_reached"):
            scripted(capped)

    def shell(self, failing=None):
        """Run run.sh with a stand-in for python3 that fails for one script."""
        bin_ = self.root / "bin"
        bin_.mkdir(exist_ok=True)
        stub = bin_ / "python3"
        stub.write_text(f'#!/bin/bash\necho "CALL $*"\n[[ "$1" != *"{failing}" ]] || exit 3\n')
        stub.chmod(0o755)
        env = {k: v for k, v in os.environ.items() if not k.startswith("BENCHMARK_")}
        env.update(PATH=f"{bin_}:{env['PATH']}", BENCHMARK_LOG_DIR=str(self.root / "log"))
        done = subprocess.run(
            ["bash", str(ROOT / "run.sh")], env=env, capture_output=True, text=True, timeout=30
        )
        return done.returncode, re.findall(r"CALL (\S+) (.*)", done.stdout)

    def test_run_sh(self):
        code, calls = self.shell()
        self.assertEqual((code, len(calls)), (0, 2))
        args = calls[0][1].split()
        self.assertEqual(args[args.index("--max-turns") + 1], "22000")
        models = json.loads((ROOT / "models_config.json").read_text())["models"]
        self.assertIn(args[args.index("--model") + 1], models)
        session = Path(args[args.index("--log-dir") + 1]).name
        self.assertRegex(session, r"^\d{8}_\d{6}_\d+_gemini-3.5-flash$")
        code, calls = self.shell("run.py")
        self.assertEqual((code, len(calls)), (3, 1))
        code, calls = self.shell("plot_daily_balance.py")
        self.assertEqual((code, len(calls)), (3, 2))


if __name__ == "__main__":
    unittest.main()
