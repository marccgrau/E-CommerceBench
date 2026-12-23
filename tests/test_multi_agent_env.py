"""Offline integration checks for the shared-clock runner."""

import csv
import hashlib
import json
import math
import os
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import run
from agent.coordinator import NUDGE, AgentInstance, run_episode
from agent.ecommerce_agent import (
    EcommerceBenchAgent,
    resolve_model_config,
    resolve_npc_config,
)
from agent.ecommerce_tool_manager import EcommerceToolManager
from agent.llm_client import MultiProviderClient, Request, cost_usd, normalise_usage
from agent.observations import MAX_RESULT_CHARS, ROW_FIELDS
from context_manager.base import CLEARED_NOTICE, ContextManager, ContextOverflow
from tools import BASE_TOOLS, ECOMMERCE_TOOL_SCHEMAS, Chatbox, CheckBalance
from tools.ecommerce_env import EcommerceEnv
from tools.opponent.chatbox_helpers import _build_product_table
from tools.opponent.supplier_llm import SupplierLLM
from tools.validation import ToolInputError, validate_call

SYSTEM = {"role": "system", "content": "Run a shop."}
USER = {"role": "user", "content": "First briefing."}
SKU = "b4af883459aa"
METRO = "metrowholesale@wholesale.com"
OPEN = {"store_type": "beauty", "store_name": "Shop"}
OFFER = {"action": "offer", "sku_id": SKU, "price": 280, "quantity": 300}
SCHEMAS = {t["name"]: t["parameters"] for t in ECOMMERCE_TOOL_SCHEMAS}


def count(text):
    return len(text) // 4


def call(name="check_balance", args="{}", cid="id"):
    if isinstance(args, dict):
        args = json.dumps(args)
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}


def chat(line, uid=METRO, history=0):
    body = line if isinstance(line, str) else json.dumps(line)
    return call(
        "chatbox", {"uid": uid, "content": f"```negotiate\n{body}\n```", "history_count": history}
    )


def supplier(messages):
    return "Thank you."


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


class Script:
    def __init__(self, action=lambda i, req: [call()]):
        self.action = action
        self.n = 0

    def build_request(self, messages, tool_schemas):
        return Request({"messages": messages, "tools": tool_schemas}, 16384)

    def send(self, request):
        self.n += 1
        calls = self.action(self.n, request.body)
        msg = {"role": "assistant", "content": "" if calls else "thinking"}
        if calls:
            msg["tool_calls"] = [dict(c, id=f"native_{self.n}_{i}") for i, c in enumerate(calls)]
        return {
            "message": msg,
            "cut_off": False,
            "model_version": "script-1",
            "finish_reason": "stop",
            "usage": normalise_usage("chat", {"prompt_tokens": 3, "completion_tokens": 2}),
        }


class EpisodeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.runner = EcommerceBenchAgent("script", max_day=1, log_dir=self.root)
        plots = patch("tools.chatbox._plot_negotiation_charts")
        plots.start()
        self.addCleanup(plots.stop)

    def play(self, clients=None, job=None, runner=None):
        return (runner or self.runner).run(
            job, clients=clients or {"solo": Script()}, supplier_llm=supplier, count_tokens=count
        )

    def log(self, suffix, index=0):
        return lines(self.root / "trajectories" / f"run_{index}_{suffix}.jsonl")

    def manager(self, days=1, seed=7, index=0):
        job = {"agent_info": {"max_day": days, "seed": seed, "run_index": index}}
        m = EcommerceToolManager.init(job, log_dir=self.root, supplier_llm=supplier)
        self.addCleanup(m.close)
        return m

    def agent(self, name="solo", client=None):
        return AgentInstance(
            name,
            "trader",
            client or Script(),
            ContextManager([SYSTEM], count),
            [],
            BASE_TOOLS,
            slots_left=20,
        )

    def test_solo_three_days(self):
        res = self.play(job={"agent_info": {"max_day": 3}})
        self.assertEqual((res["termination_reason"], res["final_day"]), ("max_days_reached", 3))
        messages = self.log("messages")
        briefings = [m["content"] for m in messages if m.get("role") == "user"]
        self.assertEqual(len(briefings), 3)
        self.assertEqual(["New Year Kickoff Sale" in b for b in briefings], [True, False, False])
        results = [json.loads(m["content"]) for m in messages if m.get("role") == "tool"]
        self.assertEqual(len(results), 60)
        for i, result in enumerate(results):
            day, slot = divmod(i, 20)
            self.assertEqual(result["day"], day + 1)
            self.assertEqual(
                result["turn"],
                {"day": day + 1, "round": slot + 1, "sequence": i + 1, "slots_left": 19 - slot},
            )
        with (self.root / "balance/run_0_daily_balance.csv").open() as fp:
            self.assertEqual(
                [row["phase"] for row in csv.DictReader(fp)],
                ["opening", "close", "close", "close", "final"],
            )

    def test_frozen_time_trigger_order_and_horizon(self):
        m, a = self.manager(), self.agent()
        env = m.env
        start = env.current_time
        for action in [
            call("open_store", OPEN),
            call(),
            call("check_warehouse"),
            call("ship_orders"),
            call("market_search"),
            call("supplier_search"),
        ]:
            m.dispatch(a, action, 1)
            self.assertEqual((env.current_time, env.day_count), (start, 0))
        order = []
        with (
            patch.object(
                env, "_process_sales_for_date", side_effect=lambda day: order.append(day) or {}
            ),
            patch.object(env, "_process_events_for_date", side_effect=order.append),
        ):
            m.end_day()
        self.assertEqual(order, [date(2026, 1, 1), date(2026, 1, 2)])
        self.assertEqual(env.wait_for_next_day()["events"], [])
        self.assertEqual(env.day_count, 1)
        before = (env.bank_balance, len(env.stores), a.slots_left)
        result = json.loads(m.dispatch(a, call("open_store", dict(OPEN, store_type="fashion")), 2))
        self.assertEqual((result["code"], result["charged"]), ("episode_ended", False))
        self.assertEqual(before, (env.bank_balance, len(env.stores), a.slots_left))

    def test_rotation_and_shared_briefing(self):
        m = self.manager(2)
        with self.assertRaises(ValueError):
            run_episode([self.agent(n) for n in "abc"], m)
        run_episode([self.agent(n) for n in "ab"], m)
        messages = self.log("messages")
        self.assertEqual(
            "".join(r["agent_id"] for r in messages if r["role"] == "tool"), "ab" * 10 + "ba" * 10
        )
        briefs = [r["content"] for r in messages if r["role"] == "user"]
        self.assertEqual(briefs[::2], briefs[1::2])
        self.assertIn("New Year Kickoff Sale", briefs[0])
        self.assertGreater(len(briefs[0]), 200)

    def test_four_agents_share_twenty_calls(self):
        m = self.manager(4)
        run_episode([self.agent(n) for n in "abcd"], m)
        tools = [r for r in self.log("messages") if r["role"] == "tool"]
        self.assertEqual(
            "".join(r["agent_id"] for r in tools), "abcd" * 5 + "bcda" * 5 + "cdab" * 5 + "dabc" * 5
        )
        self.assertEqual(
            [json.loads(r["content"])["turn"]["slots_left"] for r in tools[:20]],
            [n for n in reversed(range(5)) for _ in range(4)],
        )

    def test_siblings_skip_later_rounds(self):
        self.play({"solo": Script(lambda i, req: [call()] * (4 if i == 1 else 1))})
        results = [json.loads(m["content"]) for m in self.log("messages") if m["role"] == "tool"]
        self.assertEqual([r["code"] for r in results[1:4]], ["sibling_denied"] * 3)
        self.assertEqual(results[4]["turn"]["round"], 5)
        self.assertEqual(len(results), 20)

    def test_quota_and_native_ids(self):
        self.play({"solo": Script(lambda i, req: [call()] + [call("open_store", OPEN)] * 22)})
        messages = self.log("messages")
        tools = [m for m in messages if m["role"] == "tool"]
        self.assertEqual(len(tools), 23)
        results = [json.loads(m["content"]) for m in tools]
        self.assertEqual(
            [r["code"] for r in results[1:]], ["sibling_denied"] * 19 + ["quota_exceeded"] * 3
        )
        self.assertEqual([r["charged"] for r in results[1:]], [True] * 19 + [False] * 3)
        self.assertEqual(len(self.log("usage")), 1)
        self.assertEqual(self.log("usage")[0]["call_ids"], [m["call_id"] for m in tools])
        self.assertTrue(all(m["tool_call_id"] == m["call_id"] for m in tools))
        self.assertNotIn("prompt_tokens", json.dumps(messages))

    def test_silence_and_usage(self):
        clients = {"a": Script(lambda i, req: []), "b": Script()}
        roster = [{"agent_id": k, "agent_role": "manager"} for k in clients]
        self.play(clients, {"agents": roster, "agent_info": {"max_day": 2}})
        self.assertEqual([c.n for c in clients.values()], [6, 20])
        events = [m for m in self.log("messages") if m.get("_event") == "day_forfeited"]
        self.assertEqual([e["slots_lost"] for e in events], [10, 10])
        usage = self.log("usage")
        self.assertEqual([r["generation_seq"] for r in usage], list(range(1, 27)))
        self.assertEqual(sum(not r["call_ids"] for r in usage), 6)
        self.assertTrue(all(r["cost_usd"] is None and r["prompt_tokens"] == 3 for r in usage))

    def test_finish_day_ends_only_the_callers_day(self):
        done = [call("finish_day")]
        clients = {"a": Script(lambda i, req: [call()] if i % 2 else done), "b": Script()}
        roster = [{"agent_id": k, "agent_role": "manager"} for k in clients]
        res = self.play(clients, {"agents": roster, "agent_info": {"max_day": 2}})
        self.assertEqual((res["termination_reason"], res["final_day"]), ("max_days_reached", 2))
        self.assertEqual([c.n for c in clients.values()], [4, 20])
        messages = self.log("messages")
        tools = [m for m in messages if m["role"] == "tool"]
        self.assertEqual("".join(m["agent_id"] for m in tools), "abab" + "b" * 8 + "baba" + "b" * 8)
        ends = [r for r in map(json.loads, (m["content"] for m in tools)) if "day_finished" in r]
        self.assertEqual([(r["charged"], r["turn"]["slots_left"]) for r in ends], [(False, 0)] * 2)
        self.assertFalse([m for m in messages if m.get("_event") == "day_forfeited"])

    def test_finish_day_changes_nothing_in_the_shop(self):
        m = self.manager()
        a, env = self.agent(), m.env
        before = env.get_balance(), env.current_time, env.day_count, env.rng.getstate()
        result = json.loads(m.dispatch(a, call("finish_day"), 1))
        self.assertTrue(result["day_finished"])
        self.assertEqual(
            before, (env.get_balance(), env.current_time, env.day_count, env.rng.getstate())
        )

    def test_the_agent_is_told_it_may_finish(self):
        self.play()
        self.assertIn("finish_day", self.log("messages")[0]["content"])
        self.assertIn("finish_day", NUDGE)

    def test_finish_day_in_a_longer_reply(self):
        late = [call(), call("finish_day")]
        early = [call("finish_day"), call("open_store", OPEN)]
        self.play({"solo": Script(lambda i, req: late if i == 1 else early)})
        results = [json.loads(m["content"]) for m in self.log("messages") if m["role"] == "tool"]
        self.assertEqual(
            [(r.get("code"), r.get("charged"), r["turn"]["slots_left"]) for r in results],
            [
                (None, None, 19),
                ("sibling_denied", True, 18),
                (None, False, 0),
                ("quota_exceeded", False, 0),
            ],
        )

    def test_reply_limit_also_bounds_nudges(self):
        res = self.play({"solo": Script(lambda i, req: [])}, {"agent_info": {"max_turn": 2}})
        self.assertEqual(res["termination_reason"], "max_turns_reached")
        self.assertEqual(len(self.log("usage")), 2)

    def test_acl_and_role(self):
        def action(i, req):
            self.assertEqual([t["name"] for t in req["tools"]], ["check_balance"])
            self.assertEqual(json.dumps(req).count("Use only facts."), 1)
            self.assertIn("Use only facts.", req["messages"][0]["content"])
            self.assertNotIn("agent_id", json.dumps(req))
            return [call("wait_for_next_day" if i % 2 else "open_store", OPEN)]

        spec = {
            "agent_id": "a",
            "agent_role": "lead",
            "instructions": "Use only facts.",
            "allowed_tools": ["check_balance"],
        }
        self.play({"a": Script(action)}, {"agents": [spec], "tool_schemas": []})
        results = [json.loads(m["content"]) for m in self.log("messages") if m["role"] == "tool"]
        self.assertEqual(len(results), 20)
        self.assertTrue(all(r["code"] == "tool_not_allowed" and r["charged"] for r in results))
        for roster in ([spec, spec], [dict(spec, allowed_tools=["wait_for_next_day"])]):
            with self.assertRaises(ValueError):
                self.play({"a": Script()}, {"agents": roster})

    def test_bad_calls_never_mutate(self):
        m, a = self.manager(), self.agent()
        m.env.platform_wallet = 42
        m.env.supplier_llm = Mock()
        for i, c in enumerate(
            [
                call("withdraw", "{"),
                call("withdraw", '{"amount":1e400}'),
                call("ship_orders", "null"),
                call("chatbox", {"uids": [METRO], "content": "x"}),
                chat([OFFER]),
                chat(dict(OFFER, quantity="abc")),
                call("withdraw"),
            ]
        ):
            result = json.loads(m.dispatch(a, c, 1, cut_off=i == 6))
            self.assertTrue(result["charged"])
            self.assertEqual(result["turn"]["slots_left"], 19 - i)
        self.assertEqual(m.env.platform_wallet, 42)
        self.assertFalse(
            m.env.contacted_suppliers
            or m.env.supplier_chat_history
            or getattr(m.env, "kernel_manager", None)
        )
        m.env.supplier_llm.assert_not_called()

    def test_search_does_not_move_transit_rng(self):
        env = self.manager().env
        state = env.rng.getstate()
        first = env.supplier_search()
        self.assertEqual(first, env.supplier_search())
        catalogue = _build_product_table(env, "Metro Wholesale")
        self.assertEqual(catalogue, _build_product_table(env, "Metro Wholesale"))
        env.seed += 1
        self.assertNotEqual(first, env.supplier_search())
        self.assertNotEqual(catalogue, _build_product_table(env, "Metro Wholesale"))
        self.assertEqual(state, env.rng.getstate())

    def test_shortfall_and_observations(self):
        m, a = self.manager(15), self.agent("a")
        order = chat(
            dict(OFFER, sku_id="5217e60e5fc5", price=2000, quantity=10),
            "forgecommerce@wholesale.com",
        )
        result = json.loads(m.dispatch(a, order, 1))
        receipt = result["orders_placed"][0]
        visible = [result["negotiation_responses"][0]["obs_id"], receipt["obs_id"]]
        while not m.env.is_done:
            m.end_day()
            briefing = json.loads(m.briefing(["a", "b"], 10).split("\n", 1)[1])
            if briefing["deliveries"]:
                break
        (delivery,) = briefing["deliveries"]
        self.assertEqual(
            (delivery["order_id"], delivery["ordered_quantity"], delivery["arrived_quantity"]),
            (receipt["order_id"], 10, 6),
        )
        self.assertNotIn("defective", str(delivery))
        visible.append(delivery["obs_id"])
        visible.append(json.loads(m.dispatch(a, call(), 1))["obs_id"])
        warehouse = json.loads(m.dispatch(a, call("check_warehouse"), 2))
        visible.append(warehouse["items"][delivery["product_id"]]["obs_id"])
        trace = json.loads(m.dispatch(a, call("trace_return_sources"), 3))["products"][0]
        visible.append(trace["obs_id"])
        self.assertIsNone(trace["realized_return_rate"])
        self.assertEqual(trace["supplier_sources"][0]["supplier"], delivery["supplier"])
        rows = self.log("observations")
        self.assertEqual({r["kind"] for r in rows}, set(ROW_FIELDS) - {"pending_terms"})
        self.assertEqual(visible, [f"obs_{i:06d}" for i in range(1, 7)])
        self.assertEqual(visible, [r["obs_id"] for r in rows])
        self.assertNotRegex(
            json.dumps(rows), r"defective|supplier_id|pending_deliveries|fraud_type"
        )
        for r in rows:
            self.assertEqual(set(r["row"]), set(ROW_FIELDS[r["kind"]]))
            self.assertEqual(r["viewers"], ["a", "b"] if r["kind"] == "delivery" else ["a"])
            self.assertEqual(m.registry.get(r["obs_id"], "a").row, r["row"])
            self.assertEqual(m.registry.get(r["obs_id"], "b") is not None, r["kind"] == "delivery")

    def test_cent_quote_and_cycle(self):
        m, a = self.manager(), self.agent()

        def negotiate(**terms):
            reply = json.loads(m.dispatch(a, chat(dict(OFFER, quantity=1, **terms)), 1))
            return reply["negotiation_responses"][0]

        first = negotiate(price=60)
        self.assertEqual(first["cycle"], 0)
        self.assertEqual(first["price"], round(first["price"], 2))
        self.assertEqual(first["supplier"], METRO)
        self.assertTrue(negotiate(action="accept", price=first["price"])["order_placed"])
        self.assertEqual(negotiate(price=60)["cycle"], 1)

    def test_fitting_registers_only_visible_rows_and_pins_receipts(self):
        m, a = self.manager(), self.agent()
        m.env.warehouse = dict.fromkeys(m.env.products, 1)
        text = m.dispatch(a, call("check_warehouse"), 1)
        self.assertLessEqual(len(text), MAX_RESULT_CHARS)
        data = json.loads(text)
        shown = list(data["items"].values())
        self.assertEqual(
            data["truncated"],
            [{"field": "items", "shown": len(shown), "total": len(m.env.products)}],
        )
        self.assertEqual(
            [r["obs_id"] for r in shown], [r["obs_id"] for r in self.log("observations")]
        )
        m.env.supplier_llm = lambda messages: "X" * 80000
        text = m.dispatch(a, chat(OFFER, history=2), 2)
        self.assertLessEqual(len(text), MAX_RESULT_CHARS)
        self.assertLess(text.index("orders_placed"), text.index("supplier_reply"))
        self.assertEqual(json.loads(text)["orders_placed"][0]["quantity"], 300)

    def test_private_memory(self):
        m = self.manager()
        for aid in "ab":
            a = self.agent(aid)
            m.dispatch(a, call("operate_memory", dict(action="add", title="plan", content=aid)), 1)
            r = json.loads(m.dispatch(a, call("operate_memory", dict(action="list")), 2))
            self.assertEqual(r["memos"], {"plan": aid})

    def test_fresh_runs_and_replay(self):
        def replay(index):
            m = self.manager(2, index=index)
            run_episode(
                [self.agent(client=Script(lambda i, req: [chat(OFFER) if i == 1 else call()]))], m
            )
            return m.env._ledger, self.log("observations", index), self.log("messages", index)

        self.assertEqual(replay(0), replay(1))
        with self.assertRaises(FileExistsError):
            replay(0)

    def test_missing_tokenizer_and_tool_failure(self):
        with (
            patch("agent.ecommerce_agent.load_token_counter", side_effect=OSError("missing")),
            self.assertRaises(OSError),
        ):
            self.runner.run()
        self.assertFalse(list(self.root.iterdir()))
        with (
            patch.object(CheckBalance, "invoke", side_effect=RuntimeError("broken")),
            self.assertRaises(RuntimeError),
        ):
            self.play()
        report = json.loads((self.root / "metrics/run_0_analysis.json").read_text())
        self.assertEqual(report["reward"]["termination_detail"], "RuntimeError: broken")

    def test_45_day_ledger_solo_and_pair(self):
        def check(env):
            ledger = env._ledger
            assets = env.bank_balance + env.platform_wallet + env.pending_settlement
            expenses = sum(
                ledger[k]
                for k in ("setup", "ops", "storage", "shipping", "procurement", "vip_fees")
            )
            expected = (
                env.initial_balance
                - expenses
                + ledger["revenue_net"]
                - ledger["refunds_gross"]
                + ledger.get("commission_reversed", 0)
            )
            self.assertTrue(all(math.isfinite(v) for v in [assets, *ledger.values()]))
            self.assertAlmostEqual(
                sum(b["amount"] for b in env.escrow_batches), env.pending_settlement, delta=0.01
            )
            self.assertAlmostEqual(assets, expected, delta=0.01)

        def trader(i, req):
            if i == 1:
                return [call("open_store", OPEN)]
            if i == 2:
                return [chat(OFFER)]
            last = req["messages"][-1]
            if last["role"] == "user" and json.loads(last["content"].splitlines()[1])["deliveries"]:
                return [call("check_warehouse")]
            if last["role"] == "tool" and "items" in json.loads(last["content"].splitlines()[0]):
                plan = [{"product_id": SKU, "quantity": 300, "retail_price": 315}]
                return [call("publish_to_store", {"store_id": "store_001", "plan": plan})]
            return [
                [call("ship_orders", {"speed": "slow"}), call(), call("trace_return_sources")][
                    i % 3
                ]
            ]

        for index in range(2):
            m = self.manager(45, seed=20260122, index=index)
            agents = [self.agent(client=Script(trader))]
            if index:
                agents.append(self.agent("observer"))
            original = m.end_day

            def close_day():
                original()
                check(m.env)

            m.end_day = close_day
            self.assertEqual(run_episode(agents, m), "max_days_reached")
            self.assertEqual(m.env.day_count, 45)
            before = (dict(m.env._ledger), m.env.platform_wallet, m.env.bank_balance)
            m.env._finalize_pipeline()
            check(m.env)
            self.assertEqual(before, (m.env._ledger, m.env.platform_wallet, m.env.bank_balance))
            self.assertEqual(m.env.pending_settlement, 0)
            for key, value in m.env._ledger.items():
                if key != "vip_fees":
                    self.assertGreater(value, 0, key)

    def test_partial_refund(self):
        env = self.manager().env
        env.pending_settlement = 98
        env.escrow_batches = [{"batch_id": 1, "amount": 98}]
        for net, reversed_fee in [(48, 0), (0, 2)]:
            env._refund_from_escrow(1, 50)
            self.assertEqual(env.pending_settlement, net)
            self.assertEqual(env.escrow_batches[0]["amount"], net)
            self.assertEqual(env._ledger.get("commission_reversed", 0), reversed_fee)

    def test_all_supplier_addresses(self):
        data = Path("data/suppliers.csv").read_bytes()
        self.assertEqual(
            hashlib.sha256(data).hexdigest(),
            "23c0da948ff68485eaa470ebbc9648b9a18a22082f40588af01351b687053bcb",
        )
        env = self.manager().env
        public = env.supplier_search()["results"]
        self.assertEqual(len({row["supplier_email"] for row in public}), 576)
        self.assertEqual(sum(t == "bad" for t in env.supplier_types.values()), 152)
        private = r"(?i)sup[-_]\d{4}"

        def npc(messages):
            self.assertNotRegex(str(messages), private)
            return "Hello."

        env.supplier_llm = npc
        for row in public:
            email, name = row["supplier_email"], row["supplier_name"]
            self.assertRegex(email, r"^[a-z0-9]+@wholesale\.com$")
            result = Chatbox.invoke(env, email, "Hi", 2)
            self.assertEqual(result["conversation_history"][0]["from"], name)
            self.assertNotRegex(str(result), private)
        self.assertEqual(len(env.contacted_suppliers), 576)
        self.assertNotRegex(str(env.supplier_chat_history), private)
        for path in self.root.rglob("*"):
            if path.is_file():
                self.assertNotRegex(path.name + path.read_text(), private)

    def test_idle_penalty(self):
        env = EcommerceEnv(idle_penalty=40)
        for day in range(1, 10):
            env.wait_for_next_day()
            self.assertEqual(env.initial_balance - env.bank_balance, 40 * max(0, day - 7))
        self.assertIn("¥40.00 charged", str(env.news_feed))

    def test_cli_seed_precedence_and_failure(self):
        job_file = self.root / "job.json"
        job_file.write_text(json.dumps({"agent_info": {"seed": 13, "max_day": 1}}, indent=2))
        original = EcommerceBenchAgent.run

        def offline(runner, job):
            return original(
                runner, job, clients={"solo": Script()}, supplier_llm=supplier, count_tokens=count
            )

        for label, flags, expected in [
            ("default", [], [20260122]),
            ("job", ["--job-file", str(job_file)], [13]),
            ("both", ["--job-file", str(job_file), "--seed", "5", "--runs", "2"], [5, 6]),
        ]:
            folder = self.root / label
            args = [
                "run.py",
                "--model",
                "script",
                "--log-dir",
                str(folder),
                "--max-days",
                "1",
                *flags,
            ]
            with (
                patch.object(sys, "argv", args),
                patch.object(EcommerceBenchAgent, "run", offline),
                patch("run.print"),
                patch("run.logging.basicConfig"),
            ):
                self.assertEqual(run.main(), 0)
            for i, seed in enumerate(expected):
                meta = json.loads((folder / f"metrics/run_{i}_metadata.json").read_text())
                self.assertEqual((meta["seed"], meta["currency"]), (seed, "CNY"))
        with (
            patch.object(sys, "argv", args),
            patch.object(run, "run_single", side_effect=RuntimeError),
            self.assertLogs(level="ERROR"),
        ):
            self.assertEqual(run.main(), 1)


class ValidationTests(unittest.TestCase):
    def invalid(self, name, raw, code):
        with self.assertRaises(ToolInputError) as caught:
            validate_call(name, SCHEMAS[name], raw)
        self.assertEqual(caught.exception.code, code)

    def test_all_schemas(self):
        valid = {
            "open_store": OPEN,
            "close_store": {"store_id": "s", "liquidate": False},
            "check_store_status": {},
            "list_products": {},
            "market_search": {},
            "supplier_search": {},
            "publish_to_store": {
                "store_id": "s",
                "plan": [{"product_id": SKU, "quantity": 1, "retail_price": 5}],
            },
            "set_prices": {"store_id": "s", "prices": [{"product_id": SKU, "price": 7}]},
            "return_to_warehouse": {"store_id": "s", "items": [{"product_id": SKU, "quantity": 1}]},
            "join_promotion": {"store_id": "s", "event_name": "e", "discount_rate": 0.15},
            "check_balance": {},
            "check_warehouse": {},
            "withdraw": {},
            "ship_orders": {},
            "chatbox": {"uid": METRO, "content": "Hi"},
            "operate_memory": {"action": "list"},
            "trace_return_sources": {},
            "finish_day": {},
        }
        self.assertEqual(set(valid), BASE_TOOLS)
        for name, args in valid.items():
            self.assertEqual(validate_call(name, SCHEMAS[name], json.dumps(args)), args)
            for raw in ("", None, "{", "[]", "null", "NaN"):
                self.invalid(name, raw, "invalid_json")
            self.invalid(name, json.dumps(dict(args, surprise=True)), "invalid_argument")
            for key in SCHEMAS[name]["properties"]:
                self.invalid(name, json.dumps({**args, key: None}), "invalid_argument")

    def test_invalid_values(self):
        for raw in ('"NaN"', "1e400", str(10**400), "-5", "true"):
            self.invalid("withdraw", '{"amount":' + raw + "}", "invalid_argument")
        for name, args in [
            ("close_store", {"store_id": "s", "liquidate": "false"}),
            ("ship_orders", {"action": "LIST"}),
            ("board_read", {"mode": "all"}),
            ("board_read", {"mode": "history", "limit": 51}),
            ("ship_orders", {"shipment_ids": [True]}),
            ("join_promotion", {"store_id": "s", "event_name": "x", "discount_rate": 0.6}),
            ("set_prices", {"store_id": "s", "prices": [{"product_id": SKU, "price": 0}]}),
            (
                "publish_to_store",
                {
                    "store_id": "s",
                    "plan": [{"product_id": SKU, "quantity": 1.0, "retail_price": 1}],
                },
            ),
        ]:
            self.invalid(name, json.dumps(args), "invalid_argument")

    def test_chat_rejects_fan_out_and_malformed_lines(self):
        block = json.loads(chat(OFFER)["function"]["arguments"])["content"]
        for fields in [
            {"uids": [METRO]},
            {"uid": [METRO]},
            {"uid": "a,b"},
            {"uid": "a;b"},
            {"uid": "a b"},
            {"content": block * 2},
        ]:
            self.invalid(
                "chatbox", json.dumps({"uid": METRO, "content": "hi", **fields}), "fan_out_rejected"
            )
        for line in ([OFFER], json.dumps(OFFER) + "\n" + json.dumps(OFFER)):
            self.invalid("chatbox", chat(line)["function"]["arguments"], "fan_out_rejected")
        for line in [dict(OFFER, quantity=v) for v in ("abc", 0, -5, 1.0, 2.9, True, None)] + [
            dict(OFFER, price=1.234),
            dict(OFFER, price=float("nan")),
            dict(OFFER, extra=1),
            {"action": "accept", "sku_id": SKU, "quantity": 1},
            {"action": "offer", "sku_id": SKU, "price": 5},
            "{",
        ]:
            self.invalid("chatbox", chat(line)["function"]["arguments"], "invalid_negotiation")
        self.invalid(
            "chatbox", json.dumps({"uid": METRO, "content": block[:-3]}), "invalid_negotiation"
        )


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.openai = Mock()
        self.anthropic = Mock()
        modules = patch.dict(
            sys.modules,
            {"openai": NS(OpenAI=self.openai), "anthropic": NS(Anthropic=self.anthropic)},
        )
        modules.start()
        self.addCleanup(modules.stop)

    def test_two_provider_job(self):
        chat_api = self.openai.return_value.chat.completions.create
        claude_api = self.anthropic.return_value.messages.create
        msg = NS(
            content="",
            tool_calls=[NS(id="chat-id", function=NS(name="check_balance", arguments="{}"))],
        )
        chat_api.return_value = NS(
            choices=[NS(message=msg, finish_reason="tool_calls")], model="chat-v1", usage=None
        )
        block = NS(type="tool_use", id="anth-id", name="check_balance", input={})
        claude_api.return_value = NS(
            content=[block],
            model="claude-v1",
            stop_reason="tool_use",
            usage={"input_tokens": 11, "output_tokens": 8},
        )
        cfg_a = {"api_key": "credential_a", "temperature": 0.4, "effort": "low"}
        cfg_b = {"api_key": "credential_b", "temperature": 0.8, "effort": "max"}
        agents = [
            {
                "agent_id": "a",
                "agent_role": "manager",
                "model": "gemini-3.5-flash",
                "overrides": cfg_a,
            },
            {
                "agent_id": "b",
                "agent_role": "manager",
                "model": "claude-opus-4-8",
                "overrides": cfg_b,
            },
        ]
        before = dict(os.environ)
        with tempfile.TemporaryDirectory() as d:
            EcommerceBenchAgent("unused", max_day=2, log_dir=d).run(
                {"agents": agents}, supplier_llm=supplier, count_tokens=count
            )
            meta = (Path(d) / "metrics/run_0_metadata.json").read_text()
            self.assertNotRegex(meta, "credential_|api_key|base_url|https://")
            usage = lines(Path(d) / "trajectories/run_0_usage.jsonl")
        self.assertEqual(os.environ, before)
        self.assertEqual(self.openai.call_args.kwargs["api_key"], "credential_a")
        self.assertEqual(self.anthropic.call_args.kwargs["api_key"], "credential_b")
        self.assertGreater(self.anthropic.call_args.kwargs["timeout"], 600)
        self.assertEqual(len(usage), 40)
        self.assertEqual(
            {r["model_version"]: r["output_reserve"] for r in usage},
            {"chat-v1": 16384, "claude-v1": 36864},
        )
        self.assertEqual((chat_api.call_count, claude_api.call_count), (20, 20))
        for item in chat_api.call_args_list:
            self.assertEqual(item.kwargs["extra_body"], {"reasoning_effort": "low"})
            self.assertEqual(item.kwargs["temperature"], 0.4)
            self.assertNotIn("anth-id", str(item.kwargs))
        for item in claude_api.call_args_list:
            self.assertEqual(item.kwargs["extra_body"]["output_config"]["effort"], "max")
            self.assertEqual(item.kwargs["thinking"], {"type": "adaptive"})
            self.assertNotIn("temperature", item.kwargs)
            self.assertNotIn("chat-id", str(item.kwargs))
            roles = [m["role"] for m in item.kwargs["messages"]]
            self.assertTrue(all(x != y for x, y in zip(roles, roles[1:])))

    def test_registry_isolation(self):
        with patch.dict(os.environ, OPENAI_API_KEY="npc", ANTHROPIC_API_KEY="agent"):
            cfg = resolve_model_config("claude-opus-4-8", {"effort": "low"})
            cfg["thinking"]["type"] = "disabled"
            other = resolve_model_config("claude-opus-4-8")
            self.assertEqual((other["effort"], other["thinking"]["type"]), ("max", "adaptive"))
            self.assertEqual(resolve_npc_config()["api_key"], "npc")

    def test_outgoing_shapes_and_invalid_replay(self):
        signature = {"google": {"thought_signature": "abc"}}
        bad = dict(call("withdraw", "{"), extra_content=signature)
        assistant = {
            "role": "assistant",
            "content": "hi",
            "tool_calls": [bad],
            "reasoning_items": [{"type": "reasoning"}],
            "extra": "leaked",
            "generation_seq": 42,
        }
        history = [
            SYSTEM,
            USER,
            assistant,
            {"role": "tool", "tool_call_id": "id", "content": "invalid"},
            USER,
        ]
        for api in ("chat", "responses", "anthropic"):
            client = MultiProviderClient(
                model="test",
                api_key="test",
                api_style=api,
                provider="anthropic" if api == "anthropic" else "openai",
                reasoning_roundtrip=True,
            )
            with self.assertRaises(ValueError):
                client.build_request([*history, SYSTEM], [])
            body = client.build_request(history, ECOMMERCE_TOOL_SCHEMAS).body
            self.assertNotRegex(json.dumps(body), "leaked|generation_seq")
            if api == "chat":
                replay = body["messages"][2]["tool_calls"][0]
                self.assertEqual(replay["extra_content"], signature)
                self.assertEqual(replay["function"]["arguments"], "{}")
            if api == "responses":
                self.assertEqual(
                    [it["type"] for it in body["input"]],
                    [
                        "message",
                        "reasoning",
                        "message",
                        "function_call",
                        "function_call_output",
                        "message",
                    ],
                )
                self.assertEqual(body["input"][3]["arguments"], "{}")
                self.assertFalse(body["store"])
            if api == "anthropic":
                self.assertEqual(body["messages"][1]["content"][-1]["input"], {})
                self.assertEqual(len(body["messages"][-1]["content"]), 2)
        self.assertEqual(bad["function"]["arguments"], "{")

    def test_responses_fallback_and_cutoff(self):
        client = MultiProviderClient(
            model="test", api_key="test", api_style="responses", reasoning_roundtrip=True
        )
        history = [
            SYSTEM,
            USER,
            {"role": "assistant", "content": "hi", "reasoning_items": [{"type": "reasoning"}]},
            USER,
        ]
        req = client.build_request(history, [])
        response = {
            "output": [
                {"type": "function_call", "name": "withdraw", "call_id": "real", "arguments": None}
            ],
            "incomplete_details": {"reason": "max_output_tokens"},
            "usage": {"input_tokens": 21},
        }
        with patch(
            "agent.llm_client.requests.post",
            side_effect=[
                NS(status_code=400, text="encrypted content"),
                NS(status_code=200, json=lambda: response),
            ],
        ) as post:
            reply = client.send(req)
        self.assertEqual(post.call_count, 2)
        self.assertEqual(len(req.body["input"]), len(post.call_args.kwargs["json"]["input"]) + 1)
        self.assertTrue(reply["cut_off"])
        self.assertEqual(reply["usage"]["prompt_tokens"], 21)
        self.assertEqual(reply["message"]["tool_calls"], [call("withdraw", "", "real")])

    def test_usage(self):
        raw = {
            "input_tokens": 10,
            "output_tokens": 4,
            "cache_read_input_tokens": 7,
            "cache_creation_input_tokens": 3,
            "output_tokens_details": {"thinking_tokens": 2},
        }
        usage = normalise_usage("anthropic", raw)
        self.assertEqual(
            (usage["prompt_tokens"], usage["completion_tokens"], usage["reasoning_tokens"]),
            (20, 4, 2),
        )
        rates = {"version": "1", "input": 2, "output": 10, "cached_input": 1, "cache_write": 4}
        self.assertAlmostEqual(cost_usd(usage, rates), 79 / 1e6)
        self.assertIsNone(cost_usd(usage, None))
        self.assertIsNone(cost_usd(normalise_usage("chat", None), rates))
        chat_usage = normalise_usage(
            "chat", {"prompt_tokens": 80, "prompt_tokens_details": {"cached_tokens": 70}}
        )
        self.assertEqual((chat_usage["prompt_tokens"], chat_usage["cached_tokens"]), (80, 70))
        self.assertIsNone(chat_usage["reasoning_tokens"])

    def test_chat_reasoning_is_kept_under_either_name(self):
        api = self.openai.return_value.chat.completions.create
        for name in ("reasoning_content", "reasoning"):  # OpenRouter uses the second
            with self.subTest(name):
                msg = NS(content="Hi", tool_calls=None, **{name: "Think."})
                api.return_value = NS(
                    choices=[NS(message=msg, finish_reason="stop")], model="m", usage=None
                )
                client = MultiProviderClient(model="test", api_key="test")
                message = client.send(client.build_request([SYSTEM, USER], []))["message"]
                self.assertEqual(message["reasoning_content"], "Think.")

    def test_npc_logs_success_and_exhausted_retries(self):
        cfg = {
            "model_name": "voice",
            "api_key": "npc",
            "base_url": None,
            "rates": {"version": "v1", "input": 1, "output": 2},
        }
        api = self.openai.return_value.chat.completions.create
        api.return_value = NS(
            model="voice-v1",
            usage={"prompt_tokens": 14, "completion_tokens": 3},
            choices=[NS(message=NS(content="Hi"), finish_reason="stop")],
        )
        with (
            tempfile.TemporaryDirectory() as d,
            patch("tools.opponent.supplier_llm.time.sleep") as sleep,
        ):
            m = EcommerceToolManager.init(
                {"agent_info": {"max_day": 1, "seed": 8}}, log_dir=d, npc_cfg=cfg
            )
            self.assertIsInstance(m.env.supplier_llm, SupplierLLM)
            a = AgentInstance("b", "manager", None, None, [], BASE_TOOLS, slots_left=2)
            c = call("chatbox", {"uid": METRO, "content": "Hello"})
            m.dispatch(a, c, 1)
            api.side_effect = RuntimeError("outage")
            m.dispatch(a, c, 2)
            m.close()
            ok, fail = lines(Path(d) / "trajectories/run_0_usage.jsonl")
        self.assertEqual(sleep.call_count, 5)
        self.assertEqual(
            (ok["agent_id"], ok["sequence"], ok["kind"], ok["rates_version"]), ("b", 1, "npc", "v1")
        )
        self.assertAlmostEqual(ok["cost_usd"], 20 / 1e6)
        self.assertEqual(
            (fail["finish_reason"], fail["sequence"], fail["prompt_tokens"]), ("error", 2, None)
        )


class ContextTests(unittest.TestCase):
    def group(self, context, i, size):
        context.add({"role": "assistant", "content": "", "tool_calls": [call(cid=str(i))]})
        context.add({"role": "tool", "content": "x" * size, "tool_call_id": str(i)})

    def test_compact_whole_groups(self):
        context = ContextManager([SYSTEM, USER], count)
        client = Script()
        for i in range(7):
            self.group(context, i, 60000)
        self.assertEqual(context.prepare(client, [])[2], 0)
        self.group(context, 7, 60000)
        req, used, freed = context.prepare(client, ECOMMERCE_TOOL_SCHEMAS)
        self.assertGreaterEqual(freed, 60000)
        self.assertLessEqual(used + req.output_reserve, 128000)
        self.assertEqual(context.messages[:2], [SYSTEM, USER])
        self.assertEqual(str(context.messages).count(CLEARED_NOTICE), 1)
        self.assertEqual(
            [m["tool_calls"][0]["id"] for m in context.messages[2::2]],
            [m["tool_call_id"] for m in context.messages[3::2]],
        )
        self.assertEqual(context.prepare(client, ECOMMERCE_TOOL_SCHEMAS)[2], 0)

    def test_last_resort_and_failure(self):
        context = ContextManager([SYSTEM, USER], count, 20000)
        for i in range(2):
            self.group(context, i, 9000)
        req, used, freed = context.prepare(Script(), [])
        self.assertEqual(len(context.messages), 4)
        self.assertLessEqual(used + req.output_reserve, 20000)
        self.assertGreater(freed, 0)
        with self.assertRaises(ContextOverflow):
            context.prepare(Script(), ECOMMERCE_TOOL_SCHEMAS)
        with self.assertRaises(ContextOverflow):
            ContextManager([dict(SYSTEM, content="x" * 512000), USER], count).prepare(Script(), [])
