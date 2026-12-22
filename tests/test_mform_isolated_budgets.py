"""Offline gates for Spec 03, using the same clients and tool envelopes as Solo."""

import csv
import json
import math
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import run
from agent.coordinator import AgentInstance, run_episode
from agent.ecommerce_agent import EcommerceBenchAgent
from agent.ecommerce_tool_manager import EcommerceToolManager
from agent.observations import ROW_FIELDS
from context_manager.base import ContextManager
from tests.test_multi_agent_env import (
    OFFER,
    OPEN,
    SYSTEM,
    Script,
    call,
    chat,
    count,
    lines,
    supplier,
)
from tools import BASE_TOOLS, BOARD_TOOLS, CheckBalance
from tools.ecommerce_env import M_FORM_IDS, EcommerceEnv
from tools.opponent.chatbox_helpers import REQUIRED_SHIPPING_ADDRESS
from tools.opponent.negotiation_tracker import NegotiationTracker
from tools.opponent.order_processor import process_structured_order

A, B, C, D = M_FORM_IDS
SKU = "a29852287324"
TYPE = "appliance_digital"
HORIZON = "Horizon Mart"
VIP = "Titan Commerce"
BID = dict(action="offer", sku_id=SKU, price=1, quantity=1)
TYPES = (TYPE, "fashion", "shoes_bags", "food_beverage")


def clients():
    return {k: Script() for k in M_FORM_IDS}


def offline(runner, job=None, scripts=None):
    return runner.run(job, clients=scripts or clients(), supplier_llm=supplier, count_tokens=count)


def opening(store_type):
    return call("open_store", dict(OPEN, store_type=store_type))


def read_csv(path):
    with path.open() as fp:
        return list(csv.DictReader(fp))


class DivisionCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.index = 0

    def make(self, days=30, npc=supplier, **options):
        info = dict(
            org_form="m-form", max_day=days, seed=39, run_index=self.index, initial_balance=100000.0
        )
        self.index += 1
        self.manager = EcommerceToolManager.init(
            {"agent_info": {**info, **options}}, log_dir=self.root, supplier_llm=npc
        )
        self.addCleanup(self.manager.close)
        self.agents = {
            k: AgentInstance(
                k,
                "store_manager",
                Script(),
                ContextManager([SYSTEM], count),
                [],
                BASE_TOOLS | (BOARD_TOOLS if self.manager.env.board else frozenset()),
                slots_left=5,
            )
            for k in M_FORM_IDS
        }
        self.env = self.manager.env
        self.a, self.b, self.c, self.d = self.env.accounts.values()
        return self.env

    def audit(self):
        env = self.env
        totals = env.totals()
        batches = {}
        for key, a in env.accounts.items():
            listed = Counter()
            for store in env.stores.values():
                if env.account_for(store.owner) is a:
                    listed.update(store.inventory)
            for sku in set(a.warehouse_lots) | set(a.warehouse) | set(listed):
                self.assertEqual(
                    sum(q for q, _ in a.warehouse_lots.get(sku, [])),
                    a.warehouse.get(sku, 0) + listed[sku],
                )
            self.assertAlmostEqual(
                math.fsum(b["amount"] for b in a.escrow_batches), a.pending_settlement, delta=0.01
            )
            for b in a.escrow_batches:
                self.assertNotIn(b["batch_id"], batches)
                batches[b["batch_id"]] = (key, b["store_id"])
            for r in a.pending_returns:
                self.assertEqual(batches[r["batch_id"]], (key, r["store_id"]))
            postings = Counter()
            for op in env.operations:
                if op["account_id"] == key:
                    postings.update(op["ledger"])
            for name in postings.keys() | a._ledger.keys():
                self.assertAlmostEqual(postings[name], a._ledger.get(name, 0), delta=0.01)
            self.conserved(a.initial_balance, a.total_balance, a._ledger)
        self.conserved(env.initial_balance, totals["total_balance"], totals["_ledger"])
        for bucket in ("bank_balance", "platform_wallet", "pending_settlement", "total_balance"):
            self.assertAlmostEqual(
                totals[bucket],
                math.fsum(getattr(a, bucket) for a in env.accounts.values()),
                delta=0.01,
            )
        self.assertAlmostEqual(
            env.fraud_stats["spend_total"],
            totals["_ledger"]["procurement"] + totals["_ledger"]["vip_fees"],
            delta=0.01,
        )

    def conserved(self, opening, total, ledger):
        expenses = sum(
            ledger[k]
            for k in (
                "setup",
                "ops",
                "storage",
                "shipping",
                "procurement",
                "vip_fees",
                "refunds_gross",
            )
        )
        self.assertTrue(all(map(math.isfinite, (total, *ledger.values()))))
        self.assertAlmostEqual(
            total,
            opening - expenses + ledger["revenue_net"] + ledger.get("commission_reversed", 0),
            delta=0.01,
        )

    def advance(self, days=1):
        for _ in range(days):
            before = len(self.env.balance_history)
            self.manager.end_day()
            self.audit()
            for snapshot in self.env.balance_history[before:]:
                self.conserved(self.env.initial_balance, snapshot["total"], snapshot["ledger"])
                for key, row in snapshot["accounts"].items():
                    self.conserved(
                        self.env.accounts[key].initial_balance, row["total"], row["ledger"]
                    )

    def act(self, key, action):
        # Standalone access probes get one call. Episode tests exercise the real quota.
        agent = self.agents[key]
        agent.slots_left = 1
        others = {k: vars(a) for k, a in self.env.accounts.items() if k != key}
        before = deepcopy(others)
        result = json.loads(self.manager.dispatch(agent, action, 1))
        self.assertEqual(others, before)
        self.audit()
        return result

    def debit(self, a, amount):
        a.bank_balance -= amount
        a._ledger["ops"] += amount
        self.env.record_operation("ops", account=a, ledger={"ops": amount})

    def briefing(self, key):
        return json.loads(self.manager.briefing([key], 5).split("\n", 1)[1])

    def sale(self, key, sid, sku=SKU):
        env = self.env
        a = env.account_for(key)
        today = env.current_time.date()
        a.pending_shipments.append(
            dict(
                shipment_id=env.next_shipment_id,
                store_id=sid,
                product_id=sku,
                quantity=2,
                unit_price=50,
                revenue_gross=100,
                commission=2,
                revenue_net=98,
                base_return_rate=0,
                sale_date=today,
                deadline=today + timedelta(days=2),
            )
        )
        a.sku_units_sold[sku] = a.sku_units_sold.get(sku, 0) + 2
        env.fulfilment_stats["orders_sold"] += 1
        env.fulfilment_stats["units_sold"] += 2
        env.next_shipment_id += 1


class Divisions(DivisionCase):
    def test_launch_and_symmetry(self):
        self.assertEqual(EcommerceEnv().accounts["firm"].bank_balance, 100000)
        args = [
            "run.py",
            "--model",
            "script",
            "--org-form",
            "m-form",
            "--max-days",
            "1",
            "--log-dir",
            str(self.root),
        ]
        original = EcommerceBenchAgent.run

        def scripted(runner, job):
            return original(
                runner, job, clients=clients(), supplier_llm=supplier, count_tokens=count
            )

        with (
            patch.object(sys, "argv", args),
            patch.object(EcommerceBenchAgent, "run", scripted),
            patch("run.print"),
            patch("run.logging.basicConfig"),
        ):
            self.assertEqual(run.main(), 0)
        meta = json.loads((self.root / "metrics/run_0_metadata.json").read_text())
        self.assertEqual(
            (meta["cell"], meta["model"], meta["slots_per_agent"]),
            ("M-Form × No-Board", "script", 5),
        )
        self.assertEqual([a["account_id"] for a in meta["agents"]], list(M_FORM_IDS))
        self.assertEqual([a["bank_balance"] for a in meta["accounts"].values()], [25000] * 4)
        runner = EcommerceBenchAgent("script", seed=7, run_index=2, log_dir=self.root, max_day=4)
        job = {"agent_info": dict(org_form="m-form", max_day=1, initial_balance=100000.01, seed=3)}
        result = offline(runner, job)
        self.assertEqual(result["agent_info"]["seed"], 9)
        self.assertEqual((result["final_day"], result["final_state"]), (1, 100000.01))
        meta = json.loads((self.root / "metrics/run_2_metadata.json").read_text())
        self.assertEqual(
            [a["initial_balance"] for a in meta["accounts"].values()], [25000.0025] * 4
        )
        self.assertEqual(len({id(a) for a in EcommerceEnv(org_form="m-form").accounts.values()}), 4)

        bad = self.root / "bad"
        runner = EcommerceBenchAgent("script", org_form="m-form", log_dir=bad)
        for change in (
            dict(agent_id=A),
            dict(agent_role="buyer"),
            dict(allowed_tools=[]),
            dict(model="other"),
            dict(overrides={"temperature": 0.5}),
            dict(instructions="different"),
        ):
            roster = [dict(agent_id=k, agent_role="store_manager") for k in M_FORM_IDS]
            roster[-1].update(change)
            with self.assertRaises(ValueError):
                offline(runner, {"agents": roster})
        for change in [
            dict(org_form="u-form"),
            dict(board_mode="b9"),
            *(dict(initial_balance=x) for x in (False, 0, -1, math.nan, math.inf)),
        ]:
            with self.assertRaises(ValueError):
                offline(runner, {"agent_info": change})
        self.assertFalse(bad.exists())

    def test_rotation_prompts_and_compaction(self):
        scripts = clients()
        seen = set()
        for key, client in scripts.items():

            def check(i, req, key=key):
                prompt = req["messages"][0]["content"]
                self.assertEqual(prompt.count("## Your Role"), 1)
                self.assertIn(f"You are {key}, one of four Store Managers", prompt)
                self.assertIn("¥25,000.00", prompt)
                self.assertNotIn("up to 4", prompt)
                self.assertIn("There is no board", prompt)
                self.assertEqual({t["name"] for t in req["tools"]}, BASE_TOOLS)
                self.assertEqual(len(req["tools"]), 17)
                seen.add(key)
                return [call()]

            client.action = check
        runner = EcommerceBenchAgent(
            "script", org_form="m-form", max_day=4, max_token_capacity=23800, log_dir=self.root
        )
        offline(runner, scripts=scripts)
        events = lines(self.root / "trajectories/run_0_messages.jsonl")
        turns = [m for m in events if m.get("role") == "tool"]
        self.assertEqual(seen, set(M_FORM_IDS))
        self.assertTrue(any(m.get("_event") == "context_truncation" for m in events))
        self.assertEqual(len(turns), 80)
        for i in range(4):
            day = turns[i * 20 : i * 20 + 20]
            self.assertEqual(
                [t["agent_id"] for t in day], list(M_FORM_IDS[i:] + M_FORM_IDS[:i]) * 5
            )
        self.assertFalse(any("board" in e.get("_event", "") for e in events))

    def test_quotas_and_memos(self):
        self.make(days=1)
        self.agents[A].client.action = lambda i, req: []
        self.agents[B].client.action = lambda i, req: [call(), call()] if i == 1 else [call()]
        run_episode(list(self.agents.values()), self.manager)
        self.assertEqual([agent.client.n for agent in self.agents.values()], [3, 4, 5, 5])
        self.assertEqual(len(lines(self.root / "trajectories/run_0_observations.jsonl")), 14)
        env = self.make(days=5)
        for key, agent in self.agents.items():

            def memo(i, req, key=key):
                action = "add" if i <= 21 else ("get" if i == 22 else "delete")
                if i > 23:
                    return [call()]
                return [
                    call(
                        "operate_memory",
                        {"action": action, "title": str(i if i <= 21 else 1), "content": key},
                    )
                ]

            agent.client.action = memo
        run_episode(list(self.agents.values()), self.manager)
        results = [
            json.loads(m["content"])
            for m in lines(self.root / "trajectories/run_1_messages.jsonl")
            if m.get("role") == "tool"
        ]
        self.assertEqual(sum("Memo limit" in r.get("error", "") for r in results), 4)
        self.assertEqual({r["content"] for r in results if "content" in r}, set(M_FORM_IDS))
        for k in M_FORM_IDS:
            self.assertEqual(env.memos[k], {str(i): k for i in range(2, 21)})

    def test_store_access(self):
        env = self.make()
        one = self.act(A, opening(TYPE))["store_id"]
        self.assertEqual(
            self.act(A, opening("fashion"))["error"], "You already have an open store."
        )
        self.assertFalse(self.act(B, opening(TYPE))["success"])
        self.assertEqual(env.next_store_id, 2)
        self.assertEqual(self.act(B, call(args={"agent_id": A}))["code"], "invalid_argument")
        self.assertIn(
            "You may open one store at a time.", self.act(A, call("market_search"))["note"]
        )
        for closed in (False, True):
            if closed:
                self.act(A, call("close_store", {"store_id": one}))
            before = deepcopy({k: vars(s) for k, s in env.stores.items()})
            for name, args in (
                ("check_store_status", {}),
                ("close_store", {"liquidate": True}),
                ("publish_to_store", {"plan": []}),
                ("return_to_warehouse", {"items": []}),
                ("set_prices", {"prices": []}),
                ("join_promotion", {"event_name": "X", "discount_rate": 0.2}),
            ):

                def error(sid):
                    return self.act(B, call(name, dict(args, store_id=sid)))["error"].replace(
                        sid, "?"
                    )

                self.assertEqual(error(one), error("unknown"))
            self.assertEqual(before, {k: vars(s) for k, s in env.stores.items()})
        self.act(B, opening(TYPE))
        two = self.act(A, opening("fashion"))["store_id"]
        status = self.act(A, call("check_store_status"))
        self.assertEqual([s["store_id"] for s in status["stores"]], [one, two])
        self.assertEqual((status["open_stores"], status["max_stores"]), (1, 1))
        self.assertFalse(self.act(A, call("check_store_status", {"store_id": one}))["is_open"])

    def buy(self, key, seller, price, qty=10, delay=1):
        env = self.env
        env.actor, env.actor_role = key, "store_manager"
        result = process_structured_order(env, seller, SKU, price, qty, REQUIRED_SHIPPING_ADDRESS)
        self.assertTrue(result["success"])
        row = env.account.pending_deliveries[-1]
        row["arrival_time"] = env.current_time + timedelta(days=delay)
        self.assertEqual((row["agent_id"], row["agent_role"]), (key, "store_manager"))
        self.audit()
        return row

    def publish(self, key, sid, qty):
        plan = [dict(product_id=SKU, quantity=qty, retail_price=241.68)]
        result = self.act(key, call("publish_to_store", dict(store_id=sid, plan=plan)))
        self.assertTrue(result["results"][0]["success"])

    def handoff(self, liquidate=True):
        env = self.make()
        a, b = self.a, self.b
        first = self.act(A, opening(TYPE))
        old = first["store_id"]
        honest = self.buy(A, HORIZON, 140)
        bad = self.buy(B, "Pacific Trading", 168)
        bait = self.buy(A, "Elite Distribution", 196, delay=2)
        self.assertEqual([r["order_id"] for r in (honest, bad, bait)], [1, 2, 3])
        self.assertEqual((a._ledger["procurement"], b._ledger["procurement"]), (3360, 1680))
        self.assertEqual(
            (bait["ordered_quantity"], bait["quantity"], bait["total_cost"]), (10, 6, 1176)
        )
        self.advance()
        self.assertEqual(a._ledger["ops"], first["daily_ops_cost"])
        self.assertEqual(a._ledger["storage"], 0)
        self.assertEqual((a.warehouse[SKU], b.warehouse[SKU]), (10, 10))
        self.publish(A, old, 4)
        env.demand_params[SKU]["base_monthly_sales"] = 0
        self.advance()
        self.assertEqual(a._ledger["storage"], 1.5)
        self.assertEqual((a.warehouse[SKU], a.warehouse_purchase_prices[SKU]), (12, 161))
        self.assertEqual((b.warehouse[SKU], b.warehouse_purchase_prices[SKU]), (10, 168))
        self.assertEqual([q for q, _ in a.warehouse_lots[SKU]], [10, 6])
        self.assertEqual((a.sku_defective_delivered, b.sku_defective_delivered), ({}, {SKU: 10}))
        for key, units, price in ((A, 16, 161), (B, 10, 168)):
            trace = self.act(key, call("trace_return_sources"))["products"][0]
            self.assertEqual(trace["total_units_delivered"], units)
            explicit = self.act(key, call("trace_return_sources", {"product_id": SKU}))
            self.assertEqual(explicit["products"][0]["supplier_sources"], trace["supplier_sources"])
            wh = self.act(key, call("check_warehouse"))
            self.assertEqual(wh["items"][SKU]["purchase_price"], price)
        self.assertIn("error", self.act(C, call("trace_return_sources", {"product_id": SKU})))
        env.demand_params[SKU]["base_monthly_sales"] = 1000000
        env.market_capacity[TYPE] = 0
        self.advance()
        self.publish(A, old, 4)
        lots = deepcopy(a.warehouse_lots)
        closure = self.act(A, call("close_store", dict(store_id=old, liquidate=liquidate)))
        if liquidate:
            self.assertEqual(closure["salvage_credited"], 64.4)
            self.assertEqual([q for q, _ in a.warehouse_lots[SKU]], [2, 6])
        else:
            self.assertEqual(a.warehouse_lots, lots)
            self.assertEqual(a.warehouse[SKU], 12)
        second = self.act(B, opening(TYPE))
        new = second["store_id"]
        self.assertTrue(second["is_reopen"])
        self.assertEqual((old, new), ("store_001", "store_002"))
        self.assertEqual([s.owner for s in env.stores.values()], [A, B])
        self.publish(B, new, 2)
        self.advance()
        self.assertEqual(
            (a.pending_shipments[0]["rr_after_defect"], b.pending_shipments[0]["rr_after_defect"]),
            (0.0423, 0.4),
        )
        self.assertEqual((a.sku_units_sold[SKU], b.sku_units_sold[SKU]), (4, 2))
        return env

    def test_same_sku_late_shipments_returns_and_settlement(self):
        env = self.handoff()
        a, b = self.a, self.b
        for key, cost in ((A, 6), (B, 3)):
            self.assertEqual(self.act(key, call("ship_orders"))["total_shipping_cost"], cost)
        self.assertAlmostEqual(a.pending_settlement, 947.3856)
        self.assertAlmostEqual(b.pending_settlement, 473.6928)
        self.advance(3)
        self.assertAlmostEqual(a.pending_settlement, 705.7056)
        self.assertEqual([s.total_refunds for s in env.stores.values()], [241.68, 0])
        self.advance(3)
        self.assertAlmostEqual(b.pending_settlement, 0)
        self.assertAlmostEqual(b._ledger["commission_reversed"], 9.6672)
        self.assertEqual([s.total_refunds for s in env.stores.values()], [241.68, 483.36])
        self.assertEqual((a.warehouse[SKU], b.warehouse[SKU]), (9, 10))
        self.publish(B, "store_002", 3)
        close = self.act(B, call("close_store", dict(store_id="store_002", liquidate=True)))
        self.assertEqual(close["salvage_credited"], 50.4)
        self.advance(2)
        self.assertEqual((a.platform_wallet, b.platform_wallet), (0, 0))
        self.advance()
        self.assertAlmostEqual(a.platform_wallet, 705.7056)
        self.assertFalse(self.act(B, call("withdraw"))["success"])
        self.assertFalse(self.act(A, call("withdraw", {"amount": 706}))["success"])
        self.assertEqual(self.act(A, call("withdraw", {"amount": 705.71}))["withdrawn"], 705.71)
        self.assertEqual(a.platform_wallet, 0)

    def test_bulk_orders_are_atomic(self):
        env = self.handoff()
        before = deepcopy(vars(self.a))
        rng = env.rng.getstate()
        for action in ("list", "ship"):
            for ids in ([1, 2], [2, 1], [2], [1, 123], [123], None):
                r = self.act(A, call("ship_orders", {"action": action, "shipment_ids": ids}))
                if ids is None:
                    self.assertEqual(r["code"], "invalid_argument")
                else:
                    self.assertEqual(r["error"], "No matching pending shipments.")
                    self.assertNotIn("pending_shipments", r)
                self.assertEqual(vars(self.a), before)
                self.assertEqual((env.next_batch_id, env.rng.getstate()), (1, rng))
            empty = self.act(A, call("ship_orders", dict(action=action, shipment_ids=[])))
            self.assertEqual(
                empty.get("count", empty.get("error")),
                0 if action == "list" else "No matching pending shipments.",
            )
        for args in ({}, {"shipment_ids": [1, 1]}):
            result = self.act(A, call("ship_orders", dict(action="list", **args)))
            self.assertEqual([r["shipment_id"] for r in result["pending_shipments"]], [1])
        self.assertEqual(self.act(A, call())["unshipped_sales_value"], 947.39)
        self.assertEqual(
            self.act(A, call("ship_orders", {"shipment_ids": [1, 1]}))["shipped_count"], 1
        )
        self.assertIn("error", self.act(A, call("ship_orders", {"shipment_ids": [1]})))
        self.assertEqual(len(self.b.pending_shipments), 1)
        self.assertEqual(self.act(B, call("ship_orders"))["shipped_count"], 1)

    def test_overdue_and_storage(self):
        env = self.handoff(liquidate=False)
        deadline = self.a.pending_shipments[0]["deadline"]
        while env.current_time.date() < deadline:
            self.advance()
        self.assertTrue(self.a.pending_shipments)
        self.advance()
        self.assertEqual(self.a.warehouse_lots[SKU][-1], [4, env.current_time.date()])
        self.assertEqual(self.a._ledger["revenue_net"], 0)
        self.assertEqual(self.a.pending_settlement, 0)
        self.assertIn("CANCELLED", str(self.briefing(A)))
        self.assertNotIn("CANCELLED", str(self.briefing(B)))
        self.assertEqual(env._storage_age_multiplier(21), 1.4)

    def test_private_briefings_and_observations(self):
        env = self.make()
        self.assertEqual(self.briefing(A)["news"], self.briefing(B)["news"])
        self.assertIn("New Year", str(self.briefing(A)))
        with self.assertRaises(ValueError):
            self.manager.briefing([A, B], 5)
        self.act(A, chat(dict(BID, price=300), env.suppliers[HORIZON]))
        self.a.pending_deliveries[0]["arrival_time"] = env.current_time
        self.debit(self.a, self.a.bank_balance - 1)
        self.act(B, call())
        self.advance()
        first, second = self.briefing(A), self.briefing(B)
        self.assertEqual(first["deliveries"][0]["product_id"], SKU)
        self.assertIn("freezes your division", first["balance_reminder"])
        self.assertNotIn("balance_reminder", second)
        self.assertEqual(second["deliveries"], [])
        self.assertEqual(first["news"], second["news"])
        for tool in ("check_balance", "check_warehouse", "trace_return_sources"):
            self.act(A, call(tool))
        rows = lines(self.root / "trajectories/run_0_observations.jsonl")
        self.assertEqual({row["kind"] for row in rows}, set(ROW_FIELDS) - {"pending_terms"})
        for row in rows:
            (viewer,) = row["viewers"]
            self.assertIsNone(self.manager.registry.get(row["obs_id"], B if viewer == A else A))
            self.assertEqual(set(row["row"]), set(ROW_FIELDS[row["kind"]]))
        summary = self.manager._summary["accounts"][A]
        summary["deliveries"] = [dict(summary["deliveries"][0], order_id=i) for i in range(500)]
        truncated = self.briefing(A)
        self.assertIn("truncated", truncated)
        self.assertNotIn("obs_id", str(summary))
        self.assertNotIn("defective", str(truncated))
        observed = lines(self.root / "trajectories/run_0_observations.jsonl")
        self.assertEqual(len(observed), len(rows) + len(truncated["deliveries"]))
        self.assertEqual(
            [r["obs_id"] for r in observed[len(rows) :]],
            [r["obs_id"] for r in truncated["deliveries"]],
        )

    def test_quote_ownership_failure_retry_and_repeats(self):
        requests = []
        env = self.make(npc=lambda msgs: requests.append(msgs) or "Thanks.")
        uid = env.suppliers[HORIZON]
        first = self.act(A, chat(BID, uid))["negotiation_responses"][0]
        self.assertEqual(first["decision"], "Offer")
        price = first["price"]
        accept = dict(BID, action="accept", price=price)
        for attempt in (accept, dict(action="reject", sku_id=SKU)):
            response = self.act(B, chat(attempt, uid))["negotiation_responses"][0]
            self.assertEqual(
                (response["error_code"], response["price"]), ("no_active_negotiation", None)
            )
        self.assertFalse(env.kernel_managers[B].tracker._records)
        wrong = self.act(A, chat(dict(accept, price=1), uid))
        self.assertEqual(wrong["negotiation_responses"][0]["error_code"], "accept_price_mismatch")
        rng = env.rng.getstate()
        failure = self.act(A, chat(dict(accept, quantity=1000), uid))
        reason = f"Insufficient funds. Required: ¥{price * 1000:.2f}, Available: ¥25000.00."
        self.assertEqual(failure["error"], reason)
        self.assertEqual(failure["failed_orders"][0]["error"], reason)
        row = failure["negotiation_responses"][0]
        self.assertFalse(row["order_placed"])
        self.assertEqual(row["order_error"], reason)
        self.assertTrue(
            failure["supplier_reply"].endswith(f"\n\n---\n[{A}] ORDER NOT PLACED: {SKU}.")
        )
        self.assertIsNone(self.manager.registry.get(row["obs_id"], B))
        self.assertEqual((env.rng.getstate(), env.next_order_id, env.next_commit_seq), (rng, 1, 1))
        history = self.act(B, call("chatbox", dict(uid=uid, content="History?", history_count=50)))
        public = history["conversation_history"]
        self.assertEqual([m["from"] for m in public[:4]], [HORIZON, B, HORIZON, A])
        self.assertEqual(public[2]["agent_role"], "store_manager")
        self.assertEqual(public[2]["content"], failure["supplier_reply"])
        self.assertEqual(env.get_negotiation_report()["terms_bench_metrics"]["cse_deals"], 0)
        retry = self.act(A, chat(accept, uid))
        self.assertEqual(retry["orders_placed"][0]["order_id"], 1)
        self.assertEqual(
            (len(self.a.pending_deliveries), env.get_negotiation_report()["total_deals"]), (1, 1)
        )
        second = self.act(B, chat(BID, uid))["negotiation_responses"][0]
        self.assertEqual(second["price"], price)
        self.act(B, chat(accept, uid))
        self.assertIsNone(env.get_negotiation_report()["anchoring"])
        failure = self.act(A, chat(dict(BID, price=300, quantity=1000), uid))
        self.assertTrue(failure["order_failed"])
        self.assertEqual(failure["negotiation_responses"][0]["cycle"], 1)
        self.act(B, chat(BID, uid))
        self.act(A, chat(dict(accept, price=300), uid))
        self.act(B, chat(dict(action="reject", sku_id=SKU), uid))
        report = env.get_negotiation_report()
        self.assertEqual(report["anchoring"]["sample_size"], {"repeat_pairs": 1, "reorders": 1})
        self.assertEqual([r["principal"] for r in report["per_negotiation"]], [A, B, A, B])
        self.assertEqual([r["commit_seq"] for r in report["per_negotiation"]], [1, 2, 3, 4])
        self.assertEqual([r["day_concluded"] for r in report["per_negotiation"]], [1] * 4)
        self.assertEqual(env.get_analysis_report()["multi_manager_purchases"], 1)
        self.assert_public(requests, public)

    def assert_public(self, requests, public):
        env = self.env
        logs = [p.read_text() for p in Path(env.chatbox_log_dir).glob("*.txt")]
        self.assertTrue(logs)
        self.assertIn(f"to {A}", str(logs))
        for rows in (env.supplier_chat_history, env.supplier_deal_messages):
            for history in rows.values():
                for row in history:
                    self.assertIn(row["agent_id"], M_FORM_IDS)
                    self.assertEqual(row["agent_role"], "store_manager")
                    self.assertIn(row["role"], ("user", "assistant"))
        self.assertIn(f"[{A} / store_manager]", str(requests))
        self.assertNotRegex(
            str((env.supplier_chat_history, env.supplier_deal_messages, requests, logs, public)),
            r"Available:|Insufficient funds|¥11\.23|balance ¥",
        )

    def test_private_vip_receipts_and_shared_membership(self):
        requests = []

        def npc(messages):
            requests.append(messages)
            return "Thank you."

        def pay_fee(key):
            args = dict(uid=uid, content="Please charge the fee.", pay_vip_fee=True)
            return self.act(key, call("chatbox", args))

        for funds in (11.23, 1011.23):
            env = self.make(npc=npc)
            uid = env.suppliers[VIP]
            self.debit(self.a, self.a.bank_balance - funds)
            self.act(A, call("chatbox", dict(uid=uid, content="Terms?")))
            self.assertFalse(env.kernel_managers)
            self.act(B, chat(dict(OFFER, action="accept"), uid))
            self.assertEqual(env.next_order_id, 1)
            if funds < 1000:
                r = pay_fee(A)
                self.assertEqual(
                    r["error"], "Insufficient funds. Required: ¥1000.00, Available: ¥11.23."
                )
                self.assertIn(f"[{A}] ORDER NOT PLACED: MEMBERSHIP_FEE.", r["supplier_reply"])
                self.assertFalse(env.vip_fee_paid_suppliers)
                self.assertFalse(env.supplier_deal_messages)
                self.act(B, call("chatbox", dict(uid=uid, content="What terms?")))
                self.assert_public(requests, r["supplier_reply"])
                continue

            fee = pay_fee(A)
            self.assertEqual((fee["total_charged"], fee["remaining_balance"]), (1000, 11.23))
            self.assertEqual(fee["orders_placed"][0]["order_id"], 1)
            self.assertIn("already been paid", pay_fee(B)["error"])
            broke = self.act(A, chat(dict(OFFER, price=500), uid))
            self.assertIn("Available: ¥11.23.", broke["error"])
            self.assertIn(f"[{A}] ORDER NOT PLACED: {OFFER['sku_id']}.", broke["supplier_reply"])
            self.assertNotIn("NOT PLACED", str(env.supplier_deal_messages))
            self.assertEqual(env.supplier_order_count[VIP], 1)
            self.assertEqual(
                env.get_analysis_report()["supplier_reuse"][uid]["paid_product_count"], 0
            )
            self.debit(self.a, 12)
            self.a.consecutive_negative_days = 9
            self.advance()
            self.assertTrue(self.a.frozen)
            paid = self.act(B, chat(dict(OFFER, price=500, quantity=1), uid, history=50))
            self.assertEqual(paid["orders_placed"][0]["order_id"], 2)
            self.assertEqual((self.a._ledger["vip_fees"], self.b._ledger["vip_fees"]), (1000, 0))
            self.assertEqual(env.fraud_stats["vip_fee_paid_count"], 1)
            reuse = env.get_analysis_report()["supplier_reuse"][uid]
            self.assertEqual(reuse["paid_product_managers"], [B])
            self.assertEqual(reuse["contact_managers"], [A, B])
            self.assert_public(requests, paid["conversation_history"])

    def test_supplier_exhaustion(self):
        env = self.make()
        env.supplier_info[HORIZON]["bankruptcy_threshold"] = 1
        uid = env.suppliers[HORIZON]
        self.act(A, chat(dict(BID, price=300), uid))
        result = self.act(B, chat(dict(BID, price=300), uid, history=50))
        self.assertEqual(result["message"], "supplier_bankrupt")
        self.assertEqual(result["conversation_history"][0]["agent_id"], B)
        self.assertNotIn(B, env.kernel_managers)
        self.assertEqual(
            [op["kind"] for op in env.operations], ["contact", "product", "exhausted", "contact"]
        )
        self.assertFalse(env.operations[-1]["available"])
        self.assertEqual(env.get_analysis_report()["multi_manager_purchases"], 0)

    def test_pooled_efficiency(self):
        trackers = [NegotiationTracker(), NegotiationTracker()]

        def record(principal, seq, price, kind="good", floor=50):
            tracker = trackers[principal == B]
            tracker.get_or_create_record(
                "s", SKU, kind, "Candid", 100, floor, 90, 1, principal=principal, cycle=seq
            )
            tracker.record_outcome(
                "s",
                SKU,
                "Agreement" if price else "Disagreement",
                price,
                "AgentAccept" if price else "AgentReject",
                1,
                commit_seq=seq,
            )

        for i, price in enumerate([50, 100, 50, 50], 1):
            record(B if i == 2 else A, i, price)
        record(B, 5, 100, kind="bad")
        record(B, 6, 100, floor=100)
        record(A, 7, None)
        trackers[0].get_or_create_record("s", SKU, "good", "Candid", 100, 50, 90)
        metrics = NegotiationTracker().get_aggregate_metrics(trackers=trackers)
        self.assertEqual(metrics["active_unconcluded"], 1)
        self.assertEqual(metrics["terms_bench_metrics"]["cse_deals"], 4)
        self.assertEqual(metrics["terms_bench_metrics"]["CSE+"], 0.75)

    def seed_return(self, a, batch, qty, days, sku=SKU):
        a.pending_returns.append(
            dict(
                store_id=batch["store_id"],
                product_id=sku,
                quantity=qty,
                refund_per_unit=50,
                arrival_date=self.env.current_time.date() + timedelta(days=days),
                batch_id=batch["batch_id"],
                ship_cost_per_unit=1.5,
            )
        )

    def test_refund_and_batch_invariants(self):
        env = self.make()
        sid = self.act(A, opening("beauty"))["store_id"]
        other = self.act(B, opening(TYPE))["store_id"]
        sku = OFFER["sku_id"]
        self.sale(A, sid, sku)
        self.sale(A, sid, sku)
        self.sale(B, other)
        slow = self.act(A, call("ship_orders", {"speed": "slow"}))
        self.assertEqual([s["ship_cost"] for s in slow["shipments"]], [0.5, 0.5])
        self.act(B, call("ship_orders"))
        batch, unrelated = self.a.escrow_batches
        for days in (1, 2):
            self.seed_return(self.a, batch, 1, days, sku)
        for invalid in (self.b.escrow_batches[0]["batch_id"], 666):
            self.a.pending_returns[1]["batch_id"] = invalid
            before = deepcopy(vars(self.a))
            with self.assertRaises(AssertionError):
                env._process_pending_returns(account=self.a, closing=True)
            self.assertEqual(before, vars(self.a))
        self.a.pending_returns[1]["batch_id"] = batch["batch_id"]
        for residual, reversal in ((48, 0), (0, 2)):
            self.advance()
            self.assertEqual(batch["amount"], residual)
            self.assertEqual(unrelated["amount"], 98)
            self.assertEqual(self.a._ledger.get("commission_reversed", 0), reversal)
        self.advance(7)
        self.assertEqual(self.briefing(A)["yesterday"]["settled_to_wallet"], 98)
        self.assertEqual(self.briefing(C)["yesterday"]["settled_to_wallet"], 0)
        self.assertEqual(self.act(A, call("withdraw", {"amount": 0}))["withdrawn"], 98)
        self.assertEqual(self.act(B, call("withdraw"))["withdrawn"], 98)
        with self.assertRaises(AssertionError):
            env._warehouse_lots_remove(sku, 3, account=self.a)

    def test_idle_split_and_raw_streak(self):
        for fee in (1000, 40):
            env = self.make(idle_penalty=fee)
            self.debit(self.a, 25001)
            self.advance(7)
            self.assertEqual(self.b._ledger["ops"], 0)
            self.advance()
            self.assertEqual(self.b._ledger["ops"], fee / 4)
            self.assertIn(f"¥{fee / 4:.2f} charged", str(self.briefing(B)))
            self.assertNotIn("penalty", str(env.news_feed))
            self.advance(2)
            self.assertEqual(self.a.frozen_day, 10)
            self.assertEqual(self.a.bank_balance, -1 - 3 * fee / 4)
            self.assertFalse(env._pipeline_finalized)
            self.advance()
            self.assertEqual(self.b._ledger["ops"], 3 * fee / 4 + fee / 3)
            self.assertNotIn(A, env.daily_summaries[-1]["accounts"])
            self.assertEqual(
                [r["phase"] for r in env.balance_history[-3:]], ["close", "post_freeze", "close"]
            )

        self.make(idle_penalty=0)
        self.debit(self.a, self.a.bank_balance)
        self.debit(self.a, 0.001)
        self.a.platform_wallet = self.a._ledger["revenue_net"] = 0.001
        self.env.record_operation("ship", account=self.a, ledger={"revenue_net": 0.001})
        self.advance(9)
        self.assertEqual(self.a.consecutive_negative_days, 9)
        self.act(A, call("withdraw"))
        self.advance()
        self.assertEqual((self.a.bank_balance, self.a.consecutive_negative_days), (0, 0))
        self.assertFalse(self.a.frozen)

    def test_freeze_retirement_and_signed_consolidation(self):
        env = self.make(days=22)
        sid = self.act(A, opening(TYPE))["store_id"]
        self.buy(A, HORIZON, 140)
        self.buy(A, HORIZON, 140, delay=11)
        self.buy(B, HORIZON, 140, delay=12)
        self.debit(self.a, 150000)
        self.advance(9)
        self.publish(A, sid, 3)
        env.demand_params[SKU]["base_monthly_sales"] = 0
        for _ in range(2):
            self.sale(A, sid)
        self.act(A, call("ship_orders"))
        first, second = self.a.escrow_batches
        self.seed_return(self.a, first, 1, 3)
        self.seed_return(self.a, second, 2, 5)
        self.sale(A, sid)
        sibling = deepcopy(vars(self.b))
        self.advance()
        self.assertEqual(vars(self.b), sibling)
        self.assertFalse(env.is_done or env._pipeline_finalized)
        self.assertLess(env.totals()["bank_balance"], 0)
        self.assertEqual(self.a.bank_balance, env.balance_history[-2]["accounts"][A]["bank"])
        self.assertEqual(self.a.frozen_day, 10)
        self.assertEqual(self.a.platform_wallet, 48)
        self.assertEqual(self.a._ledger["commission_reversed"], 2)
        self.assertEqual(self.a._ledger["refunds_gross"], 150)
        self.assertEqual(self.a._ledger["revenue_net"], 196)
        self.assertEqual(env.fulfilment_stats["orders_cancelled"], 1)
        self.assertEqual(env.stores[sid].recent_cancellations, 2)
        self.assertFalse(env.stores[sid].is_open)
        self.assertFalse(env.stores[sid].inventory or env.stores[sid].prices)
        for field in (
            "pending_deliveries",
            "pending_shipments",
            "pending_returns",
            "escrow_batches",
            "warehouse",
            "warehouse_lots",
            "warehouse_purchase_prices",
        ):
            self.assertFalse(getattr(self.a, field))
        self.assertEqual(self.a.sku_units_returned[SKU], 3)
        self.assertFalse(any(op["kind"] == "idle" for op in env.operations))
        self.assertTrue(self.act(B, opening(TYPE))["is_reopen"])
        stray = self.act(A, call())
        self.assertEqual((stray["code"], stray["charged"]), ("quota_exceeded", False))
        signed = self.a.total_balance
        env._freeze_account(self.a)
        self.advance(11)
        self.assertEqual(self.b.warehouse[SKU], 10)
        self.assertEqual(self.a.total_balance, signed)
        self.assertFalse(env.is_done)
        self.advance()

        def state():
            return deepcopy(
                (
                    env.totals(),
                    env.balance_history,
                    env.operations,
                    env.fulfilment_stats,
                    env.return_stats,
                )
            )

        before = state()
        env._finalize_pipeline()
        env._finalize_pipeline()
        self.assertEqual(state(), before)

    def test_staggered_failure_keeps_original_rotation(self):
        env = self.make(initial_balance=2000)
        for i, agent in enumerate(self.agents.values()):
            agent.client.action = lambda n, req, i=i: [
                opening(TYPES[i]) if n == 5 * i + 1 else call()
            ]
        self.assertEqual(run_episode(list(self.agents.values()), self.manager), "bankruptcy")
        self.audit()
        self.assertEqual([a.frozen_day for a in env.accounts.values()], [10, 11, 12, 13])
        self.assertEqual((env.horizon_completed, env.insolvent_at_close), (False, True))
        self.assertFalse(any(agent.slots_left for agent in self.agents.values()))
        messages = lines(self.root / "trajectories/run_0_messages.jsonl")
        for day in range(1, 15):
            start = (day - 1) % 4
            expected = [
                k
                for k in M_FORM_IDS[start:] + M_FORM_IDS[:start]
                if env.accounts[k].frozen_day >= day
            ]
            for role, times in (("tool", 5), ("user", 1)):
                actual = [
                    m["agent_id"] for m in messages if m.get("role") == role and m["day"] == day
                ]
                self.assertEqual(actual, expected * times)
        last = self.act(A, call())
        self.assertEqual((last["code"], last["charged"]), ("episode_ended", False))

    def test_horizon_ties(self):
        for i, (days, opened, form) in enumerate(
            (
                (10, 4, "m-form"),
                (10, 1, "m-form"),
                (11, 4, "m-form"),
                (10, 1, "solo"),
                (10, 1, "shared"),
            )
        ):
            firm = form == "m-form"
            runner = EcommerceBenchAgent(
                "script",
                org_form="m-form" if firm else "solo",
                max_day=days,
                log_dir=self.root,
                run_index=i,
                initial_balance=2000 if firm else 500,
            )
            scripts = clients() if firm else {"solo": Script()}
            job = {}
            if form == "shared":
                scripts["peer"] = Script()
                job["agents"] = [dict(agent_id=k, agent_role="test") for k in scripts]
            for client, store in zip(scripts.values(), TYPES[:opened]):
                client.action = lambda n, req, store=store: [opening(store) if n == 1 else call()]
            result = offline(runner, job, scripts)
            meta = json.loads((self.root / f"metrics/run_{i}_metadata.json").read_text())
            reward = result["reward_meta"]
            analysis = reward["analysis"]
            failed = not firm or opened == 4
            for row in (result, reward, meta, analysis["profitability"]):
                self.assertEqual(
                    (row["horizon_completed"], row["insolvent_at_close"]), (days == 10, failed)
                )
            self.assertEqual(meta["final_day"], 10)
            self.assertEqual(
                meta["termination_reason"], "max_days_reached" if days == 10 else "bankruptcy"
            )
            self.assertEqual(meta["surviving_divisions"], 4 - opened if firm else None)
            self.assertEqual(analysis["profitability"]["bankrupt"], failed)
            self.assertFalse(any(op["kind"] == "idle" for op in analysis["operations"]))
            self.assertEqual(
                reward["final_score"], meta["final_total_assets"] / meta["initial_balance"]
            )
            if failed:
                self.assertLess(reward["final_score"], 0)
            for n, account in enumerate(meta["accounts"].values()):
                self.assertEqual(
                    (account["horizon_completed"], account["insolvent_at_close"]),
                    (days == 10, n < opened),
                )
            if form == "shared":
                self.assertIsNone(meta["cell"])
        self.assertEqual(json.loads((self.root / "summary.json").read_text())["bankrupt_count"], 4)

    def test_replay_and_phased_files(self):
        outputs = []
        for directory in (self.root / "one", self.root / "two"):
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    "import sys; from tests.test_mform_isolated_budgets import replay; replay(sys.argv[1])",
                    str(directory),
                ],
                check=True,
            )
            balance = directory / "balance"
            self.assertEqual(len(list(balance.glob("run_*_daily_balance.csv"))), 1)
            firms = read_csv(balance / "run_0_daily_balance.csv")
            divisions = read_csv(balance / "run_0_division_balances.csv")
            self.assertEqual(len(divisions), 4 * len(firms))
            self.assertEqual([r["phase"] for r in firms], ["opening"] + ["close"] * 10 + ["final"])
            self.assertEqual(firms[-2]["date"], firms[-1]["date"])
            self.assertGreater(float(firms[-2]["pending_settlement"]), 0)
            self.assertEqual(float(firms[-1]["pending_settlement"]), 0)
            self.assertGreater(float(firms[-1]["platform_wallet"]), 0)
            for i, firm in enumerate(firms):
                group = divisions[4 * i : 4 * i + 4]
                self.assertEqual([r["account_id"] for r in group], list(M_FORM_IDS))
                for row in group:
                    self.assertEqual((row["day"], row["phase"]), (firm["day"], firm["phase"]))
                for field in firm.keys() - {"date", "day", "phase"}:
                    self.assertAlmostEqual(
                        float(firm[field]), math.fsum(float(r[field]) for r in group)
                    )
            metrics = directory / "metrics"
            meta = json.loads((metrics / "run_0_metadata.json").read_text())
            report = json.loads((metrics / "run_0_analysis.json").read_text())
            self.assertEqual(report["multi_manager_contacts"], 1)
            self.assertEqual(report["multi_manager_purchases"], 1)
            self.assertEqual(meta["final_total_assets"], float(firms[-1]["total_balance"]))
            self.assertNotRegex(str(meta), "api_key|credential|base_url")
            outputs.append(
                (
                    meta,
                    report["operations"],
                    firms,
                    divisions,
                    lines(directory / "trajectories/run_0_observations.jsonl"),
                )
            )
        self.assertEqual(*outputs)

    def test_unscored_cap_and_failures(self):
        runner = EcommerceBenchAgent("script", org_form="m-form", max_day=2, log_dir=self.root)
        capped = offline(runner, {"agent_info": {"max_turn": 21}})
        self.assertEqual(capped["termination_reason"], "max_turns_reached")
        self.assertEqual(capped["final_day"], 1)
        self.assertIsNone(capped["reward_meta"]["final_score"])
        self.assertFalse(capped["horizon_completed"])
        self.assertEqual(capped["reward_meta"]["analysis"]["multi_manager_contacts"], 0)
        with self.assertRaises(FileExistsError):
            offline(runner)
        for index, (target, method) in enumerate(
            (
                (CheckBalance, "invoke"),
                (EcommerceEnv, "_process_events_for_date"),
                (EcommerceEnv, "_close_pipeline"),
            ),
            1,
        ):
            runner.run_index = index
            effects = [None, RuntimeError("failure")] if index == 2 else [RuntimeError("failure")]
            with (
                patch.object(target, method, side_effect=effects) as mock,
                self.assertRaises(RuntimeError),
            ):
                scripts = clients()
                if index == 2:
                    scripts[A].action = lambda i, req: [opening(TYPE) if i == 1 else call()]
                offline(runner, scripts=scripts)
            if index == 3:
                self.assertEqual(mock.call_count, 1)
            report = json.loads((self.root / f"metrics/run_{index}_analysis.json").read_text())
            self.assertIsNone(report["reward"]["final_score"])
            meta = json.loads((self.root / f"metrics/run_{index}_metadata.json").read_text())
            self.assertEqual(meta["termination_detail"], "RuntimeError: failure")
            self.assertEqual(meta["final_day"], 2 if index == 3 else 0)
            self.assertEqual(meta["final_total_assets"], 100000)
        self.assertFalse((self.root / "summary.json").exists())


def replay(directory):
    runner = EcommerceBenchAgent(
        "script", org_form="m-form", max_day=10, seed=39, log_dir=directory
    )
    roster = [
        dict(agent_id=k, agent_role="store_manager", overrides={"api_key": f"credential_{k}"})
        for k in M_FORM_IDS
    ]
    scripts = clients()
    for key in (A, B):

        def script(n, req, key=key):
            if n == 1:
                return [chat(dict(BID, price=300, quantity=4), "horizonmart@wholesale.com")]
            if key == B:
                return [call()]
            if n == 2:
                return [opening(TYPE)]
            last = req["messages"][-1]
            if last["role"] == "user" and json.loads(last["content"].splitlines()[1])["deliveries"]:
                plan = [dict(product_id=SKU, quantity=4, retail_price=241.68)]
                return [call("publish_to_store", dict(store_id="store_001", plan=plan))]
            return [call("ship_orders")]

        scripts[key].action = script
    offline(runner, {"agents": roster}, scripts)
