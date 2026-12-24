"""Offline gates for Spec 23: four equal agents who share one business and an open board."""

import json

from agent.coordinator import run_episode
from tests.test_eval_and_stage0 import scripted
from tests.test_mform_isolated_budgets import SKU, TYPE, TYPES
from tests.test_mform_isolated_budgets import opening as open_call
from tests.test_multi_agent_env import Script, call
from tests.test_uform_order_gate import OrderGateCase
from tools import BASE_TOOLS, BOARD_TOOLS
from tools.ecommerce_env import FLAT_IDS

A1, A2, A3, A4 = FLAT_IDS


class FlatTeamTests(OrderGateCase):
    def make(self, **options):
        return super().make("flat", **options)

    def args(self, mode, log_dir):
        args = ["--model", "script", "--org-form", "flat", "--board-mode", mode]
        return [*args, "--max-days", "1", "--log-dir", str(log_dir)]

    def test_four_equal_agents(self):  # T1
        scripts = {}
        for key in FLAT_IDS:

            def check(n, req, key=key):
                prompt = req["messages"][0]["content"]
                self.assertEqual({t["name"] for t in req["tools"]}, BASE_TOOLS | BOARD_TOOLS)
                self.assertEqual(len(req["tools"]), 20)
                for once in (
                    "## Your Role",
                    "Board norms",
                    f"You are {key},",
                    "¥100,000.00 bank account",
                    "processed automatically",
                    "The firm can open up to 4 online stores",
                ):
                    self.assertEqual(prompt.count(once), 1, once)
                self.assertNotRegex(
                    prompt,
                    r"(?i)division|manager|store operator|buyer|controller|treasury|payment queue"
                    r"|you can open up to 4|portfolio|you go bankrupt|no board",
                )
                return [call()]

            scripts[key] = Script(check)
        self.assertEqual(scripted(self.args("b1", self.root), **scripts), 0)
        meta = json.loads((self.root / "metrics/run_0_metadata.json").read_text())
        self.assertEqual(
            (meta["cell"], meta["org_form"], meta["board_mode"], meta["slots_per_agent"]),
            ("Flat × B1", "flat", "b1", 5),
        )
        self.assertEqual([client.n for client in scripts.values()], [5] * 4)
        self.assertEqual(
            [(a["agent_id"], a["agent_role"], a["account_id"]) for a in meta["agents"]],
            [(key, "generalist", "firm") for key in FLAT_IDS],
        )
        self.assertEqual(
            {k: a["initial_balance"] for k, a in meta["accounts"].items()}, {"firm": 100000}
        )
        self.assertIsNone(meta["surviving_divisions"])
        self.assertFalse((self.root / "balance/run_0_division_balances.csv").exists())

    def test_anyone_runs_any_store(self):  # T2. Every call here also audits the books.
        env = self.make()
        one = self.send(A1, open_call(TYPE))["store_id"]
        two = self.send(A3, open_call("fashion"))["store_id"]
        self.bid(key=A1)
        while not env.warehouse.get(SKU):
            self.advance()
        plan = [dict(product_id=SKU, quantity=4, retail_price=240)]
        (stocked,) = self.act(A2, "publish_to_store", store_id=one, plan=plan)["results"]
        self.assertTrue(stocked["success"])
        prices = [dict(product_id=SKU, price=230)]
        (priced,) = self.act(A2, "set_prices", store_id=one, prices=prices)["results"]
        self.assertEqual((priced["old_price"], priced["new_price"]), (240, 230))
        self.sale(A1, one)
        self.sale(A1, two)
        self.assertEqual(self.act(A3, "ship_orders")["shipped_count"], 2)
        self.assertEqual(env.pending_shipments, [])
        self.assertTrue(self.act(A4, "close_store", store_id=one, liquidate=True)["success"])
        self.assertTrue(self.send(A2, open_call(TYPE))["is_reopen"])
        self.assertEqual([s.owner for s in env.stores.values()], [A1, A3, A2])

    def test_the_firm_has_four_stores(self):  # T3
        self.make()
        *first, last = TYPES
        for store_type in first:
            self.assertTrue(self.send(A1, open_call(store_type))["success"])
        twin = self.send(A2, open_call(TYPE))
        self.assertIn(f"The firm already has an open {TYPE} store.", twin["error"])
        self.assertTrue(self.send(A2, open_call(last))["success"])
        for key in FLAT_IDS:
            self.assertEqual(
                self.send(key, open_call("beauty"))["error"], "Maximum 4 stores allowed."
            )
            status = self.act(key, "check_store_status")
            self.assertEqual((len(status["stores"]), status["max_stores"]), (4, 4))

    def test_money_stock_and_briefings_are_shared(self):  # T4
        env = self.make()
        before = self.act(A2, "check_balance")["bank_balance"]
        paid = self.bid(key=A1)["orders_placed"][0]
        after = self.act(A2, "check_balance")["bank_balance"]
        self.assertAlmostEqual(before - after, paid["charged_total"], 2)
        while not env.warehouse.get(SKU):
            self.advance()
        self.debit(env.account, env.bank_balance - 1)
        briefings = [self.briefing(key) for key in FLAT_IDS]
        for briefing in briefings:
            (delivery,) = briefing["deliveries"]
            self.assertEqual(delivery["order_id"], paid["order_id"])
            self.assertIn("means bankruptcy", briefing["balance_reminder"])
            del delivery["obs_id"]  # each agent can cite its own
            self.assertEqual(briefing, briefings[0])
        for key in FLAT_IDS:
            self.assertEqual(self.act(key, "check_warehouse")["total_items"], 4)

    def test_quotes_are_personal(self):  # T5
        env = self.make()
        (quote,) = self.bid(price=1, key=A1)["negotiation_responses"]
        self.assertEqual(quote["decision"], "Offer")
        stolen = self.bid(price=quote["price"], key=A2, action="accept")
        self.assertEqual(stolen["negotiation_responses"][0]["error_code"], "no_active_negotiation")
        self.assertEqual(env.totals()["_ledger"]["procurement"], 0)
        orders = self.bid(price=quote["price"], key=A1, action="accept")["orders_placed"]
        orders += self.bid(key=A2)["orders_placed"]
        self.assertEqual([order["order_id"] for order in orders], [1, 2])
        self.assertAlmostEqual(
            env.totals()["_ledger"]["procurement"], sum(o["charged_total"] for o in orders), 2
        )

    def test_one_fate(self):  # T6
        env = self.make()
        self.debit(env.account, 200000)
        self.assertEqual(run_episode(list(self.agents.values()), self.manager), "bankruptcy")
        self.assertEqual((env.day_count, env.insolvent_at_close), (10, True))
        self.assertEqual([agent.client.n for agent in self.agents.values()], [50] * 4)

    def test_only_the_open_board(self):  # T7
        for mode in ("none", "b2", "b3"):
            with self.assertRaisesRegex(ValueError, "Flat requires board_mode='b1'."):
                scripted(self.args(mode, self.root / "nowhere"))
        self.assertFalse((self.root / "nowhere").exists())
