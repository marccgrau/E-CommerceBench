"""Offline gates for Spec 24: an M-Form, whose head office moves cash and store slots."""

import json
import random
from copy import deepcopy

from evaluation.metrics import load_and_validate_run
from tests.test_eval_and_stage0 import scripted
from tests.test_mform_isolated_budgets import SKU, TYPE, TYPES, A, B, C, D
from tests.test_mform_isolated_budgets import opening as open_call
from tests.test_multi_agent_env import Script, call, lines
from tests.test_uform_order_gate import OrderGateCase
from tools import BASE_TOOLS, BOARD_TOOLS, HEAD_OFFICE_TOOLS
from tools.ecommerce_env import HEAD_OFFICE, M_FORM_IDS

TEAM = (HEAD_OFFICE, *M_FORM_IDS)


class HeadOfficeTests(OrderGateCase):
    def make(self, **options):
        return super().make("m-form", **options)

    def args(self, mode, log_dir, days=1, *more):
        args = ["--model", "script", "--org-form", "m-form", "--board-mode", mode]
        return [*args, "--max-days", str(days), "--log-dir", str(log_dir), *more]

    def cash(self, source, target, amount, key=HEAD_OFFICE):
        args = dict(from_account=source, to_account=target, amount=amount)
        return self.act(key, "move_cash", **args)

    def slot(self, source, target):
        return self.act(HEAD_OFFICE, "move_slot", from_account=source, to_account=target)

    def slots(self):
        slots = [a.slots for a in self.env.accounts.values()]
        self.assertEqual(sum(slots), 4)
        return slots

    def test_five_agents(self):  # T3
        scripts = {}
        for key in TEAM:

            def check(n, req, key=key):
                prompt = req["messages"][0]["content"]
                office = key == HEAD_OFFICE
                own = HEAD_OFFICE_TOOLS | BOARD_TOOLS | {"operate_memory", "finish_day"}
                names = own if office else BASE_TOOLS | BOARD_TOOLS
                self.assertEqual({t["name"] for t in req["tools"]}, names)
                self.assertEqual(len(req["tools"]), 6 if office else 20)
                for once in (
                    "## Your Role",
                    "Board norms",
                    f"You are {key}, " + ("the head office" if office else "one of four"),
                    "You have four calls per day",
                    "count against your daily calls",
                    "You share an open-prose team board",
                    "**Bank Account**: Starts at ¥25,000.00",
                    "starts at ¥0" if office else "Your division starts with ¥25,000.00",
                    "The run ends if all four" if office else "Closing a store frees its type",
                    "split one ¥1,000.00 daily fee",
                ):
                    self.assertEqual(prompt.count(once), 1, once)
                self.assertNotRegex(
                    prompt, r"five calls|5 calls|one store at a time|no board|{agent"
                )
                return [call("board_read")]

            scripts[key] = Script(check)
        self.assertEqual(scripted(self.args("b1", self.root), **scripts), 0)
        meta = json.loads((self.root / "metrics/run_0_metadata.json").read_text())
        self.assertEqual(
            (meta["cell"], meta["org_form"], meta["slots_per_agent"], meta["surviving_divisions"]),
            ("M-Form × B1", "m-form", 4, 4),
        )
        roles = ["head_office", *["store_manager"] * 4]
        self.assertEqual(
            [(a["agent_id"], a["agent_role"], a["account_id"]) for a in meta["agents"]],
            list(zip(TEAM, roles, TEAM)),
        )
        self.assertEqual(
            {k: a["initial_balance"] for k, a in meta["accounts"].items()},
            {HEAD_OFFICE: 0, **dict.fromkeys(M_FORM_IDS, 25000)},
        )
        messages = lines(self.root / "trajectories/run_0_messages.jsonl")
        turns = [m["agent_id"] for m in messages if m.get("role") == "tool"]
        self.assertEqual(turns, [*TEAM] * 4)

    def test_only_the_open_board(self):  # T3
        for mode in ("none", "b2", "b3"):
            with self.assertRaisesRegex(ValueError, "M-Form requires board_mode='b1'."):
                scripted(self.args(mode, self.root / "nowhere"))
        self.assertFalse((self.root / "nowhere").exists())

    def test_cash_moves_through_the_reserve(self):  # T4. Every call here also audits the books.
        env = self.make()
        self.debit(env.accounts[A], 0.004)  # ¥24,999.996 is shown as ¥25,000.00
        shown = self.act(A, "check_balance")["bank_balance"]
        before = env.totals()["total_balance"]
        moved = self.cash(A, HEAD_OFFICE, shown)
        self.assertEqual(moved["bank_balances"], {A: 0, HEAD_OFFICE: 25000})
        self.assertEqual(env.accounts[A].bank_balance, 0)
        moved = self.cash(HEAD_OFFICE, B, 10000.25)
        self.assertEqual(moved["bank_balances"], {HEAD_OFFICE: 14999.75, B: 35000.25})
        self.assertAlmostEqual(env.totals()["total_balance"], before, 9)
        ops = [op for op in env.operations if op["kind"] == "transfer"]
        self.assertEqual(
            [(op["account_id"], *op["ledger"]) for op in ops],
            [
                (A, "transfer_out"),
                (HEAD_OFFICE, "transfer_in"),
                (HEAD_OFFICE, "transfer_out"),
                (B, "transfer_in"),
            ],
        )
        for op in ops:
            by = (op["agent_id"], op["agent_role"], op["day"])
            self.assertEqual(by, (HEAD_OFFICE, "head_office", 1))

    def test_refused_moves_change_nothing(self):  # T5
        env = self.make()
        env._freeze_account(env.accounts[D])
        self.debit(env.accounts[C], 25000.001)

        def state():
            return deepcopy([vars(a) for a in env.accounts.values()]), len(env.operations)

        before = state()
        for source, target, amount, why in (
            (A, A, 5, "must be different"),
            (A, B, 0, "more than 0"),
            (A, B, 25000.01, "manager_1 has ¥25000.00 in its bank"),
            (HEAD_OFFICE, A, 0.004, "head_office has ¥0.00 in its bank"),
            (C, A, 0.003, "manager_3 has ¥-0.00 in its bank"),
            (D, A, 5, "manager_4 has shut down"),
            (A, D, 5, "manager_4 has shut down"),
        ):
            with self.subTest(why):
                self.assertIn(why, self.cash(source, target, amount)["error"])
        self.assertIn("must be different", self.slot(A, A)["error"])
        for amount in (-5, "5", None):
            self.assertEqual(self.cash(A, B, amount)["code"], "invalid_argument")
        self.assertEqual(self.cash("firm", B, 5)["code"], "invalid_argument")
        self.assertEqual(self.cash(B, A, 5, key=A)["code"], "tool_not_allowed")
        self.assertEqual(state(), before)

    def test_a_division_above_its_limit_keeps_its_store(self):  # T6
        env = self.make()
        one = self.send(A, open_call(TYPE))["store_id"]
        for key, store_type in zip((B, C, D), TYPES[1:]):
            self.send(key, open_call(store_type))
        self.bid(key=A)
        while not env.accounts[A].warehouse.get(SKU):
            self.advance()
        plan = [dict(product_id=SKU, quantity=4, retail_price=200)]
        self.act(A, "publish_to_store", store_id=one, plan=plan)
        moved = self.slot(A, B)
        self.assertEqual(moved["store_slots"], {A: 0, B: 2})
        self.assertIn("They stay open until its manager closes them", moved["note"])
        self.assertTrue(env.stores[one].is_open)
        self.advance(5)
        self.assertGreater(env.fulfilment_stats["units_sold"], 0)
        self.assertIn("up to 2 stores", self.act(B, "market_search")["note"])
        second = open_call("beauty")
        self.assertEqual(self.send(B, second)["error"], "Maximum 4 stores allowed.")
        self.assertTrue(self.act(A, "close_store", store_id=one)["success"])
        self.assertEqual(
            self.send(A, open_call(TYPE))["error"],
            "Your division has 0 store slots and 0 open stores.",
        )
        self.assertTrue(self.send(B, second)["success"])
        self.assertEqual(
            self.send(B, open_call(TYPE))["error"],
            "Your division has 2 store slots and 2 open stores.",
        )
        self.assertEqual(self.slots(), [0, 0, 2, 1, 1])

    def test_there_are_always_four_slots(self):  # T7
        env = self.make()
        self.assertEqual(self.slots(), [0, 1, 1, 1, 1])
        self.assertEqual(self.slot(A, HEAD_OFFICE)["store_slots"], {A: 0, HEAD_OFFICE: 1})
        self.assertIn("0 store slots", self.send(A, open_call(TYPE))["error"])
        self.assertIn("manager_1 has no store slot", self.slot(A, B)["error"])
        env._freeze_account(env.accounts[D])
        self.assertNotIn("note", self.slot(D, C))
        self.assertIn("manager_4 has shut down", self.slot(C, D)["error"])
        self.assertEqual(self.slots(), [1, 0, 1, 2, 0])

    def test_the_report_and_the_notices(self):  # T8
        env = self.make(days=40)
        first = self.briefing(HEAD_OFFICE)
        fresh = dict(
            **dict(bank_balance=25000, platform_wallet=0, pending_settlement=0, stock_at_cost=0),
            **dict(on_order_at_cost=0, result_to_date=0, result_last_30_days=0),
            **dict(store_slots=1, open_stores=[], negative_days=0),
        )
        self.assertEqual(
            {k: first[k] for k in list(first)[5:]},
            dict(reserve=0, store_slots=0, divisions=dict.fromkeys(M_FORM_IDS, fresh)),
        )
        self.assertEqual(first["news"], self.briefing(A)["news"])
        self.assertEqual(
            (self.briefing(A)["store_slots"], self.briefing(A)["head_office_moves"]), (1, [])
        )

        daily = self.send(B, open_call(TYPE))["daily_ops_cost"]
        paid = self.bid(key=C)["orders_placed"][0]["charged_total"]
        self.advance()
        shop = dict(fresh, open_stores=[TYPE])
        for day, moved in ((1, 0), (2, 5000)):  # a move is neither a profit nor a loss
            report = self.briefing(HEAD_OFFICE)
            lost = -500 - day * daily
            self.assertEqual(
                {k: report["divisions"][k] for k in (A, B)},
                {
                    A: dict(fresh, bank_balance=25000 - moved),
                    B: dict(
                        shop,
                        bank_balance=25000 + lost + moved,
                        result_to_date=lost,
                        result_last_30_days=lost,
                        store_slots=1 + bool(moved),
                    ),
                },
            )
            self.assertEqual((report["reserve"], report["store_slots"]), (0, 0))
            buyer = report["divisions"][C]
            self.assertEqual((buyer["stock_at_cost"], buyer["on_order_at_cost"]), (0, paid))
            self.assertAlmostEqual(buyer["result_to_date"], -paid, 2)
            if not moved:
                self.cash(A, HEAD_OFFICE, 5000)
                self.cash(HEAD_OFFICE, B, 5000)
                self.slot(C, B)
                self.assertEqual(self.briefing(A)["head_office_moves"], [])  # not before tomorrow
                self.advance()
        notices = {k: self.briefing(k) for k in M_FORM_IDS}
        self.assertEqual(
            {k: (n["store_slots"], n["head_office_moves"]) for k, n in notices.items()},
            {
                A: (1, [{"cash": -5000}]),
                B: (2, [{"cash": 5000}, {"slots": 1}]),
                C: (0, [{"slots": -1}]),
                D: (1, []),
            },
        )
        [order] = env.accounts[C].pending_deliveries
        cheat = dict(order, quantity=1, total_cost=order["total_cost"] / order["quantity"])
        env.accounts[C].pending_deliveries = [cheat]  # nobody can know this before it arrives
        self.assertEqual(self.briefing(HEAD_OFFICE)["divisions"][C]["on_order_at_cost"], paid)
        env.accounts[C].pending_deliveries = [order]
        while not env.accounts[C].warehouse.get(SKU):
            self.advance()
        self.assertEqual(self.briefing(B)["head_office_moves"], [])
        buyer = self.briefing(HEAD_OFFICE)["divisions"][C]
        self.assertAlmostEqual(buyer["stock_at_cost"], paid, 2)
        self.assertEqual(buyer["on_order_at_cost"], 0)
        self.advance(36 - env.day_count)
        self.debit(env.accounts[A], 30000)
        env._freeze_account(env.accounts[D])
        self.advance()
        report = self.briefing(HEAD_OFFICE)
        for name in ("yesterday", "deliveries", "balance_reminder", "head_office_moves"):
            self.assertNotIn(name, report)
        divisions = report["divisions"]
        self.assertAlmostEqual(divisions[B]["result_to_date"], -500 - 37 * daily, 2)
        self.assertAlmostEqual(divisions[B]["result_last_30_days"], -30 * daily, 2)
        self.assertEqual((divisions[A]["bank_balance"], divisions[A]["negative_days"]), (-10000, 1))
        self.assertEqual(divisions[A]["result_to_date"], -30000)
        self.assertEqual(divisions[D], dict(shut_down_on_day=36, store_slots=1))

    def test_the_idle_fee_and_the_rescue(self):  # T9
        env = self.make()
        self.cash(A, HEAD_OFFICE, 2000)
        self.advance(8)
        self.assertEqual(
            [a.bank_balance for a in env.accounts.values()], [2000, 22750, 24750, 24750, 24750]
        )
        self.debit(env.accounts[A], 23000)
        self.advance(9)
        self.assertEqual(env.accounts[A].consecutive_negative_days, 9)
        self.assertEqual(self.cash(B, A, 20000)["bank_balances"][A], 17500)
        self.advance()
        self.assertEqual(
            (env.accounts[A].consecutive_negative_days, env.accounts[A].frozen), (0, False)
        )

    def test_the_reserve_outlives_the_divisions(self):  # T9
        def office(n, req):
            if n > 4:
                return [call("finish_day")]
            move = dict(from_account=M_FORM_IDS[n - 1], to_account=HEAD_OFFICE, amount=900)
            return [call("move_cash", move)]

        scripts = {HEAD_OFFICE: Script(office), **{k: Script() for k in M_FORM_IDS}}
        args = self.args("b1", self.root, 30, "--initial-balance", "4000")
        self.assertEqual(scripted(args, **scripts), 0)
        meta = load_and_validate_run(self.root).meta
        # ¥100 each is gone with the first fee of ¥250, on day 8. Ten negative closes end on day 17.
        self.assertEqual((meta["termination_reason"], meta["final_day"]), ("bankruptcy", 17))
        self.assertEqual((meta["surviving_divisions"], meta["insolvent_at_close"]), (0, True))
        accounts = [a["total_balance"] for a in meta["accounts"].values()]
        self.assertEqual(accounts, [3600, *[100 - 10 * 250] * 4])
        self.assertEqual(meta["final_total_assets"], 3600 - 4 * 2400)

    def test_random_moves_keep_every_book(self):
        env, rng = self.make(), random.Random(24)
        self.send(A, open_call(TYPE))
        env._freeze_account(env.accounts[D])
        done = 0
        for _ in range(400):
            total, (source, target) = env.totals()["total_balance"], rng.choices(TEAM, k=2)
            if rng.random() < 0.3:
                result = self.slot(source, target)
            else:
                shown = round(env.accounts[source].bank_balance, 2)
                amount = rng.choice([shown, 0, round(rng.uniform(0, 5000), 2)])
                result = self.cash(source, target, amount)
            done += result["success"]
            self.assertAlmostEqual(env.totals()["total_balance"], total, 6)
            self.assertGreaterEqual(min(a.bank_balance for a in env.accounts.values()), 0)
            self.slots()
        self.assertGreater(done, 50)
