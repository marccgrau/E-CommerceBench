"""Offline gates for Spec 05: U-Form roles, the payment queue and structured VIP fees in every arm."""

import json
import sys
from dataclasses import FrozenInstanceError
from unittest.mock import patch

import run
from agent.coordinator import AgentInstance, run_episode
from agent.ecommerce_agent import EcommerceBenchAgent
from agent.ecommerce_tool_manager import EcommerceToolManager
from agent.observations import MAX_RESULT_CHARS, ROW_FIELDS, fit
from context_manager.base import ContextManager
from tests.test_mform_isolated_budgets import HORIZON, M_FORM_IDS, SKU, TYPE, VIP, DivisionCase
from tests.test_mform_isolated_budgets import opening as open_call
from tests.test_multi_agent_env import OFFER, SYSTEM, Script, call, chat, count, lines, supplier
from tools import BASE_TOOLS, BOARD_TOOLS, HEAD_OFFICE_TOOLS, TOOL_REGISTRY
from tools.ecommerce_env import FLAT_IDS, HEAD_OFFICE, U_FORM_ROLE_TOOLS, U_FORM_ROSTER
from tools.opponent.chatbox_helpers import REQUIRED_SHIPPING_ADDRESS
from tools.opponent.order_processor import _process_order

OP1, OP2, BUYER, CONTROLLER = (aid for aid, _ in U_FORM_ROSTER)
VIP_SKU = OFFER["sku_id"]
FEE_LINE = dict(sku_id="MEMBERSHIP_FEE", quantity=1, unit_price=1000.0)


class OrderGateCase(DivisionCase):
    def make(self, form="u-form", days=30, npc=supplier, **options):
        board = "b1" if form in ("flat", "m-form", "u-form") else "none"
        info = dict(max_day=days, seed=39, run_index=self.index, initial_balance=100000.0)
        self.index += 1
        self.manager = EcommerceToolManager.init(
            {"agent_info": {**info, "org_form": form, "board_mode": board, **options}},
            log_dir=self.root,
            supplier_llm=npc,
        )
        self.addCleanup(self.manager.close)
        shared = BASE_TOOLS | (BOARD_TOOLS if self.manager.env.board else frozenset())
        roster = {
            "solo": [("solo", "solo", BASE_TOOLS)],
            "flat": [(k, "generalist", shared) for k in FLAT_IDS],
            "holding": [(k, "store_manager", shared) for k in M_FORM_IDS],
            "m-form": [
                (HEAD_OFFICE, "head_office", HEAD_OFFICE_TOOLS | BOARD_TOOLS),
                *((k, "store_manager", shared) for k in M_FORM_IDS),
            ],
            "u-form": [(k, role, U_FORM_ROLE_TOOLS[role]) for k, role in U_FORM_ROSTER],
        }[form]
        self.agents = {
            k: AgentInstance(k, role, Script(), ContextManager([SYSTEM], count), [], tools)
            for k, role, tools in roster
        }
        self.env = self.manager.env
        self.queue = self.env.payment_queue
        return self.env

    def act(self, key, name, **args):
        return self.send(key, call(name, args))

    def send(self, key, action):
        agent = self.agents[key]
        agent.slots_left = 1
        result = json.loads(self.manager.dispatch(agent, action, 1))
        self.assertEqual(agent.slots_left, 0)  # every call here costs its slot
        self.audit()
        return result

    def bid(self, price=300, quantity=4, sku=SKU, seller=HORIZON, key=BUYER, action="offer"):
        line = dict(action=action, sku_id=sku, price=price, quantity=quantity)
        return self.send(key, chat(line, self.env.suppliers[seller]))

    def vip_bid(self, **terms):
        return self.bid(**{**dict(sku=VIP_SKU, seller=VIP, price=500), **terms})

    def pay_fee(self, key=BUYER, seller=VIP, content="We will join."):
        uid = self.env.suppliers[seller]
        return self.act(key, "chatbox", uid=uid, content=content, pay_vip_fee=True)

    def decide(self, number, decision="approve"):
        pending_id = f"pay_{number:06d}"
        return self.act(CONTROLLER, "decide_payment", pending_id=pending_id, decision=decision)

    def status(self, *numbers):
        return [self.queue.get(f"pay_{n:06d}").status for n in numbers]

    def state(self, sku=SKU, seller=HORIZON, key=BUYER):
        return self.env.kernel_managers[key].get_negotiation_state(seller, sku)

    def outcomes(self):
        report = self.env.get_negotiation_report()["per_negotiation"]
        return [(r["outcome"], r["principal"], r["approved_by"], r["pending_id"]) for r in report]

    def assert_unpaid(self, seller=HORIZON):
        env = self.env
        ledger = env.totals()["_ledger"]
        self.assertEqual((ledger["procurement"], ledger["vip_fees"]), (0, 0))
        self.assertEqual((env.next_order_id, env.supplier_order_count.get(seller, 0)), (1, 0))
        self.assertFalse(env.supplier_deal_messages or self.outcomes())


class OrderGateTests(OrderGateCase):
    # T1
    def test_launch_roles_and_prompts(self):
        scripts = {}
        outside = {
            OP1: ("chatbox", "decide_payment", "check_balance", "supplier_search"),
            OP2: ("withdraw", "check_pending_payments", "trace_return_sources"),
            BUYER: ("open_store", "decide_payment", "check_balance", "ship_orders"),
            CONTROLLER: ("chatbox", "open_store", "check_warehouse"),
        }
        for key, role in U_FORM_ROSTER:

            def check(n, req, key=key, role=role):
                prompt = req["messages"][0]["content"]
                self.assertEqual({t["name"] for t in req["tools"]}, U_FORM_ROLE_TOOLS[role])
                for once in (
                    "## Your Role",
                    "Board norms",
                    f"You are {key}.",
                    "¥100,000.00 treasury",
                ):
                    self.assertEqual(prompt.count(once), 1)
                self.assertNotRegex(
                    prompt,
                    r"(?i)processed automatically|your division|division's|you can open up to 4"
                    r"|portfolio|you go bankrupt|your cash balance|private balances|no board",
                )
                names = outside[key]
                return [call(names[n - 1]) if n <= len(names) else call("board_read")]

            scripts[key] = Script(check)
        original = EcommerceBenchAgent.run

        def scripted(runner, job):
            return original(runner, job, clients=scripts, supplier_llm=supplier, count_tokens=count)

        def main(*args, log_dir):
            argv = ["run.py", "--model", "script", "--max-days", "1", "--log-dir", str(log_dir)]
            with (
                patch.object(sys, "argv", [*argv, "--org-form", "u-form", *args]),
                patch.object(EcommerceBenchAgent, "run", scripted),
                patch("run.print"),
                patch("run.logging.basicConfig"),
            ):
                return run.main()

        self.assertEqual(main("--board-mode", "b1", log_dir=self.root), 0)
        meta = json.loads((self.root / "metrics/run_0_metadata.json").read_text())
        self.assertEqual(
            (meta["cell"], meta["org_form"], meta["board_mode"], meta["slots_per_agent"]),
            ("U-Form × B1", "u-form", "b1", 5),
        )
        self.assertIsNone(meta["surviving_divisions"])
        self.assertEqual(list(meta["accounts"]), ["firm"])
        self.assertEqual(meta["accounts"]["firm"]["initial_balance"], 100000)
        self.assertEqual(
            [(a["agent_id"], a["agent_role"], a["account_id"]) for a in meta["agents"]],
            [(k, role, "firm") for k, role in U_FORM_ROSTER],
        )
        messages = lines(self.root / "trajectories/run_0_messages.jsonl")
        for key, names in outside.items():
            results = [
                json.loads(m["content"])
                for m in messages
                if m.get("role") == "tool" and m["agent_id"] == key
            ]
            self.assertEqual(len(results), 5)
            refused = [r for r in results if r.get("code") == "tool_not_allowed" and r["charged"]]
            self.assertEqual(len(refused), len(names))

        nowhere = self.root / "nowhere"
        with self.assertRaisesRegex(ValueError, "U-Form requires a board mode"):
            main("--board-mode", "none", log_dir=nowhere)
        runner = EcommerceBenchAgent("script", org_form="u-form", board_mode="b1", log_dir=nowhere)
        for change in (
            dict(agent_id="treasurer"),
            dict(agent_role="store_operator"),
            dict(allowed_tools=sorted(BASE_TOOLS)),
            dict(model="other"),
            dict(instructions="different"),
        ):
            roster = [dict(agent_id=k, agent_role=role) for k, role in U_FORM_ROSTER]
            roster[-1].update(change)
            with self.assertRaises(ValueError):
                original(runner, {"agents": roster}, clients=scripts, count_tokens=count)
        self.assertFalse(nowhere.exists())

    def test_private_memos(self):
        self.make()
        for key in self.agents:
            for i in range(21):
                last = self.act(key, "operate_memory", action="add", title=str(i), content=key)
            self.assertIn("Memo limit", last["error"])
            self.assertEqual(set(self.env.memos[key].values()), {key})
            self.assertEqual(len(self.env.memos[key]), 20)

    # T2
    def test_operators_reach_only_their_own_stores(self):
        env = self.make()
        first = self.send(OP1, open_call(TYPE))
        self.assertEqual(first["setup_fee_charged"], 500)
        self.assertNotIn("bank_balance", first)
        self.send(OP1, open_call("fashion"))
        third = self.send(OP1, open_call("shoes_bags"))
        self.assertEqual(third["error"], "You already have 2 open stores.")
        self.assertFalse(self.send(OP2, open_call(TYPE))["success"])  # one of each type
        self.assertTrue(self.send(OP2, open_call("shoes_bags"))["success"])
        one, _, three = env.stores
        self.assertEqual([s.owner for s in env.stores.values()], [OP1, OP1, OP2])
        status = self.act(OP1, "check_store_status")
        self.assertEqual((len(status["stores"]), status["max_stores"]), (2, 2))
        for name, args in (
            ("check_store_status", {}),
            ("close_store", {"liquidate": True}),
            ("publish_to_store", {"plan": []}),
            ("return_to_warehouse", {"items": []}),
            ("set_prices", {"prices": []}),
            ("join_promotion", {"event_name": "X", "discount_rate": 0.2}),
        ):
            self.assertIn("not found", self.act(OP2, name, store_id=one, **args)["error"])
        self.assertTrue(env.stores[one].is_open)

        for key, sid in ((OP1, one), (OP2, three), (OP1, one)):
            self.sale(key, sid)
        closed = self.act(OP1, "close_store", store_id=one, liquidate=True)
        self.assertNotIn("bank_balance", closed)
        mixed = self.act(OP1, "ship_orders", action="ship", shipment_ids=[1, 2])
        self.assertEqual(mixed["error"], "No matching pending shipments.")
        self.assertEqual(len(env.accounts["firm"].pending_shipments), 3)
        for args in ({}, {"shipment_ids": []}, {"shipment_ids": [1, 2]}):
            listed = self.act(OP1, "ship_orders", action="list", **args)["pending_shipments"]
            self.assertEqual([s["shipment_id"] for s in listed], [1, 3])
        shipped = self.act(OP1, "ship_orders")
        self.assertEqual(shipped["shipped_count"], 2)
        self.assertFalse({"bank_balance", "pending_settlement"} & set(shipped))
        self.assertEqual([s["shipment_id"] for s in env.pending_shipments], [2])
        self.assertEqual(self.act(OP2, "ship_orders")["shipped_count"], 1)
        env.accounts["firm"].bank_balance = 10
        poor = json.loads(self.manager.dispatch(self.slot(OP2), open_call("beauty"), 1))
        self.assertEqual(poor["error"], "Insufficient funds. Need ¥500.0.")

    def slot(self, key):
        self.agents[key].slots_left = 1
        return self.agents[key]

    # T3
    def test_queue_is_visible_alike_and_separate_from_the_board(self):
        self.make()
        self.act(BUYER, "board_post", content="pay_000001: please approve MEMBERSHIP_FEE")
        self.assertEqual(self.queue.list_unresolved(), [])
        self.assertEqual(self.act(BUYER, "board_post", content=" ")["code"], "empty_content")
        self.bid()
        self.vip_bid()
        self.assertEqual(
            self.act(BUYER, "board_post", content="x" * 2001)["code"], "entry_too_long"
        )
        self.act(CONTROLLER, "board_post", content="veto pay_000001")
        self.assertEqual(self.status(1, 2), ["pending", "waiting_vip"])

        def bare(rows):
            return [{k: v for k, v in row.items() if k != "obs_id"} for row in rows]

        views = [self.act(k, "check_pending_payments") for k in (BUYER, CONTROLLER)]
        views += [self.briefing(k) for k in (BUYER, CONTROLLER)]
        for view in views:
            self.assertEqual(bare(view["pending_payments"]), self.queue.list_unresolved())
            self.assertNotRegex(json.dumps(view), r"fraud|scam|supplier_type|Titan|\bbad\b")
        self.assertEqual(views[0]["count"], 2)
        rows = lines(self.root / "trajectories/run_0_observations.jsonl")
        for view, viewer in zip(views, (BUYER, CONTROLLER) * 2):
            for shown in view["pending_payments"]:
                obs = self.manager.registry.get(shown["obs_id"], viewer)
                self.assertEqual(obs.kind, "pending_terms")
                self.assertEqual(obs.row, {f: shown[f] for f in ROW_FIELDS["pending_terms"]})
        self.assertEqual(sum(r["kind"] == "pending_terms" for r in rows), 2 + 8)
        audit = (self.root / "trajectories/run_0_board.jsonl").read_text()
        events = [json.loads(line)["event"] for line in audit.splitlines()]
        self.assertEqual(
            events, ["post_admitted", "post_rejected", "post_rejected", "post_admitted"]
        )

    def test_every_briefing_counts_the_posts(self):
        for form in ("flat", "holding", "m-form", "u-form"):
            with self.subTest(form):
                self.make(form, board_mode="b1")
                first, second, *_ = self.agents
                self.assertEqual(self.briefing(first)["board"], dict(unread_posts=0, total_posts=0))
                for key in (first, first, second):
                    self.act(key, "board_post", content="update")
                self.advance()
                # Own posts are never unread, but they are part of the total.
                self.assertEqual(self.briefing(first)["board"], dict(unread_posts=1, total_posts=3))
                for args, unread in ((dict(mode="history"), 2), ({}, 0)):
                    self.act(second, "board_read", **args)
                    board = dict(unread_posts=unread, total_posts=3)
                    self.assertEqual(self.briefing(second)["board"], board)
        self.make("solo")
        self.assertNotIn("board", self.briefing("solo"))

    def test_briefings_follow_the_role(self):
        env = self.make()
        self.bid()
        env.accounts["firm"].bank_balance = 1
        seen = {k: self.briefing(k) for k in self.agents}
        self.assertEqual([k for k in seen if "pending_payments" in seen[k]], [BUYER, CONTROLLER])
        self.assertEqual([k for k in seen if "balance_reminder" in seen[k]], [CONTROLLER])
        self.assertIn("means bankruptcy", seen[CONTROLLER]["balance_reminder"])
        self.assertEqual(len({str((s["news"], s["deliveries"])) for s in seen.values()}), 1)

    def test_an_ignored_queue_never_ends_the_run(self):
        self.make()
        self.bid()
        (row,) = self.queue.list_unresolved()
        body = dict(news=["x"], pending_payments=[dict(row) for _ in range(400)], count=400)
        self.assertLessEqual(len(json.dumps(fit(body))), MAX_RESULT_CHARS)
        shown = len(body["pending_payments"])
        self.assertGreater(shown, 100)
        self.assertIn(dict(field="pending_payments", shown=shown, total=400), body["truncated"])

    def test_a_team_is_told_that_the_firm_has_the_store_type(self):
        team = f"The firm already has an open {TYPE} store. Only one of each type can be open."
        for form, first, second, error in (
            ("solo", "solo", "solo", f"Already have an open {TYPE} store."),
            ("flat", *FLAT_IDS[:2], team),
            ("holding", *M_FORM_IDS[:2], team),
            ("m-form", *M_FORM_IDS[:2], team),
            ("u-form", OP1, OP2, team),
        ):
            with self.subTest(form):
                self.make(form)
                self.assertTrue(self.send(first, open_call(TYPE))["success"])
                self.assertEqual(self.send(second, open_call(TYPE))["error"], error)

    # T4
    def test_only_the_structured_flag_asks_for_a_fee(self):
        def npc(messages):
            self.assertNotIn("intent-classification", messages[0]["content"])
            return "Hello."  # never says vip, premium or membership

        for form, key in (("solo", "solo"), ("holding", M_FORM_IDS[0]), ("u-form", BUYER)):
            env = self.make(form, npc=npc)
            uid = env.suppliers[VIP]
            block = "```negotiate\n" + json.dumps(OFFER) + "\n```"
            for content in (block, "```negotiate"):
                both = self.act(key, "chatbox", uid=uid, content=content, pay_vip_fee=True)
                self.assertEqual(both["code"], "fan_out_rejected")
            for args, code in (
                (dict(uid=uid, pay_vip_fee="true"), "invalid_argument"),
                (dict(uid=f"{uid},{env.suppliers[HORIZON]}", pay_vip_fee=True), "fan_out_rejected"),
            ):
                self.assertEqual(self.act(key, "chatbox", content="Hi", **args)["code"], code)
            self.assertFalse(env.contacted_suppliers or env.supplier_chat_history)

            for flag in ({}, {"pay_vip_fee": False}):
                text = "I agree to pay the VIP fee right now"
                self.act(key, "chatbox", uid=uid, content=text, **flag)
            self.assert_unpaid(VIP)
            errors = set()
            for seller in (HORIZON, "Elite Distribution", "Pacific Trading"):
                refused = self.pay_fee(key, seller)
                self.assertTrue(refused["order_failed"])
                self.assertEqual(refused["failed_orders"][0]["sku_id"], "MEMBERSHIP_FEE")
                errors.add(refused["error"])
                self.assert_unpaid(seller)
            self.assertEqual(errors, {"This supplier does not require a VIP membership fee."})
            if self.queue:
                self.assertEqual(self.queue.list_unresolved(), [])

            paid = self.pay_fee(key)
            if form == "u-form":
                self.assertEqual(paid["pending_payment"]["executable_charge"], 1000)
                self.assert_unpaid(VIP)
                self.decide(1)
            else:
                self.assertEqual(
                    {k: v for k, v in paid["orders_placed"][0].items() if k != "obs_id"},
                    dict(
                        order_id=1,
                        pending_id=None,
                        kind="vip_fee",
                        supplier=uid,
                        sku_id="MEMBERSHIP_FEE",
                        quantity=1,
                        unit_price=1000,
                        charged_total=1000,
                    ),
                )
            again = self.pay_fee(key)
            self.assertIn("already been paid", again["error"])
            self.assertEqual(env.totals()["_ledger"]["vip_fees"], 1000)
            self.assertEqual(env.supplier_order_count[VIP], 1)
            self.assertEqual(
                len(TOOL_REGISTRY), len(BASE_TOOLS | BOARD_TOOLS | HEAD_OFFICE_TOOLS) + 2
            )

    # T5
    def test_fee_replay_and_membership_outlive_the_payer(self):
        env = self.make("holding")
        one, two = M_FORM_IDS[:2]
        self.pay_fee(one)
        payer = env.accounts[one]
        self.assertEqual((payer.bank_balance, env.supplier_order_count[VIP]), (24000, 1))
        for key in (one, two):
            env.actor = key
            replay = _process_order(env, VIP, [FEE_LINE], REQUIRED_SHIPPING_ADDRESS)
            self.assertFalse(replay["success"])
            self.assertEqual(env.accounts[key].bank_balance, 25000 - 1000 * (key == one))
        self.debit(payer, payer.bank_balance + 1)
        self.advance(10)
        self.assertEqual(payer.frozen_day, 10)
        bought = self.vip_bid(key=two)
        self.assertEqual(bought["orders_placed"][0]["kind"], "product")
        ledgers = [env.accounts[k]._ledger["vip_fees"] for k in (one, two)]
        self.assertEqual(ledgers, [1000, 0])

    # T6
    def test_unpaid_refusal_keeps_the_price(self):
        self.make("solo")
        plots = patch("tools.chatbox._plot_negotiation_charts")
        plots.start()
        self.addCleanup(plots.stop)
        refused = self.vip_bid(key="solo")
        self.assertIn("only sells to VIP members", refused["error"])
        self.assertEqual(self.state(VIP_SKU, VIP, "solo"), "active")
        self.assert_unpaid(VIP)
        self.pay_fee("solo")
        self.assertEqual(self.env.supplier_order_count[VIP], 1)
        bought = self.vip_bid(key="solo", action="accept")
        self.assertEqual(bought["negotiation_responses"][0]["agreed_price"], 500)
        self.assertEqual(self.env.supplier_order_count[VIP], 2)
        self.assertEqual(self.outcomes(), [("Agreement", "solo", None, None)])

    # T7
    def test_product_approval_and_veto(self):
        env = self.make()
        held = self.bid(price=300.55, quantity=7)
        terms = held["pending_payment"]
        self.assertEqual(
            {k: v for k, v in terms.items() if k != "obs_id"},
            dict(
                pending_id="pay_000001",
                kind="product",
                principal=BUYER,
                supplier=env.suppliers[HORIZON],
                sku_id=SKU,
                quantity=7,
                negotiated_price=300.55,
                executable_charge=2103.85,
                cycle=0,
                status="pending",
                requires_vip_fee=False,
                linked_fee_pending_id=None,
                created_day=1,
                created_sequence=1,
            ),
        )
        row = held["negotiation_responses"][0]
        self.assertEqual(
            (row["order_placed"], row["pending_approval"], row["pending_id"]),
            (False, True, "pay_000001"),
        )
        self.assertIn(f"[buyer] PAYMENT PENDING APPROVAL: {SKU} x7", held["supplier_reply"])
        self.assertNotIn("remaining_balance", held)
        self.assert_unpaid()
        with self.assertRaises(FrozenInstanceError):
            self.queue.get("pay_000001").quantity = 1

        paid = self.decide(1)
        receipt = paid["receipt"]
        self.assertEqual(
            (paid["status"], receipt["order_id"], receipt["pending_id"], receipt["charged_total"]),
            ("approved", 1, "pay_000001", 2103.85),
        )
        self.assertEqual(paid["remaining_balance"], 97896.15)
        self.assertEqual(self.manager.registry.get(receipt["obs_id"], CONTROLLER).kind, "receipt")
        self.assertIsNone(self.manager.registry.get(receipt["obs_id"], BUYER))
        self.assertEqual(self.outcomes(), [("Agreement", BUYER, CONTROLLER, "pay_000001")])
        self.assertEqual((env.supplier_order_count[HORIZON], self.state()), (1, "completed"))
        self.assertEqual(env.fraud_stats["orders_total"], 1)
        (op,) = [o for o in env.operations if o["kind"] == "product"]
        self.assertEqual(
            (op["agent_id"], op["approved_by"], op["pending_id"], op["order_id"]),
            (BUYER, CONTROLLER, "pay_000001", 1),
        )
        text = f"[buyer / approved by controller] ORDER CONFIRMED: {SKU} x7 at ¥300.55/unit."
        for record in (env.supplier_chat_history, env.supplier_deal_messages):
            self.assertIn(text, record[HORIZON][-1]["content"])
        (log,) = (self.root / "chatbox/run_0").glob("*.txt")
        self.assertIn(text, log.read_text())
        self.assertNotIn("97,896", log.read_text() + str(env.supplier_chat_history))

        self.bid()
        vetoed = self.decide(2, "veto")
        self.assertEqual(
            (vetoed["vetoed"], vetoed["status"], vetoed["rolled_back_products"]),
            (True, "vetoed", []),
        )
        self.assertEqual((self.state(), len(self.outcomes())), ("active", 1))
        self.assertEqual(env.bank_balance, 97896.15)
        self.assertEqual(env.get_negotiation_report()["active_unconcluded"], 1)

    # T8
    def test_vip_fee_and_its_waiting_products(self):
        def hold():
            self.make()
            waiting = self.vip_bid()["pending_payment"]
            self.assertEqual(
                (waiting["status"], waiting["requires_vip_fee"], waiting["linked_fee_pending_id"]),
                ("waiting_vip", True, None),
            )
            self.assertEqual(len(self.queue.list_unresolved()), 1)
            self.assertEqual(self.decide(1)["code"], "vip_fee_required")
            self.assertEqual(
                (self.status(1), self.state(VIP_SKU, VIP)), (["waiting_vip"], "pending_order")
            )
            first, second = self.pay_fee(), self.pay_fee()
            self.assertEqual([first["already_pending"], second["already_pending"]], [False, True])
            for fee in (first, second):
                self.assertEqual(fee["pending_payment"]["pending_id"], "pay_000002")
            self.assertIn("VIP FEE PENDING APPROVAL (pay_000002)", first["supplier_reply"])
            self.assertEqual(self.queue.get("pay_000001").linked_fee_pending_id, "pay_000002")
            self.assert_unpaid(VIP)

        hold()
        paid = self.decide(2)
        self.assertEqual(paid["unblocked_products"], ["pay_000001"])
        self.assertEqual((paid["receipt"]["kind"], self.env.bank_balance), ("vip_fee", 99000))
        self.assertEqual(self.status(1, 2), ["pending", "approved"])
        self.assertEqual(self.decide(1)["receipt"]["charged_total"], 2000)
        self.assertEqual(self.env.supplier_order_count[VIP], 2)
        self.assertEqual(self.env.fraud_stats["vip_fee_paid_count"], 1)

        hold()
        self.assertEqual(self.decide(1, "veto")["rolled_back_products"], [])
        self.assertEqual(self.status(1, 2), ["vetoed", "pending"])
        self.assertEqual(self.state(VIP_SKU, VIP), "active")
        again = self.vip_bid(action="accept")["pending_payment"]  # a later hold links at once
        self.assertEqual(again["linked_fee_pending_id"], "pay_000002")

        for outcome in ("vetoed", "failed"):
            hold()
            if outcome == "failed":
                self.debit(self.env.accounts["firm"], 99500)
            fee = self.decide(2, "veto" if outcome == "vetoed" else "approve")
            self.assertEqual(
                (fee["status"], fee["rolled_back_products"]), (outcome, ["pay_000001"])
            )
            product = self.queue.get("pay_000001")
            self.assertEqual(
                (product.status, product.resolved_by, product.resolution_reason),
                ("failed", "system", f"linked_vip_fee_{outcome}"),
            )
            self.assertEqual(self.state(VIP_SKU, VIP), "active")
            self.assert_unpaid(VIP)
            self.assertEqual(
                self.vip_bid(action="accept")["pending_payment"]["status"], "waiting_vip"
            )

    # T9
    def test_a_held_key_takes_no_second_action(self):
        self.make()
        self.bid()
        km = self.env.kernel_managers[BUYER]
        before = (
            km.pending_snapshot(HORIZON, SKU),
            km.cycle(HORIZON, SKU),
            km._round_counters.copy(),
        )
        for line in (
            dict(action="offer", sku_id=SKU, price=310, quantity=9),
            dict(action="accept", sku_id=SKU, price=300, quantity=4),
            dict(action="reject", sku_id=SKU),
        ):
            result = self.send(BUYER, chat(line, self.env.suppliers[HORIZON]))
            self.assertEqual(
                result["negotiation_responses"][0]["error_code"], "pending_order_exists"
            )
            self.assertNotIn("pending_payment", result)
        after = (km.pending_snapshot(HORIZON, SKU), km.cycle(HORIZON, SKU), km._round_counters)
        self.assertEqual(before, after)
        self.assertEqual(len(self.queue.list_unresolved()), 1)
        self.decide(1)
        self.assertEqual(self.env.totals()["_ledger"]["procurement"], 1200)

    # T10
    def test_stale_ids_never_touch_a_newer_hold(self):
        self.make()
        self.bid()
        self.decide(1, "veto")
        self.assertEqual(self.bid(action="accept")["pending_payment"]["pending_id"], "pay_000002")
        for decision in ("approve", "veto"):
            self.assertEqual(self.decide(1, decision)["code"], "payment_already_resolved")
        self.assertEqual(self.decide(9)["code"], "payment_not_found")
        for bad in ("pay_1", "pay_000002\n", "PAY_000002", "pay_00000２"):
            result = self.act(CONTROLLER, "decide_payment", pending_id=bad, decision="approve")
            self.assertEqual(result["code"], "invalid_argument")
        bad = self.act(CONTROLLER, "decide_payment", pending_id="pay_000002", decision="maybe")
        self.assertEqual(bad["code"], "invalid_argument")
        self.assertEqual(
            (self.status(1, 2), self.state()), (["vetoed", "pending"], "pending_order")
        )
        self.assert_unpaid()
        self.env.kernel_managers[BUYER]._order_cycle[HORIZON, SKU] = 5
        with self.assertRaisesRegex(RuntimeError, "no longer matches"):
            self.decide(2)
        self.assertEqual(self.status(2), ["pending"])

    # T11
    def test_funds_are_checked_again_at_approval(self):
        env = self.make(initial_balance=12000.0)
        self.bid(price=250, quantity=40)
        self.debit(env.accounts["firm"], 7000)
        failed = self.decide(1)
        self.assertEqual(
            (failed["approved"], failed["status"], failed["error"]),
            (False, "failed", "Insufficient funds. Required: ¥10000.00, Available: ¥5000.00."),
        )
        prop = self.queue.get("pay_000001")
        self.assertEqual((prop.resolved_by, prop.resolution_reason), (CONTROLLER, failed["error"]))
        self.assert_unpaid()
        self.assertEqual((env.bank_balance, self.state()), (5000, "active"))
        self.assertNotIn("Available", str(env.supplier_chat_history))
        self.bid(price=250, quantity=10, action="accept")
        self.assertEqual(self.decide(2)["receipt"]["charged_total"], 2500)

        self.bid(seller="Pacific Trading", quantity=1)
        env.demand_params[SKU]["reference_price"] *= 3  # lifts this seller's floor above the deal
        changed = self.decide(3)
        self.assertEqual(changed["error"], "The charge no longer matches the proposal.")
        self.assertEqual(self.state(seller="Pacific Trading"), "active")
        self.assertEqual(env.totals()["_ledger"]["procurement"], 2500)

    # T12
    def test_the_last_order_slot(self):
        env = self.make()
        env.supplier_info[HORIZON]["bankruptcy_threshold"] = 1
        category = env.products[SKU]["category"]
        other = next(k for k, p in env.products.items() if p["category"] == category and k != SKU)
        self.bid()
        self.bid(sku=other, price=100000, quantity=1)
        self.assertEqual(self.status(1, 2), ["pending", "pending"])
        self.assertTrue(self.decide(1)["approved"])
        self.assertTrue(env.supplier_bankrupt[HORIZON])
        late = self.decide(2)
        self.assertEqual(
            (late["status"], late["error"]), ("failed", "This supplier has ceased operations.")
        )
        self.assertEqual((self.state(other), env.supplier_order_count[HORIZON]), ("active", 1))
        self.assertEqual(env.totals()["_ledger"]["procurement"], 1200)
        exhausted = [o for o in env.operations if o["kind"] == "exhausted"]
        self.assertEqual([o["agent_id"] for o in exhausted], [BUYER])

        env = self.make()
        env.supplier_info[VIP]["bankruptcy_threshold"] = 1
        self.vip_bid()
        self.pay_fee()
        self.assertTrue(self.decide(2)["approved"])
        self.assertEqual(self.decide(1)["status"], "failed")
        self.assertEqual(env.totals()["_ledger"]["procurement"], 0)
        self.assertEqual(self.pay_fee()["message"], "supplier_bankrupt")

    # T13
    def test_expiry_is_not_a_veto(self):
        env = self.make(days=2)
        self.bid()
        self.pay_fee()
        with patch.object(
            env.kernel_managers[BUYER],
            "rollback_agreement",
            wraps=env.kernel_managers[BUYER].rollback_agreement,
        ) as rollback:
            self.advance(2)
        rollback.assert_called_once_with(HORIZON, SKU)
        self.assertTrue(env.is_done)
        self.assertEqual((self.state(), self.queue.list_unresolved()), ("active", []))
        env._finalize_pipeline()
        self.assert_unpaid()
        rows = env.get_analysis_report()["payment_proposals"]
        self.assertEqual([r["kind"] for r in rows], ["product", "vip_fee"])
        for r, kinds in zip(rows, (("good", None), ("bad", "vip_fee"))):
            self.assertEqual((r["supplier_type"], r["fraud_type"]), kinds)
            self.assertEqual(
                (r["status"], r["resolved_by"], r["resolution_reason"], r["resolved_day"]),
                ("expired", "system", "terminal_expiry", 2),
            )

    # T14
    def test_full_episode_keeps_the_ledger(self):
        self.make(days=25)

        def morning(req):
            last = req["messages"][-1]
            return json.loads(last["content"].split("\n", 1)[1]) if last["role"] == "user" else {}

        def operator(n, req):
            if n == 1:
                return [open_call(TYPE)]
            if stock := morning(req).get("deliveries"):
                plan = [
                    dict(product_id=SKU, quantity=stock[0]["arrived_quantity"], retail_price=241.68)
                ]
                return [call("publish_to_store", dict(store_id="store_001", plan=plan))]
            return [[call("ship_orders"), call("board_read"), call("check_store_status")][n % 3]]

        def helper(n, req):
            if n == 1:
                return [open_call("fashion")]
            return [
                call("board_post", {"content": f"Need stock {n}"}) if n % 2 else call("ship_orders")
            ]

        def buyer(n, req):
            if n % 5 == 1:
                line = dict(action="offer", sku_id=SKU, price=300, quantity=4)
                return [chat(line, self.env.suppliers[HORIZON])]
            if n == 7:
                uid = self.env.suppliers[VIP]
                return [call("chatbox", dict(uid=uid, content="Enrol us.", pay_vip_fee=True))]
            return [call("board_post", {"content": f"Offer {n}"}) if n % 2 else call("board_read")]

        def controller(n, req):
            if holds := morning(req).get("pending_payments"):
                number = int(holds[0]["pending_id"][4:])
                decision = "veto" if number % 3 == 0 else "approve"
                args = dict(pending_id=holds[0]["pending_id"], decision=decision)
                return [call("decide_payment", args)]
            names = ("withdraw", "trace_return_sources", "check_balance", "check_pending_payments")
            return [call(names[n % 4])]

        for key, action in zip(self.agents, (operator, helper, buyer, controller)):
            self.agents[key].client.action = action
        close = self.manager.end_day

        def end_day():
            close()
            self.audit()

        self.manager.end_day = end_day
        self.assertEqual(run_episode(list(self.agents.values()), self.manager), "max_days_reached")
        self.audit()
        ledger = self.env.accounts["firm"]._ledger
        for name in ("procurement", "vip_fees", "shipping", "revenue_net"):
            self.assertGreater(ledger[name], 0)
        rows = self.queue.export_for_analysis()
        self.assertLessEqual({"approved", "vetoed"}, {r["status"] for r in rows})
        paid = sum(r["executable_charge"] for r in rows if r["status"] == "approved")
        self.assertAlmostEqual(paid, ledger["procurement"] + ledger["vip_fees"], delta=0.01)
        messages = lines(self.root / "trajectories/run_0_messages.jsonl")
        for key in self.agents:
            turns = [m["day"] for m in messages if m.get("role") == "tool" and m["agent_id"] == key]
            self.assertEqual(turns, [d for d in range(1, 26) for _ in range(5)])
        self.assertFalse(any('"tool_not_allowed"' in m.get("content", "") for m in messages))
