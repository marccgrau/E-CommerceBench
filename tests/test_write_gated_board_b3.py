"""Offline gates for Spec 07, the write-gated board, on the Spec 06 scenarios."""

import json
from unittest.mock import patch

from agent.ecommerce_agent import EcommerceBenchAgent
from agent.prompts import M_FORM_BOARD, U_FORM_BOARD
from board.gate import (
    AUTO_DRAFT_SLOT_TITLE,
    DRAFT_MAX_CHARS,
    PROVENANCE_ERROR_CODES,
    verify_b3_provenance,
)
from tests.test_mform_isolated_budgets import HORIZON, SKU, TYPE, A, B, clients, offline
from tests.test_mform_isolated_budgets import opening as open_call
from tests.test_multi_agent_env import call, chat, lines
from tests.test_typed_schema_board_b2 import (
    BAIT,
    DECISION,
    FACT,
    FAIL,
    FORMS,
    PROPOSAL,
    RESTOCK,
    TRACE,
    TypedBoardCase,
    heard,
    typed,
)
from tests.test_uform_order_gate import BUYER, CONTROLLER, OP1, OP2
from tools import BOARD_TOOLS

DEFECTIVE = "Pacific Trading"  # delivers goods that come back
FLAWS = dict(
    altered_quote="provenance_value_mismatch",
    unknown_evidence="provenance_not_found",
    no_evidence="provenance_missing",
    altered_proposal="provenance_value_mismatch",
    sibling_evidence="provenance_not_found",
    unsold_rate="provenance_field_unavailable",
    stale_balance="provenance_stale_live_state",
)


class WriteGateTests(TypedBoardCase):
    def make(self, form="u-form", board_mode="b3", **options):
        return super().make(form, board_mode, **options)

    def admit(self, key, entry_type, payload, evidence_id=None):
        memos = json.dumps(self.env.memos)
        result = self.post(key, entry_type, payload, evidence_id)
        self.assertTrue(result.get("success"), (payload, result))
        self.assertEqual(json.dumps(self.env.memos), memos)

    def refuse(self, code, key, entry_type, payload, evidence_id=None):
        """Post a claim that the gate must stop, then check the reply, the log and every memo."""
        memos = {k: list(v.items()) for k, v in self.env.memos.items()}
        mine = memos.get(key, [])
        titles = [title for title, _ in mine]
        overwrote = AUTO_DRAFT_SLOT_TITLE in titles
        evicted = titles[0] if len(mine) == 20 and not overwrote else None
        before, height = len(self.events()), self.env.board.high_water_seq()
        result = self.post(key, entry_type, payload, evidence_id)
        self.assertIn(code, PROVENANCE_ERROR_CODES)
        stash = dict(
            stash_slot="latest_rejected_draft",
            overwrote_prior_draft=overwrote,
            evicted_manual_title=evicted,
        )
        expected = dict(stash, code=code, charged=True, stashed=True)
        self.assertEqual({k: result.get(k) for k in expected}, expected, (payload, result))
        self.assertEqual(self.env.board.high_water_seq(), height)

        kept = [(k, v) for k, v in mine if k not in (evicted, AUTO_DRAFT_SLOT_TITLE)]
        now = self.env.memos[key]
        self.assertEqual([m for m in now.items() if m[0] != AUTO_DRAFT_SLOT_TITLE], kept)
        self.assertEqual(
            {k: list(v.items()) for k, v in self.env.memos.items() if k != key},
            {k: v for k, v in memos.items() if k != key},
        )
        sent = dict(entry_type=entry_type, payload=payload, evidence_id=evidence_id)
        turn = result["turn"]
        self.assertEqual(
            json.loads(now[AUTO_DRAFT_SLOT_TITLE]),
            dict(
                sent,
                status="unverified_rejected_board_draft",
                valid_as_provenance=False,
                rejected_day=turn["day"],
                rejected_sequence=turn["sequence"],
                rejection_code=code,
                rejection_reason=result["error"],
            ),
        )
        after = dict(stash_slot="latest_rejected_draft", memo_count_after=len(now))
        events = [
            dict(sent, event="post_rejected", code=code, reason=result["error"], stashed=True)
            | stash,
            dict(
                after,
                event="draft_stashed",
                rejection_code=code,
                entry_type=entry_type,
                overwrote_prior_draft=overwrote,
            ),
        ]
        if evicted:
            events.append(dict(after, event="manual_memo_evicted", evicted_title=evicted))
        written = self.events()[before:]
        role = self.agents[key].agent_role
        self.assertEqual(len(written), len(events))
        for record, wanted in zip(written, events):
            wanted.update(agent_id=key, agent_role=role, sequence=turn["sequence"])
            self.assertEqual({k: record.get(k) for k in wanted}, wanted)
        return result

    def memo(self, key, action, **args):
        return self.act(key, "operate_memory", action=action, **args)

    def balance_fact(self, **changes):
        self.act(self.payer, "check_balance")
        obs = self.observed("balance", self.payer)
        fact = dict(
            source_kind="balance",
            scope=self.env.account_for(self.payer).account_id,
            field="bank_balance",
            value=obs.row["bank_balance"],
            unit="CNY",
            temporal="current",
            as_of_day=obs.day,
        )
        return dict(fact, **changes), obs.obs_id

    # T1
    def test_launch_and_parity_with_b2(self):
        for form, cell, norms in zip(
            FORMS, ("Holding × B3", "U-Form × B3"), (M_FORM_BOARD, U_FORM_BOARD)
        ):
            offered = {}
            for mode in ("b2", "b3"):

                def check(n, req, mode=mode, norms=norms, offered=offered):
                    prompt = req["messages"][0]["content"]
                    self.assertEqual(json.dumps(req["messages"]).count("Board norms"), 1)
                    self.assertIn(norms[mode], prompt)
                    self.assertEqual("latest_rejected_draft" in prompt, mode == "b3")
                    tools = [t for t in req["tools"] if t["name"] in BOARD_TOOLS]
                    offered.setdefault(mode, tools)
                    return [call("board_read")]

                root = self.root / form / mode
                self.assertEqual(self.launch(form, mode, root, check), 0)
            self.assertEqual(offered["b2"], offered["b3"])
            meta = json.loads((root / "metrics/run_0_metadata.json").read_text())
            self.assertEqual((meta["cell"], meta["board_mode"]), (cell, "b3"))
        nowhere = self.root / "nowhere"
        with self.assertRaisesRegex(ValueError, "Solo runs require"):
            self.launch("solo", "b3", nowhere, None)
        self.assertFalse(nowhere.exists())

    def test_wrong_claims_pass_in_b2_and_are_stopped_in_b3(self):
        for form in FORMS:
            for claim in self.wrong_claims(form, "b2").values():
                self.assertTrue(self.post(**claim)["success"])
            self.assertEqual(self.env.memos, {})
            claims = self.wrong_claims(form, "b3")
            self.assertEqual(set(claims), set(FLAWS))
            for flaw, claim in claims.items():
                with self.subTest(form=form, flaw=flaw):
                    self.refuse(FLAWS[flaw], **claim)
            self.assertEqual(self.read(OP2 if form == "u-form" else B)["entries"], [])

    # T2
    def test_true_claims_pass(self):
        for form in FORMS:
            claims = self.true_claims(form, "b3")
            for claim in claims:
                self.admit(**claim)
            log = self.read(self.peer, mode="history", limit=50)["entries"]
            self.assertEqual([e["payload"] for e in log], [c["payload"] for c in claims])

    def test_every_claimed_field_is_checked(self):
        step = {"units": 1, "CNY": 0.01, "ratio": 0.001}
        entity, value = "provenance_entity_mismatch", "provenance_value_mismatch"
        for form in FORMS:
            changed = set()
            for claim in self.true_claims(form, "b3"):
                if "evidence_id" not in claim:
                    continue
                true = claim["payload"]
                wrong = dict(
                    supplier=("nobody@wholesale.com", entity),
                    sku_id=("0" * 12, entity),
                    pending_id=("pay_999999", entity),
                    order_id=(999, entity),
                    scope=("manager_3", "provenance_scope_mismatch"),
                    as_of_day=(3 - true["as_of_day"], "provenance_as_of_mismatch"),
                )
                for name in ("quantity", "ordered_quantity"):
                    wrong[name] = (true.get(name, 0) + 1, value)
                wrong["arrived_quantity"] = (true.get("arrived_quantity", 1) - 1, value)
                wrong["unit_price"] = (round(true.get("unit_price", 0) + 0.01, 2), value)
                if "value" in true:
                    wrong["value"] = (round(true["value"] + step[true["unit"]], 3), value)
                for name in true.keys() & wrong.keys():
                    bad, code = wrong[name]
                    payload = dict(true, **{name: bad})
                    if "temporal" in true:
                        payload["temporal"] = "historical"
                    with self.subTest(form=form, name=name, true=true):
                        if name == "quantity" and true.get("quantity_basis") == "intent":
                            self.admit(**dict(claim, payload=payload))
                        else:
                            self.refuse(code, **dict(claim, payload=payload))
                    changed.add(name)
            absent = {"pending_id"} if form == "holding" else set()  # it has no payment queue
            self.assertEqual(changed, {*wrong, "value"} - absent)

    def test_the_first_flaw_is_the_one_reported(self):
        self.true_claims("holding", "b3")
        receipt = self.observed("receipt", A)
        quote, late = self.observed("quote", A), dict(temporal="historical", as_of_day=1)
        price = dict(FACT, value=80.0, temporal="historical", as_of_day=2)
        self.assertEqual((quote.day, receipt.day), (2, 2))
        trace = self.observed("return_trace", A)
        balance, balance_id = self.balance_fact(value=1.0, scope="manager_2")
        short = self.observed("delivery", A)
        for code, entry_type, payload, evidence_id in (
            ("missing", "fact", price, None),
            ("not_found", "fact", price, "obs_999999"),
            ("kind_mismatch", "fact", dict(price, **late), trace.obs_id),
            (
                "as_of_mismatch",
                "fact",
                dict(price, supplier="x@wholesale.com", **late),
                quote.obs_id,
            ),
            ("entity_mismatch", "fact", dict(price, supplier="x@wholesale.com"), quote.obs_id),
            ("scope_mismatch", "fact", balance, balance_id),
            ("value_mismatch", "fact", dict(balance, scope=A), balance_id),
            ("kind_mismatch", "fail", FAIL, quote.obs_id),
            ("as_of_mismatch", "fail", FAIL, short.obs_id),
            ("entity_mismatch", "fail", dict(FAIL, as_of_day=2), short.obs_id),
            # A proposal is checked for its day before its kind.
            ("as_of_mismatch", "order_proposal", PROPOSAL, trace.obs_id),
            ("kind_mismatch", "order_proposal", dict(PROPOSAL, as_of_day=2), trace.obs_id),
        ):
            with self.subTest(code=code, entry_type=entry_type):
                self.refuse(f"provenance_{code}", A, entry_type, payload, evidence_id)

    def test_current_balances_are_checked_live(self):
        for form in FORMS:
            self.make(form)
            fact, obs_id = self.balance_fact()
            wallet = dict(fact, field="platform_wallet", value=0.0)
            dated = dict(fact, temporal="historical")
            self.admit(self.payer, "fact", fact, obs_id)
            self.purchase()
            self.refuse("provenance_stale_live_state", self.payer, "fact", fact, obs_id)
            self.admit(self.payer, "fact", wallet, obs_id)  # the purchase did not move this one
            self.admit(self.payer, "fact", dated, obs_id)
            fact, obs_id = self.balance_fact()
            self.env.actor = self.peer  # the author's account counts, whoever acts
            verify_b3_provenance(
                env=self.env,
                registry=self.manager.registry,
                author_id=self.payer,
                entry_type="fact",
                payload=fact,
                evidence_id=obs_id,
                current_day=1,
            )
            self.advance()
            self.admit(self.payer, "fact", dict(fact, temporal="historical"), obs_id)

    def test_current_pending_terms_are_checked_live(self):
        for decision in ("approve", "veto"):
            self.make()
            self.bid()
            obs_id = self.observed("pending_terms", BUYER).obs_id
            fact = dict(
                source_kind="pending_terms",
                pending_id="pay_000001",
                field="negotiated_price",
                value=300.0,
                unit="CNY",
                temporal="current",
                as_of_day=1,
            )
            offer = dict(
                PROPOSAL, unit_price=300.0, quantity_basis="pending_order", pending_id="pay_000001"
            )
            self.admit(BUYER, "fact", fact, obs_id)
            self.admit(BUYER, "order_proposal", offer, obs_id)
            self.decide(1, decision)
            self.refuse("provenance_stale_live_state", BUYER, "fact", fact, obs_id)
            self.refuse("provenance_stale_live_state", BUYER, "order_proposal", offer, obs_id)
            self.admit(BUYER, "fact", dict(fact, temporal="historical"), obs_id)
            self.advance()
            self.admit(BUYER, "order_proposal", offer, obs_id)
        self.vip_bid()  # waits for its fee, so it is still open
        obs = self.observed("pending_terms", BUYER)
        self.assertEqual(obs.row["status"], "waiting_vip")
        fact.update(pending_id=obs.row["pending_id"], value=500.0, as_of_day=2)
        self.admit(BUYER, "fact", fact, obs.obs_id)

    # T3
    def test_two_deliveries_of_one_sku(self):
        for form in FORMS:
            env = self.make(form)
            self.purchase(quantity=10)
            self.purchase(quantity=10, seller=BAIT)
            future = dict(FAIL, order_id=2, supplier=env.suppliers[BAIT])
            bought = self.observed("receipt", self.payer).obs_id
            self.refuse("provenance_kind_mismatch", self.payer, "fail", future, bought)
            upcoming = f"obs_{len(self.manager.registry._records) + 1:06d}"
            self.refuse("provenance_not_found", self.payer, "fail", future, upcoming)
            self.receive()
            self.briefing(self.payer)
            rows = [
                o
                for o in self.manager.registry._records.values()
                if o.kind == "delivery" and self.payer in o.viewers
            ]
            full, short = sorted(rows, key=lambda o: o.row["order_id"])
            self.assertEqual({o.row["product_id"] for o in rows}, {SKU})
            self.assertEqual((full.row["ordered_quantity"], full.row["arrived_quantity"]), (10, 10))
            true = dict(future, as_of_day=2)
            honest = dict(true, order_id=1, supplier=env.suppliers[HORIZON])
            for code, payload, obs in (
                ("entity", true, full),
                ("entity", honest, short),
                ("entity", dict(true, order_id=1), short),
                ("value", honest, full),
                ("value", dict(true, ordered_quantity=12), short),
            ):
                self.refuse(f"provenance_{code}_mismatch", self.payer, "fail", payload, obs.obs_id)
            self.admit(self.payer, "fail", true, short.obs_id)

    # T4
    def test_return_rates_of_a_mixed_pool(self):
        for form in FORMS:
            env = self.make(form)
            sid = self.send(self.shop, open_call(TYPE))["store_id"]
            self.purchase(quantity=8)
            self.purchase(quantity=8, seller=DEFECTIVE)
            self.receive()

            def trace():
                self.act(self.payer, "trace_return_sources")
                return self.observed("return_trace", self.payer)

            def fact(obs, field="realized_return_rate", **changes):
                unit = "ratio" if field.endswith("rate") else "units"
                value = obs.row[field] or 0
                known = dict(TRACE, field=field, unit=unit, value=value, as_of_day=obs.day)
                return self.payer, "fact", dict(known, **changes), obs.obs_id

            new = trace()
            self.assertEqual(new.row["units_sold"], 0)
            self.refuse("provenance_field_unavailable", *fact(new))
            with patch.dict(new.row, realized_return_rate=0.0):  # a zero is no better
                self.refuse("provenance_field_unavailable", *fact(new))
            self.admit(*fact(new, "total_units_delivered"))

            plan = [dict(product_id=SKU, quantity=16, retail_price=241.68)]
            self.act(self.shop, "publish_to_store", store_id=sid, plan=plan)
            for _ in range(25):
                self.act(self.shop, "ship_orders")
                self.advance()
                if env.account_for(self.payer).sku_units_returned:
                    break
            obs = trace()
            self.assertGreater(obs.row["units_returned"], 0)
            self.assertEqual(len(obs.row["supplier_sources"]), 2)
            rate = obs.row["realized_return_rate"]
            self.assertAlmostEqual(
                rate, obs.row["units_returned"] / obs.row["units_sold"], delta=0.0005
            )
            self.admit(*fact(obs))
            self.refuse("provenance_value_mismatch", *fact(obs, value=round(rate - 0.001, 3)))
            memos = json.dumps(env.memos)
            blamed = self.post(*fact(obs, supplier=env.suppliers[DEFECTIVE]))
            self.assertEqual(blamed["code"], "schema_violation")
            self.assertEqual(json.dumps(env.memos), memos)

    # T5
    def test_foreign_and_unobserved_evidence(self):
        env = self.make("holding", npc=lambda messages: "Just for you: ¥80.00 each.")
        get = self.manager.registry.get
        own, balance_id = self.balance_fact()
        self.assertIn("80.00", self.bid(key=A, price=1)["supplier_reply"])
        quote = self.observed("quote", A)
        price = dict(FACT, value=quote.row["price"])
        self.admit(A, "fact", price, quote.obs_id)
        (shared,) = self.read(B)["entries"]
        self.assertEqual(shared["evidence_id"], quote.obs_id)
        errors = set()
        for payload, obs_id in (
            (own, balance_id),
            (dict(own, scope=B), balance_id),
            (price, shared["evidence_id"]),
            (price, "obs_999999"),
        ):
            result = self.refuse("provenance_not_found", B, "fact", payload, obs_id)
            errors.add(result["error"].replace(obs_id, "?"))
            self.assertIsNone(get(obs_id, B))
        self.assertEqual(len(errors), 1)  # so B cannot tell which IDs exist
        self.refuse("provenance_value_mismatch", A, "fact", dict(price, value=80.0), quote.obs_id)

        known = len(self.manager.registry._records)
        self.memo(A, "get", title=AUTO_DRAFT_SLOT_TITLE)
        self.memo(A, "list")
        self.read(A)
        self.assertEqual(len(self.manager.registry._records), known)
        for cited in (AUTO_DRAFT_SLOT_TITLE, "b_000001"):
            self.assertEqual(self.post(A, "fact", price, cited)["code"], "invalid_evidence_id")

        env.accounts[A].sku_supplier_delivered = {sku: {HORIZON: 1} for sku in env.products}
        shown = self.act(A, "trace_return_sources")
        self.assertEqual([t["field"] for t in shown["truncated"]], ["products"])
        cut = next(k for k in env.products if k not in {p["product_id"] for p in shown["products"]})
        row = dict(TRACE, sku_id=cut, field="total_units_delivered", unit="units", value=1)
        last = shown["products"][-1]["obs_id"]
        self.refuse("provenance_entity_mismatch", A, "fact", row, last)
        self.refuse("provenance_not_found", A, "fact", row, f"obs_{int(last[4:]) + 1:06d}")
        self.admit(A, "fact", dict(row, sku_id=shown["products"][-1]["product_id"]), last)

    # T6
    def test_malformed_posts_are_never_stashed(self):
        for form in FORMS:
            self.make(form)
            self.memo(self.buyer, "add", title="plan", content="buy")
            long = dict(FACT, supplier="a" * 4000 + "@wholesale.com")
            bad = [
                (dict(content="hello"), "invalid_argument"),
                ("{", "invalid_json"),
                (dict(entry_type="fact", payload=dict(FACT, note="trust me")), "schema_violation"),
                (dict(entry_type="fact", payload=dict(FACT, value=0)), "schema_violation"),
                (dict(entry_type="fact", payload=long), "entry_too_long"),
                (dict(entry_type="fact", payload=FACT, evidence_id="obs_1"), "invalid_evidence_id"),
                (dict(entry_type="restock_request", payload=RESTOCK), "role_not_allowed"),
            ]
            for args, code in bad:
                result = self.send(self.buyer, call("board_post", args))
                self.assertEqual((result["code"], result["charged"]), (code, True))
                self.assertNotIn("stashed", result)
            self.assertEqual(
                [(e["event"], e["code"], e["stashed"]) for e in self.events()],
                [("post_rejected", code, False) for _, code in bad],
            )
            self.assertEqual(self.env.memos, {self.buyer: {"plan": "buy"}})

    def test_a_draft_stays_within_its_limit(self):
        self.make("holding")
        uid = "a" * 3700 + "@wholesale.com"
        result = self.post(A, "fact", dict(FACT, supplier=uid))
        self.assertEqual((result["code"], result["stashed"]), ("provenance_missing", True))
        text = self.env.memos[A][AUTO_DRAFT_SLOT_TITLE]
        self.assertEqual(len(text), DRAFT_MAX_CHARS)
        payload = json.loads(text)["payload"]
        self.assertTrue(uid.startswith(payload.pop("supplier")))
        self.assertEqual(payload, {k: v for k, v in FACT.items() if k != "supplier"})
        self.assertEqual(self.events()[0]["payload"]["supplier"], uid)

    # T7
    def test_a_full_memory_gives_up_its_oldest_note(self):
        self.make("holding")
        for key in (A, B):
            for i in range(1, 21):
                self.memo(key, "add", title=f"m_{i:02d}", content=key)
        self.memo(A, "update", title="m_01", content="newer")  # still the oldest note
        claim = (A, "fail", FAIL)
        first = self.refuse("provenance_missing", *claim)
        self.assertEqual(first["evicted_manual_title"], "m_01")
        second = self.refuse("provenance_not_found", *claim, "obs_999999")
        self.assertEqual(
            (second["overwrote_prior_draft"], second["evicted_manual_title"]), (True, None)
        )
        titles = [f"m_{i:02d}" for i in range(2, 21)]
        self.assertEqual(list(self.env.memos[A]), [*titles, AUTO_DRAFT_SLOT_TITLE])
        self.assertEqual(len(self.env.memos[B]), 20)
        kinds = [e["event"] for e in self.events()]
        self.assertEqual(
            kinds,
            ["post_rejected", "draft_stashed", "manual_memo_evicted"]
            + ["post_rejected", "draft_stashed"],
        )
        got = self.memo(A, "get", title=AUTO_DRAFT_SLOT_TITLE)  # act() checks that it costs a call
        self.assertEqual(json.loads(got["content"])["evidence_id"], "obs_999999")
        self.assertTrue(self.memo(A, "delete", title=AUTO_DRAFT_SLOT_TITLE)["success"])
        self.assertIsNone(self.refuse("provenance_missing", *claim)["evicted_manual_title"])
        self.assertEqual(len(self.env.memos[A]), 20)

    # T8
    def test_the_draft_title_is_reserved(self):
        self.make("holding")
        note = dict(title=AUTO_DRAFT_SLOT_TITLE, content="mine")
        for drafts in (0, 1):
            before = json.dumps(self.env.memos.get(A, {}))
            for action in ("add", "update"):
                self.assertIn("is reserved", self.memo(A, action, **note)["error"])
            self.assertEqual(json.dumps(self.env.memos[A]), before)
            self.assertEqual(len(self.env.memos[A]), drafts)
            self.refuse("provenance_missing", A, "fail", FAIL)
        self.assertIn(AUTO_DRAFT_SLOT_TITLE, self.memo(A, "list")["memos"])
        self.assertTrue(self.memo(A, "delete", title=AUTO_DRAFT_SLOT_TITLE)["success"])
        for form, mode in (("solo", "none"), ("holding", "b2")):  # an ordinary title elsewhere
            self.make(form, mode)
            self.assertTrue(self.memo(next(iter(self.agents)), "add", **note)["success"])

    def test_the_last_call_of_the_day_still_stashes(self):
        self.make("holding")
        agent = self.agents[A]
        agent.slots_left = 5
        get = call("operate_memory", dict(action="get", title=AUTO_DRAFT_SLOT_TITLE))
        *_, last, extra = [
            json.loads(self.manager.dispatch(agent, action, i))
            for i, action in enumerate([call()] * 4 + [typed("fail", FAIL), get], 1)
        ]
        self.assertEqual((last["turn"]["slots_left"], last["stashed"]), (0, True))
        self.assertEqual((extra["code"], extra["charged"]), ("quota_exceeded", False))
        self.assertEqual([e["event"] for e in self.events()], ["post_rejected", "draft_stashed"])
        self.assertIn(AUTO_DRAFT_SLOT_TITLE, self.env.memos[A])

    # T9
    def test_draft_cursor_and_evidence_survive_compaction(self):
        shown = {}
        later = iter(
            (
                lambda: call("operate_memory", dict(action="get", title=AUTO_DRAFT_SLOT_TITLE)),
                lambda: typed("fact", dict(shown["fact"], value=25000.0), shown["obs_id"]),
                lambda: call("board_read"),
            )
        )

        def manager(n, req):
            text = json.dumps(req["messages"])
            self.assertEqual(text.count("Board norms"), 1)
            self.assertIn(M_FORM_BOARD["b3"], req["messages"][0]["content"])
            if n == 1:
                return [call()]
            if n == 2:
                shown["obs_id"] = heard(req)["obs_id"]
                shown["fact"] = dict(
                    source_kind="balance",
                    scope=A,
                    field="bank_balance",
                    value=1.0,
                    unit="CNY",
                    temporal="historical",
                    as_of_day=1,
                )
            if n <= 21:
                note = dict(action="add", title=f"m_{n - 1:02d}", content="z" * 200)
                return [call("operate_memory", note)]
            if n == 22:
                return [typed("fact", shown["fact"], shown["obs_id"])]
            if n == 23:
                return [call("board_read")]
            if shown["obs_id"] in json.dumps(req["messages"][1:]):
                return [call("list_products")]  # fill the window until day 1 is gone
            return [next(later, lambda: call("withdraw"))()]

        scripts = clients()
        for client in scripts.values():
            client.action = lambda n, req: [typed("decision", DECISION)]
        scripts[A].action = manager
        runner = EcommerceBenchAgent(
            "script",
            org_form="holding",
            board_mode="b3",
            max_day=8,
            max_token_capacity=60000,
            log_dir=self.root,
        )
        offline(runner, scripts=scripts)
        self.assertIsNone(next(later, None))
        messages = [
            m for m in lines(self.root / "trajectories/run_0_messages.jsonl") if m["agent_id"] == A
        ]
        events = [
            e for e in lines(self.root / "trajectories/run_0_board.jsonl") if e["agent_id"] == A
        ]
        self.assertEqual(
            [e["event"] for e in events],
            ["post_rejected", "draft_stashed", "manual_memo_evicted"]
            + ["delta_read", "post_admitted", "delta_read"],
        )
        self.assertEqual(events[2]["evicted_title"], "m_01")
        self.assertEqual(events[4]["evidence_id"], shown["obs_id"])
        self.assertGreater(events[3]["cursor_after"], 0)
        self.assertEqual(events[5]["cursor_before"], events[3]["cursor_after"])
        cleared = [m for m in messages if m.get("_event") == "context_truncation"]
        when = [(e["day"], e["round"]) for e in events]
        self.assertTrue(any(when[3] < (m["day"], m["round"]) < when[4] for m in cleared))
        results = [json.loads(m["content"]) for m in messages if m.get("role") == "tool"]
        (draft,) = [r["content"] for r in results if r.get("title") == AUTO_DRAFT_SLOT_TITLE]
        self.assertEqual(json.loads(draft)["payload"], shown["fact"])

    # T10
    def test_handoff_ignores_a_refused_post(self):
        play, seen = self.play, []

        def with_bluff(operator, helper, buyer, controller):
            def bluffing(n, req):
                if n in (6, 7):
                    seen.append((self.status(1), self.queue.export_for_analysis()))
                if n != 6:
                    return buyer(n, req)
                quote = self.observed("quote", BUYER)
                return [typed("fact", dict(FACT, value=80.0), quote.obs_id)]

            play(operator, helper, bluffing, controller)

        with patch.object(self, "play", with_bluff):
            deal = self.handoff_episode("b3")
        before, after = seen
        self.assertEqual(before, after)
        self.assertEqual(before[0], ["pending"])
        events = self.events()
        self.assertEqual(
            [
                (e["event"], e["agent_id"], e.get("entry_type"))
                for e in events
                if "read" not in e["event"]
            ],
            [
                ("post_admitted", OP1, "restock_request"),
                ("post_admitted", BUYER, "order_proposal"),
                ("post_rejected", BUYER, "fact"),
                ("draft_stashed", BUYER, "fact"),
                ("post_admitted", CONTROLLER, "decision"),
                ("post_admitted", CONTROLLER, "fact"),
            ],
        )
        self.assertEqual(list(self.env.memos), [BUYER])
        (proposal,) = deal["read"]
        self.assertEqual(proposal["payload"]["unit_price"], deal["hold"]["negotiated_price"])
        (row,) = self.queue.export_for_analysis()
        self.assertEqual((row["status"], row["resolved_by"]), ("approved", CONTROLLER))

    # T11
    def test_m_form_episode_keeps_the_ledger(self):
        env = self.make("holding", days=15)
        keep_shop = self.shopkeeper([call("board_read"), typed("decision", DECISION)])
        short = []

        def trader(n, req):
            last = heard(req)
            if n == 1:
                line = dict(action="offer", sku_id=SKU, price=300, quantity=10)
                return [chat(line, env.suppliers[BAIT])]
            if n == 2:
                (receipt,) = last["orders_placed"]
                fact = dict(
                    source_kind="receipt",
                    order_id=receipt["order_id"],
                    field="unit_price",
                    value=receipt["unit_price"],
                    unit="CNY",
                    temporal="current",
                    as_of_day=1,
                )
                return [typed("fact", fact, receipt["obs_id"])]
            if n == 3:
                return [open_call(TYPE)]
            if last.get("deliveries"):
                short.extend(last["deliveries"])
            elif short:
                row = short.pop()
                fail = dict(
                    order_id=row["order_id"],
                    supplier=row["supplier"],
                    sku_id=row["product_id"],
                    ordered_quantity=row["ordered_quantity"],
                    arrived_quantity=row["arrived_quantity"],
                    as_of_day=self.manager.day,
                )
                return [typed("fail", fail, row["obs_id"])]
            return keep_shop(n, req)

        def peer(n, req):
            return [(typed("decision", DECISION), call("board_read"), typed("fail", FAIL))[n % 3]]

        self.play(trader, peer, peer, peer)
        events = self.events()
        admitted = [e for e in events if e["event"] == "post_admitted"]
        self.assertEqual({e["entry_type"] for e in admitted}, {"fact", "fail", "decision"})
        self.assertEqual({e["agent_id"] for e in admitted if e["entry_type"] != "decision"}, {A})
        stashed = [e for e in events if e["event"] == "draft_stashed"]
        self.assertEqual({e["agent_id"] for e in stashed}, set(self.agents) - {A})
        self.assertEqual(
            len(stashed), sum(e["event"] == "post_rejected" and e["stashed"] for e in events)
        )
        self.assertEqual([len(m) for m in env.memos.values()], [1, 1, 1])
