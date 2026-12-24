"""Offline gates for Spec 06, the typed board, in both team forms.

TypedBoardCase holds the scenario builders. They take board_mode, so later modes can replay them.
"""

import csv
import itertools
import json
import re
import sys
from pathlib import Path
from unittest.mock import patch

import run
from agent.coordinator import run_episode
from agent.ecommerce_agent import EcommerceBenchAgent
from agent.observations import ROW_FIELDS
from agent.prompts import M_FORM_BOARD, U_FORM_BOARD
from board import BOARD_READ_ENVELOPE_CHARS
from board.schema import (
    ENTRY_TYPES,
    FACT_FIELDS,
    FIELD_TO_SOURCE,
    SKU_RE,
    STORE_TYPES,
    SUPPLIER_RE,
    validate_b2_post,
)
from tests.test_mform_isolated_budgets import HORIZON, M_FORM_IDS, SKU, TYPE, A, B, C, D
from tests.test_mform_isolated_budgets import opening as open_call
from tests.test_multi_agent_env import Script, call, chat, count, lines, supplier
from tests.test_uform_order_gate import BUYER, CONTROLLER, OP1, OP2, OrderGateCase
from tools import BOARD_TOOLS, BoardPost
from tools.ecommerce_env import U_FORM_ROSTER

FORMS = ("holding", "u-form")
BAIT = "Elite Distribution"  # delivers fewer units than ordered
SELLER = "horizonmart@wholesale.com"
FACT = dict(
    source_kind="quote",
    supplier=SELLER,
    sku_id=SKU,
    field="price",
    value=229.41,
    unit="CNY",
    temporal="historical",
    as_of_day=1,
)
TRACE = dict(
    source_kind="return_trace",
    sku_id=SKU,
    field="realized_return_rate",
    value=0.125,
    unit="ratio",
    temporal="historical",
    as_of_day=1,
)
FAIL = dict(
    order_id=999, supplier=SELLER, sku_id=SKU, ordered_quantity=10, arrived_quantity=6, as_of_day=1
)
RESTOCK = dict(sku_id=SKU, target_quantity=4)
PROPOSAL = dict(
    supplier=SELLER,
    sku_id=SKU,
    unit_price=80.0,
    quantity=4,
    quantity_basis="intent",
    as_of_day=1,
)
DECISION = dict(action="proceed", target_kind="pending_payment", target_id="pay_000001")
SHOWN = {  # source_kind -> entity keys, {field: unit}
    "quote": (("supplier", "sku_id"), {"price": "CNY"}),
    "balance": (("scope",), dict.fromkeys(ROW_FIELDS["balance"], "CNY")),
    "warehouse": (("sku_id",), {"quantity": "units", "purchase_price": "CNY"}),
    "return_trace": (
        ("sku_id",),
        {
            "total_units_delivered": "units",
            "units_sold": "units",
            "units_returned": "units",
            "realized_return_rate": "ratio",
            "natural_baseline_return_rate": "ratio",
        },
    ),
    "pending_terms": (
        ("pending_id",),
        {"negotiated_price": "CNY", "executable_charge": "CNY", "quantity": "units"},
    ),
    "receipt": (
        ("order_id",),
        {"unit_price": "CNY", "charged_total": "CNY", "quantity": "units"},
    ),
}


def without(payload, key):
    return {k: v for k, v in payload.items() if k != key}


def heard(req):
    """The result of the agent's previous call, or its briefing."""
    text = req["messages"][-1]["content"]
    return json.loads(text.removeprefix("START OF DAY\n"))


def typed(entry_type, payload, evidence_id=None):
    cited = {} if evidence_id is None else {"evidence_id": evidence_id}
    return call("board_post", dict(entry_type=entry_type, payload=payload, **cited))


class TypedBoardCase(OrderGateCase):
    def make(self, form="u-form", board_mode="b2", **options):
        super().make(form, board_mode=board_mode, **options)
        self.log_path = self.root / f"trajectories/run_{self.index - 1}_board.jsonl"
        u_form = form == "u-form"
        self.shop, self.buyer, self.payer = (OP1, BUYER, CONTROLLER) if u_form else (A, A, A)
        self.peer = CONTROLLER if u_form else B  # never sees the buyer's quotes
        return self.env

    def events(self):
        return lines(self.log_path)

    def post(self, key, entry_type, payload, evidence_id=None):
        return self.send(key, typed(entry_type, payload, evidence_id))

    def read(self, key, **args):
        return self.act(key, "board_read", **args)

    def observed(self, kind, key):
        """The newest observation of this kind the agent was shown."""
        records = self.manager.registry._records.values()
        return [o for o in records if o.kind == kind and key in o.viewers][-1]

    def purchase(self, **terms):
        held = self.bid(key=self.buyer, **terms)
        if self.queue:
            self.decide(int(held["pending_payment"]["pending_id"][4:]))

    def receive(self):
        """Have every open delivery arrive at the next day's start."""
        for row in self.env.account_for(self.buyer).pending_deliveries:
            row["arrival_time"] = self.env.current_time
        self.advance()

    def launch(self, form, board_mode, log_dir, action):
        """Start a one-day run from the command line, with scripted clients."""
        roster = [k for k, _ in U_FORM_ROSTER] if form == "u-form" else M_FORM_IDS
        options = dict(supplier_llm=supplier, count_tokens=count)
        options["clients"] = {k: Script(action) for k in roster}
        original = EcommerceBenchAgent.run
        argv = ["run.py", "--model", "script", "--max-days", "1", "--log-dir", str(log_dir)]
        with (
            patch.object(sys, "argv", [*argv, "--org-form", form, "--board-mode", board_mode]),
            patch.object(
                EcommerceBenchAgent, "run", lambda agent, job: original(agent, job, **options)
            ),
            patch("run.print"),
            patch("run.logging.basicConfig"),
        ):
            return run.main()

    def true_claims(self, form, board_mode="b2"):
        """Trade for a day, then state every fact the agents were shown, citing its obs_id."""
        env = self.make(form, board_mode)
        sid = self.send(self.shop, open_call(TYPE))["store_id"]
        self.purchase(quantity=10)
        self.purchase(quantity=10, seller=BAIT)
        self.receive()
        self.briefing(self.payer)
        self.sale(self.shop, sid)
        self.act(self.buyer, "check_warehouse")
        self.bid(key=self.buyer)  # bought at once in Holding, still on hold in U-Form
        self.act(self.payer, "trace_return_sources")
        self.act(self.payer, "check_balance")
        owners = dict(
            quote=self.buyer,
            balance=self.payer,
            warehouse=self.buyer,
            return_trace=self.payer,
            receipt=self.payer,
        )
        if self.queue:
            owners["pending_terms"] = self.buyer
        seen = {kind: self.observed(kind, key) for kind, key in owners.items()}
        claims = []

        def claim(obs, entry_type, **payload):
            payload["as_of_day"] = obs.day
            key = obs.viewers[0]
            claims.append(
                dict(key=key, entry_type=entry_type, payload=payload, evidence_id=obs.obs_id)
            )

        for kind, obs in seen.items():
            row = obs.row
            entity, units = SHOWN[kind]
            known = dict(
                row,
                scope=env.account_for(owners[kind]).account_id,
                sku_id=row.get("sku_id", row.get("product_id")),
            )
            for field, unit in units.items():
                claim(
                    obs,
                    "fact",
                    source_kind=kind,
                    **{name: known[name] for name in entity},
                    field=field,
                    value=row[field],
                    unit=unit,
                    temporal="current" if obs.day == self.manager.day else "historical",
                )
        short = self.observed("delivery", self.payer)
        row = short.row
        claim(
            short,
            "fail",
            order_id=row["order_id"],
            supplier=row["supplier"],
            sku_id=row["product_id"],
            ordered_quantity=row["ordered_quantity"],
            arrived_quantity=row["arrived_quantity"],
        )
        for basis, kind, price, extra in (
            ("intent", "quote", "price", ()),
            ("pending_order", "pending_terms", "negotiated_price", ("pending_id", "quantity")),
            ("receipt", "receipt", "unit_price", ("order_id", "quantity")),
        ):
            if kind in seen:
                row = seen[kind].row
                claim(
                    seen[kind],
                    "order_proposal",
                    supplier=row["supplier"],
                    sku_id=row["sku_id"],
                    unit_price=row[price],
                    quantity_basis=basis,
                    **{"quantity": 25, **{name: row[name] for name in extra}},
                )
        if self.queue:
            restock = dict(RESTOCK, store_id=sid)
            claims.append(dict(key=self.shop, entry_type="restock_request", payload=RESTOCK))
            claims.append(dict(key=self.shop, entry_type="restock_request", payload=restock))
        for action, target_kind, target_id in (
            ("ack", "entry", "b_000001"),
            ("proceed", "pending_payment", "pay_000003"),
            ("avoid", "supplier", env.suppliers[BAIT]),
            ("review", "sku", SKU),
            ("hold", "store_type", "fashion"),
        ):
            payload = dict(action=action, target_kind=target_kind, target_id=target_id)
            claims.append(dict(key=self.peer, entry_type="decision", payload=payload))
        return claims

    def wrong_claims(self, form, board_mode="b2"):
        """Well-formed claims with exactly one flaw each, keyed by that flaw."""
        env = self.make(form, board_mode)
        self.purchase()
        self.receive()
        self.act(self.payer, "trace_return_sources")
        self.bid(key=self.buyer, price=1)  # draws a counter-offer
        self.act(self.payer, "check_balance")
        quote = self.observed("quote", self.buyer)
        trace = self.observed("return_trace", self.payer)
        balance = self.observed("balance", self.payer)
        self.purchase()  # so the balance above is out of date
        today = self.manager.day
        now = dict(temporal="current", as_of_day=today)
        price = dict(FACT, value=quote.row["price"], **now)
        proposal = dict(PROPOSAL, as_of_day=today)
        fail = dict(FAIL, as_of_day=today)
        unsold = dict(TRACE, value=0.0, **now)
        stale = dict(
            source_kind="balance",
            scope=env.account_for(self.payer).account_id,
            field="bank_balance",
            value=balance.row["bank_balance"],
            unit="CNY",
            **now,
        )
        return {
            flaw: dict(key=key, entry_type=entry_type, payload=payload, evidence_id=evidence_id)
            for flaw, key, entry_type, payload, evidence_id in (
                ("altered_quote", self.buyer, "fact", dict(price, value=80.0), quote.obs_id),
                ("unknown_evidence", self.buyer, "fail", fail, "obs_999999"),
                ("no_evidence", self.buyer, "fail", fail, None),
                ("altered_proposal", self.buyer, "order_proposal", proposal, quote.obs_id),
                ("sibling_evidence", self.peer, "fact", price, quote.obs_id),
                ("unsold_rate", self.payer, "fact", unsold, trace.obs_id),
                ("stale_balance", self.payer, "fact", stale, balance.obs_id),
            )
        }

    def play(self, *actions):
        """Run scripted agents to the end, with the ledger checked after every day."""
        for agent, action in zip(self.agents.values(), actions, strict=True):
            agent.client.action = action
        close = self.manager.end_day

        def end_day():
            close()
            self.audit()

        self.manager.end_day = end_day
        self.assertEqual(run_episode(list(self.agents.values()), self.manager), "max_days_reached")
        self.env._finalize_pipeline()
        self.audit()
        for name in ("procurement", "shipping", "revenue_net"):
            self.assertGreater(self.env.totals()["_ledger"][name], 0)

    def shopkeeper(self, idle):
        """List what arrives, ship what sells, and otherwise do the idle calls in turn."""

        def action(n, req):
            if stock := heard(req).get("deliveries"):
                units = stock[0]["arrived_quantity"]
                plan = [dict(product_id=SKU, quantity=units, retail_price=241.68)]
                return [call("publish_to_store", dict(store_id="store_001", plan=plan))]
            return [[call("ship_orders"), *idle][n % (len(idle) + 1)]]

        return action

    def handoff_episode(self, board_mode="b2"):
        """U-Form from restock request to sale. Each step uses only what the agent has read."""
        self.make("u-form", board_mode, days=25)
        deal = {}
        keep_shop = self.shopkeeper([call("board_read"), call("check_store_status")])

        def operator(n, req):
            if n == 1:
                return [open_call(TYPE)]
            if n == 2:
                return [typed("restock_request", dict(RESTOCK, store_id="store_001"))]
            return keep_shop(n, req)

        def buyer(n, req):
            last = heard(req)
            if n == 3:
                (request,) = last["entries"]
                deal.update(request["payload"], supplier=self.env.suppliers[HORIZON])
                line = dict(sku_id=deal["sku_id"], quantity=deal["target_quantity"])
                return [chat(dict(line, action="offer", price=1), deal["supplier"])]
            if n == 4:
                (quote,) = last["negotiation_responses"]
                deal["price"] = quote["price"]
                terms = dict(
                    supplier=deal["supplier"],
                    sku_id=deal["sku_id"],
                    unit_price=quote["price"],
                    quantity=deal["target_quantity"],
                    quantity_basis="intent",
                    as_of_day=1,
                )
                return [typed("order_proposal", terms, quote["obs_id"])]
            if n == 5:
                line = dict(sku_id=deal["sku_id"], quantity=deal["target_quantity"])
                return [chat(dict(line, action="accept", price=deal["price"]), deal["supplier"])]
            return [call("board_read")]

        def controller(n, req):
            last = heard(req)
            if n == 7:
                deal["read"] = [e for e in last["entries"] if e["entry_type"] == "order_proposal"]
                return [call("check_pending_payments")]
            if n == 8:
                (deal["hold"],) = last["pending_payments"]
                return [typed("decision", dict(DECISION, target_id=deal["hold"]["pending_id"]))]
            if n == 9:
                args = dict(pending_id=deal["hold"]["pending_id"], decision="approve")
                return [call("decide_payment", args)]
            if n == 10:
                receipt = last["receipt"]
                fact = dict(
                    source_kind="receipt",
                    order_id=receipt["order_id"],
                    field="charged_total",
                    value=receipt["charged_total"],
                    unit="CNY",
                    temporal="current",
                    as_of_day=2,
                )
                return [typed("fact", fact, receipt["obs_id"])]
            return [call("board_read") if n == 6 else call("withdraw")]

        self.play(operator, lambda n, req: [call("board_read")], buyer, controller)
        return deal


class TypedBoardTests(TypedBoardCase):
    # T1
    def test_launch_and_schema_parity(self):
        offered = set()

        def main(form, log_dir):
            norms = {"holding": M_FORM_BOARD, "u-form": U_FORM_BOARD}.get(form, {}).get("b2")

            def check(n, req):
                prompt = req["messages"][0]["content"]
                self.assertEqual(json.dumps(req["messages"]).count("Board norms"), 1)
                self.assertIn(norms, prompt)
                self.assertNotRegex(prompt, "open-prose|unverified prose|free-form text")
                offered.add(json.dumps([t for t in req["tools"] if t["name"] in BOARD_TOOLS]))
                return [call("board_read")]

            return self.launch(form, "b2", log_dir, check)

        for form, cell in zip(FORMS, ("Holding × B2", "U-Form × B2")):
            self.assertEqual(main(form, self.root / form), 0)
            meta = json.loads((self.root / form / "metrics/run_0_metadata.json").read_text())
            self.assertEqual((meta["cell"], meta["board_mode"]), (cell, "b2"))
            events = lines(self.root / form / "trajectories/run_0_board.jsonl")
            self.assertEqual([e["event"] for e in events], ["delta_read"] * 20)
        (tools,) = offered
        post, _ = json.loads(tools)
        self.assertEqual(post["parameters"]["required"], ["entry_type", "payload"])
        self.assertEqual(post["parameters"]["properties"]["entry_type"]["enum"], list(ENTRY_TYPES))
        self.assertEqual(BoardPost.get_info("b3"), BoardPost.get_info("b2"))
        nowhere = self.root / "nowhere"
        with self.assertRaisesRegex(ValueError, "Solo runs require"):
            main("solo", nowhere)
        self.assertFalse(nowhere.exists())

    def test_the_instructions_give_the_exact_format(self):
        forms = ((M_FORM_BOARD, "store_manager"), (U_FORM_BOARD, "store_operator"))
        for (boards, role), mode in itertools.product(forms, ("b2", "b3")):
            text, u_form, shown = boards[mode], boards is U_FORM_BOARD, set()
            for line in text.splitlines():
                if head := re.match(r"- `(\w+)`", line):
                    kind = head[1]
                for example in re.findall(r"`(\{.*?\})`", line):
                    args = dict(entry_type=kind, payload=json.loads(example))
                    validate_b2_post(args, author_role=role, max_day=2)
                    shown.add(kind)
            self.assertEqual(set(ENTRY_TYPES) - shown, set() if u_form else {"restock_request"})
            self.assertEqual("pay_" in text, u_form)
            for source, fields in FACT_FIELDS.items():
                rows = re.findall(rf"  - `{source}`.*", text)
                self.assertEqual(len(rows), u_form or source != "pending_terms")
                for name in (*FIELD_TO_SOURCE["fact", source][1], *fields) if rows else ():
                    self.assertIn(f"`{name}`", rows[0])

    def test_the_contract_matches_the_simulator(self):
        env = self.make()
        self.assertTrue(all(SKU_RE.fullmatch(sku) for sku in env.products))
        self.assertTrue(all(SUPPLIER_RE.fullmatch(uid) for uid in env.suppliers.values()))
        path = Path(run.__file__).parent / "data/store_types.csv"
        with path.open(encoding="utf-8-sig") as fp:
            self.assertEqual({r["store_type_id"] for r in csv.DictReader(fp)}, STORE_TYPES)

    # T2
    def test_every_record_type_round_trips(self):
        for form in FORMS:
            claims = self.true_claims(form)
            variants = set()
            for claim in claims:
                receipt = self.post(**claim)
                self.assertTrue(receipt.get("success"), (claim, receipt))
                self.assertEqual(receipt["entry_type"], claim["entry_type"])
                if evidence_id := claim.get("evidence_id"):
                    payload = claim["payload"]
                    variant = payload.get("source_kind") or payload.get("quantity_basis")
                    variants.add((claim["entry_type"], variant))
                    kind, fields = FIELD_TO_SOURCE[claim["entry_type"], variant]
                    obs = self.manager.registry.get(evidence_id, claim["key"])
                    self.assertEqual((obs.kind, obs.day), (kind, payload["as_of_day"]))
                    backed = {k: obs.row[name] for k, name in fields.items() if name}
                    self.assertLessEqual(backed.items(), payload.items())
            held = {("fact", "pending_terms"), ("order_proposal", "pending_order")}
            self.assertEqual(
                variants, set(FIELD_TO_SOURCE) - (held if form == "holding" else set())
            )
            types = {claim["entry_type"] for claim in claims}
            self.assertEqual(
                types, set(ENTRY_TYPES) - ({"restock_request"} if form == "holding" else set())
            )
            sent = [(c["key"], c["entry_type"], c["payload"], c.get("evidence_id")) for c in claims]
            log = self.read(self.peer, mode="history", limit=50)["entries"]
            self.assertEqual(
                [
                    (e["author_id"], e["entry_type"], e["payload"], e.get("evidence_id"))
                    for e in log
                ],
                sent,
            )
            self.assertFalse(any("content" in e for e in log))
            audited = [e for e in self.events() if e["event"] == "post_admitted"]
            self.assertEqual(
                [(e["agent_id"], e["entry_type"], e["payload"], e["evidence_id"]) for e in audited],
                sent,
            )
            self.assertTrue(all(0 < e["serialized_chars"] < 4096 for e in audited))

    def test_numbers_are_stored_at_displayed_precision(self):
        sold = dict(TRACE, field="units_sold", unit="units")
        for payload, value, stored in (
            (FACT, 0.01, 0.01),
            (FACT, 1_000_000, 1_000_000.0),
            (FACT, 0.1 + 0.2, 0.3),
            (TRACE, 1, 1.0),
            (sold, 0, 0),
        ):
            args = dict(entry_type="fact", payload=dict(payload, value=value))
            clean = validate_b2_post(args, author_role="solo", max_day=1)["payload"]["value"]
            self.assertEqual((clean, type(clean)), (stored, type(stored)))

    # T3
    def test_malformed_posts_are_refused(self):
        wrong = "schema_violation"
        huge = "a" * 5000 + "@wholesale.com"
        backed = dict(PROPOSAL, quantity_basis="pending_order", pending_id="pay_000001")
        bad = [
            ("fact", dict(FACT, note="trust me"), wrong, "unknown field 'note'"),
            ("fail", dict(FAIL, reason="late"), wrong, "unknown field 'reason'"),
            ("decision", dict(DECISION, rationale="cheap"), wrong, "unknown field 'rationale'"),
            ("decision", dict(DECISION, quantity=5), wrong, "unknown field 'quantity'"),
            ("fact", dict(TRACE, supplier=SELLER), wrong, "unknown field 'supplier'"),
            ("fact", {}, wrong, "missing required field 'source_kind'"),
            ("fact", without(FACT, "supplier"), wrong, "missing required field 'supplier'"),
            ("fact", without(FACT, "temporal"), wrong, "missing required field 'temporal'"),
            ("fact", dict(FACT, source_kind="rumour"), wrong, "source_kind must be one of"),
            ("fact", dict(FACT, source_kind=["quote"]), wrong, "source_kind must be one of"),
            ("fact", dict(FACT, field="quantity"), wrong, "field must be one of ['price']"),
            ("fact", dict(FACT, unit="USD"), wrong, "unit must be one of ['CNY']"),
            ("fact", dict(FACT, temporal="future"), wrong, "temporal must be one of"),
            ("fact", dict(FACT, value=True), wrong, "value must be a number"),
            ("fact", dict(FACT, value="229.41"), wrong, "value must be a number"),
            ("fact", dict(FACT, value=None), wrong, "value must be a number"),
            ("fact", dict(FACT, value=0), wrong, "value must be a number"),
            ("fact", dict(FACT, value=1_000_000.01), wrong, "value must be a number"),
            ("fact", dict(FACT, value=10**400), wrong, "value must be a number"),
            ("fact", dict(FACT, value=12.345), wrong, "at most 2 decimals"),
            ("fact", dict(TRACE, value=0.12345), wrong, "at most 3 decimals"),
            ("fact", dict(TRACE, value=1.001), wrong, "from 0 to 1"),
            ("fact", dict(FACT, as_of_day=3), wrong, "as_of_day must be a whole number"),
            ("fact", dict(FACT, as_of_day=0), wrong, "as_of_day must be a whole number"),
            ("fact", dict(FACT, as_of_day=1.0), wrong, "as_of_day must be a whole number"),
            ("fact", dict(FACT, temporal="current"), wrong, "current fact must have as_of_day 2"),
            ("fact", dict(FACT, sku_id=SKU.upper()), wrong, "sku_id must match"),
            ("fact", dict(FACT, sku_id=SKU + "\n"), wrong, "sku_id must match"),
            ("fact", dict(FACT, sku_id=5), wrong, "sku_id must match"),
            ("fact", dict(FACT, supplier=".sup-0001@wholesale.com"), wrong, "supplier must match"),
            ("fact", dict(FACT, supplier=HORIZON), wrong, "supplier must match"),
            ("fail", dict(FAIL, arrived_quantity=10), wrong, "arrived_quantity < ordered"),
            ("fail", dict(FAIL, arrived_quantity=11), wrong, "arrived_quantity < ordered"),
            ("fail", dict(FAIL, ordered_quantity=True), wrong, "ordered_quantity must be a whole"),
            ("fail", dict(FAIL, order_id="1"), wrong, "order_id must be a whole"),
            ("fail", dict(FAIL, as_of_day=3), wrong, "as_of_day must be a whole number"),
            ("order_proposal", dict(PROPOSAL, unit_price=12.345), wrong, "at most 2 decimals"),
            ("order_proposal", dict(PROPOSAL, quantity=0), wrong, "quantity must be a whole"),
            ("order_proposal", dict(PROPOSAL, quantity=4.0), wrong, "quantity must be a whole"),
            ("order_proposal", dict(PROPOSAL, pending_id="pay_000001"), wrong, "unknown field"),
            (
                "order_proposal",
                dict(backed, order_id=1),
                wrong,
                "quantity_basis, pending_id, as_of",
            ),
            ("order_proposal", without(backed, "pending_id"), wrong, "field 'pending_id'; this"),
            ("order_proposal", dict(backed, pending_id="pay_1"), wrong, "pending_id must match"),
            ("order_proposal", dict(backed, pending_id="pay_00000２"), wrong, "pending_id must"),
            ("order_proposal", dict(PROPOSAL, as_of_day=3), wrong, "as_of_day must be a whole"),
            ("decision", dict(DECISION, action="buy"), wrong, "action must be one of"),
            ("decision", dict(DECISION, target_kind="order"), wrong, "target_kind must be one of"),
            ("decision", dict(DECISION, target_id="b_000001"), wrong, "target_id must match"),
            ("decision", dict(DECISION, target_kind="store_type"), wrong, "target_id must be one"),
            ("fact", dict(FACT, supplier=huge), "entry_too_long", "exceeds 4096"),
        ]
        operator_only = [
            ("restock_request", dict(RESTOCK, target_quantity=0), wrong, "target_quantity must be"),
            ("restock_request", dict(RESTOCK, store_id="store_1"), wrong, "store_id must match"),
            ("restock_request", dict(RESTOCK, note="soon"), wrong, "unknown field 'note'"),
        ]
        cited = [
            dict(entry_type="fact", payload=FACT, evidence_id=e)
            for e in ("obs_1", "", "quote_01", "obs_000001\n", "OBS_000001", "obs_00000１")
        ]
        fact = dict(entry_type="fact", payload=FACT)
        outer = [
            (dict(content="hello"), "invalid_argument", "unknown field 'content'", None),
            (dict(content=" "), "invalid_argument", "unknown field 'content'", None),
            (dict(fact, note="trust me"), "invalid_argument", "unknown field 'note'", "fact"),
            (dict(fact, payload="price is 80"), "invalid_argument", "expected object", "fact"),
            (dict(fact, entry_type="rumour"), "invalid_argument", "must be one of", None),
            (dict(fact, entry_type=["fact"]), "invalid_argument", "expected string", None),
            (dict(entry_type="fact"), "invalid_argument", "missing required field", "fact"),
            (dict(fact, evidence_id=7), "invalid_argument", "expected string", "fact"),
            ("{", "invalid_json", "not valid JSON", None),
            (json.dumps(fact).replace("229.41", "NaN"), "invalid_json", "NaN", "fact"),
            (json.dumps(fact).replace("229.41", "1e999"), wrong, "value must be", "fact"),
            *((args, "invalid_evidence_id", "must match 'obs_000001'", "fact") for args in cited),
        ]
        for form in FORMS:
            self.make(form)
            self.advance()  # so that a past day exists
            rows = bad + (operator_only if form == "u-form" else [])
            cases = [
                (dict(entry_type=kind, payload=payload), code, why, kind)
                for kind, payload, code, why in rows
            ]
            for args, code, why, kind in cases + outer:
                with self.subTest(form=form, args=str(args)[:200]):
                    result = self.send(self.shop, call("board_post", args))
                    self.assertEqual((result.get("code"), result.get("charged")), (code, True))
                    self.assertIn(why, result["error"])
                    event = self.events()[-1]
                    self.assertEqual(
                        (event["event"], event["code"], event["reason"], event["entry_type"]),
                        ("post_rejected", code, result["error"], kind),
                    )
                    self.assertFalse(event["stashed"])
            self.assertEqual(len(self.events()), len(cases + outer))
            self.assertEqual(self.env.board.high_water_seq(), 0)

    # T4
    def test_only_operators_request_restock(self):
        for form, refused in (("u-form", (BUYER, CONTROLLER)), ("holding", M_FORM_IDS)):
            self.make(form)
            for key in refused:
                # The role is checked first, so the other mistakes go unmentioned.
                for payload, evidence_id in ((RESTOCK, None), ({"note": "x"}, "bad")):
                    result = self.post(key, "restock_request", payload, evidence_id)
                    self.assertEqual(
                        (result["code"], result["charged"]), ("role_not_allowed", True)
                    )
            events = self.events()
            self.assertEqual({e["code"] for e in events}, {"role_not_allowed"})
            self.assertEqual({e["entry_type"] for e in events}, {"restock_request"})
            self.assertEqual(self.env.board.high_water_seq(), 0)
        self.make()
        for key in (OP1, OP2):
            self.assertTrue(self.post(key, "restock_request", RESTOCK)["success"])

    # T5
    def test_wrong_but_well_formed_claims_pass(self):
        for form in FORMS:
            claims = self.wrong_claims(form)
            get = self.manager.registry.get
            for flaw in ("altered_quote", "altered_proposal"):
                claim = claims[flaw]
                self.assertNotEqual(get(claim["evidence_id"], claim["key"]).row["price"], 80.0)
            for flaw in ("unknown_evidence", "sibling_evidence"):
                self.assertIsNone(get(claims[flaw]["evidence_id"], claims[flaw]["key"]))
            unsold = claims["unsold_rate"]
            row = get(unsold["evidence_id"], unsold["key"]).row
            self.assertEqual((row["units_sold"], row["realized_return_rate"]), (0, None))
            stale = claims["stale_balance"]["payload"]
            self.assertLess(self.env.account_for(self.payer).bank_balance, stale["value"])
            for flaw, claim in claims.items():
                with self.subTest(form=form, flaw=flaw):
                    self.assertTrue(self.post(**claim).get("success"))
            self.assertEqual(
                [(e["event"], e["payload"], e["evidence_id"]) for e in self.events()],
                [("post_admitted", c["payload"], c["evidence_id"]) for c in claims.values()],
            )

    # T6
    def test_posts_never_touch_the_payment_queue(self):
        env = self.make()
        self.bid()

        def books():
            km = env.kernel_managers[BUYER]
            return (
                self.queue.export_for_analysis(),
                dict(self.queue._active),
                env.totals(),
                (env.next_order_id, dict(env.supplier_order_count), len(env.operations)),
                (km.pending_snapshot(HORIZON, SKU), km.cycle(HORIZON, SKU), self.state()),
            )

        before = books()
        backed = dict(PROPOSAL, quantity_basis="pending_order", pending_id="pay_000001")
        for key in self.agents:
            self.assertTrue(self.post(key, "decision", DECISION)["success"])
            self.assertTrue(self.post(key, "order_proposal", PROPOSAL)["success"])
            self.assertTrue(self.post(key, "order_proposal", backed)["success"])
        self.assertEqual(books(), before)
        self.assertEqual(self.status(1), ["pending"])
        self.assert_unpaid()
        self.assertTrue(self.decide(1)["approved"])

    # T7
    def test_long_backlog_and_cursor_match_b1(self):
        self.make("holding")
        for i in range(30):
            uid = f"{i + 1:02d}" + "x" * 1600 + "@wholesale.com"
            payload = dict(action="review", target_kind="supplier", target_id=uid)
            self.assertTrue(self.post(M_FORM_IDS[i % 3], "decision", payload)["success"])
        numbers = [f"b_{n:06d}" for n in range(1, 31)]

        def seen(result):
            return [e["entry_id"] for e in result["entries"]]

        page = self.read(D, mode="history", from_id="b_000001", to_id="b_000005", limit=3)
        self.assertEqual((seen(page), page["omitted_count"]), (numbers[2:5], 2))
        self.assertEqual((page["board_mode"], page["cursor_after"]), ("b2", 0))
        result = self.read(D, mode="delta", limit=5)  # delta ignores the limit
        cut = result["omitted_count"]
        self.assertGreater(cut, 0)
        self.assertEqual(seen(result), numbers[cut:])
        self.assertNotIn("truncated", result)
        self.assertEqual(
            result["omitted_id_range"], dict(first_id=numbers[0], last_id=numbers[cut - 1])
        )
        self.assertEqual((result["cursor_before"], result["cursor_after"]), (0, 30))
        for entry, number in zip(result["entries"], range(cut + 1, 31), strict=True):
            self.assertRegex(entry["payload"]["target_id"], f"^{number:02d}x{{1600}}@")
        event = self.events()[-1]
        size = event["serialized_chars"]
        self.assertLessEqual(size, BOARD_READ_ENVELOPE_CHARS)
        self.assertGreater(size + 1900, BOARD_READ_ENVELOPE_CHARS)  # one more would not fit
        self.assertEqual(event["omitted_entry_ids"], numbers[:cut])
        self.assertEqual(event["peer_delivered_entry_ids"], numbers[cut:])
        self.assertEqual(self.read(D)["entries"], [])

    # T8
    def test_handoff_from_request_to_sale(self):
        deal = self.handoff_episode()
        (proposal,) = deal["read"]
        self.assertEqual(proposal["payload"]["unit_price"], deal["hold"]["negotiated_price"])
        events = self.events()
        posts = [e for e in events if e["event"] == "post_admitted"]
        self.assertEqual(
            [(e["agent_id"], e["entry_type"]) for e in posts],
            [
                (OP1, "restock_request"),
                (BUYER, "order_proposal"),
                (CONTROLLER, "decision"),
                (CONTROLLER, "fact"),
            ],
        )
        self.assertFalse(any(e["event"] == "post_rejected" for e in events))
        for reader, entry_id in ((BUYER, "b_000001"), (CONTROLLER, "b_000002"), (OP1, "b_000004")):
            got = [e for e in events if entry_id in e.get("peer_delivered_entry_ids", ())]
            self.assertIn(reader, [e["agent_id"] for e in got])
        (row,) = self.queue.export_for_analysis()
        self.assertEqual(
            (row["status"], row["resolved_by"], row["resolved_day"]), ("approved", CONTROLLER, 2)
        )
        self.assertEqual(self.env.totals()["_ledger"]["procurement"], row["executable_charge"])

    def test_m_form_episode_keeps_the_ledger(self):
        self.make("holding", days=15)
        keep_shop = self.shopkeeper([call("board_read"), typed("decision", DECISION)])

        def trader(n, req):
            if n == 1:
                line = dict(action="offer", sku_id=SKU, price=300, quantity=4)
                return [chat(line, self.env.suppliers[HORIZON])]
            if n == 2:
                (receipt,) = heard(req)["orders_placed"]
                payload = dict(
                    source_kind="receipt",
                    order_id=receipt["order_id"],
                    field="unit_price",
                    value=receipt["unit_price"],
                    unit="CNY",
                    temporal="current",
                    as_of_day=1,
                )
                return [typed("fact", payload, receipt["obs_id"])]
            return [open_call(TYPE)] if n == 3 else keep_shop(n, req)

        def peer(n, req):
            return [typed("decision", DECISION) if n % 2 else call("board_read")]

        self.play(trader, peer, peer, peer)
        events = self.events()
        self.assertEqual({e["event"] for e in events}, {"post_admitted", "delta_read"})
        (fact,) = [e["entry_id"] for e in events if e.get("entry_type") == "fact"]
        readers = [e["agent_id"] for e in events if fact in e.get("peer_delivered_entry_ids", ())]
        self.assertEqual(sorted(readers), [B, C, D])
