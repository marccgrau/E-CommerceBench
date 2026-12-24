"""Offline gates for Spec 04, the open prose board, on the Holding fixtures."""

import json
import sys
from unittest.mock import Mock, patch

import run
from agent.coordinator import run_episode
from agent.ecommerce_agent import EcommerceBenchAgent
from agent.prompts import M_FORM_BOARD
from board import BOARD_READ_ENVELOPE_CHARS
from tests.test_mform_isolated_budgets import (
    BID,
    M_FORM_IDS,
    SKU,
    TYPE,
    A,
    B,
    C,
    D,
    DivisionCase,
    clients,
    offline,
    opening,
)
from tests.test_multi_agent_env import Script, call, chat, count, lines, supplier
from tools import BASE_TOOLS, BOARD_TOOLS
from tools.board_post import BoardPost


def ids(*numbers):
    return [f"b_{n:06d}" for n in numbers]


def seen(result):
    return [e["entry_id"] for e in result["entries"]]


class BoardTests(DivisionCase):
    def make(self, **options):
        super().make(board_mode="b1", **options)
        self.board = self.env.board

    def events(self, index=0):
        # splitlines would also split inside posts that contain U+2028
        text = (self.root / f"trajectories/run_{index}_board.jsonl").read_text(encoding="utf-8")
        return [json.loads(line) for line in text.split("\n")[:-1]]

    def post(self, key, content="update"):
        return self.act(key, call("board_post", {"content": content}))

    def read(self, key, **args):
        return self.act(key, call("board_read", args))

    def test_launch_acl_and_pinned_norms(self):
        scripts = clients()

        def check(i, req):
            self.assertEqual(json.dumps(req["messages"]).count("Board norms"), 1)
            self.assertIn(M_FORM_BOARD["b1"], req["messages"][0]["content"])
            self.assertNotIn("There is no board", req["messages"][0]["content"])
            self.assertEqual({t["name"] for t in req["tools"]}, BASE_TOOLS | BOARD_TOOLS)
            self.assertEqual(len(req["tools"]), 20)
            return [call()]

        for client in scripts.values():
            client.action = check
        original = EcommerceBenchAgent.run

        def scripted(runner, job):
            return original(runner, job, clients=scripts, supplier_llm=supplier, count_tokens=count)

        def main(*args, log_dir):
            argv = ["run.py", "--model", "script", "--max-days", "1", "--log-dir", str(log_dir)]
            with (
                patch.object(sys, "argv", argv + list(args)),
                patch.object(EcommerceBenchAgent, "run", scripted),
                patch("run.print"),
                patch("run.logging.basicConfig"),
            ):
                return run.main()

        self.assertEqual(main("--org-form", "holding", "--board-mode", "b1", log_dir=self.root), 0)
        job = {"agent_info": dict(org_form="holding", board_mode="b1", max_day=1)}
        job["agents"] = [dict(agent_id=k, agent_role="store_manager") for k in M_FORM_IDS]
        offline(EcommerceBenchAgent("script", run_index=1, log_dir=self.root), job, scripts)
        for i in range(2):
            meta = json.loads((self.root / f"metrics/run_{i}_metadata.json").read_text())
            self.assertEqual((meta["board_mode"], meta["cell"]), ("b1", "Holding × B1"))
            self.assertEqual(
                meta["board_limits"],
                dict(entry_max_chars=2000, entry_max_serialized=4096, read_envelope_chars=32768),
            )
            self.assertEqual([len(a["allowed_tools"]) for a in meta["agents"]], [20] * 4)
            self.assertEqual(self.events(i), [])

        nowhere = self.root / "nowhere"
        with self.assertRaisesRegex(ValueError, "Solo runs require"):
            main("--org-form", "solo", "--board-mode", "b1", log_dir=nowhere)
        runner = EcommerceBenchAgent("script", org_form="holding", board_mode="b1", log_dir=nowhere)
        job["agents"][3]["allowed_tools"] = sorted(BASE_TOOLS)
        with self.assertRaisesRegex(ValueError, "full tool set"):
            offline(runner, {"agents": job["agents"]})
        self.assertFalse(nowhere.exists())

    def test_managers_may_post_their_balance_but_not_tell_suppliers(self):
        rule = "You may post your cash balance on the board, but keep it out of supplier conversations."
        for mode, text in M_FORM_BOARD.items():
            with self.subTest(mode):
                self.assertEqual(text.count(rule), int(mode != "none"))
                self.assertEqual("balance private" in text, mode == "none")
                self.assertNotIn("private balances", text)
        self.assertNotIn("balance", json.dumps(BoardPost.get_info("b1")))

    def test_runs_without_a_board_refuse_board_tools(self):
        for i, (form, roster) in enumerate((("solo", ["solo"]), ("holding", M_FORM_IDS))):
            scripts = {
                k: Script(lambda n, req: [call(("board_post", "board_read")[n % 2])])
                for k in roster
            }
            runner = EcommerceBenchAgent(
                "script", org_form=form, max_day=1, run_index=i, log_dir=self.root
            )
            offline(runner, scripts=scripts)
            messages = lines(self.root / f"trajectories/run_{i}_messages.jsonl")
            results = [json.loads(m["content"]) for m in messages if m.get("role") == "tool"]
            self.assertEqual(len(results), 20)
            self.assertTrue(all(r["code"] == "tool_not_allowed" and r["charged"] for r in results))
            self.assertFalse((self.root / f"trajectories/run_{i}_board.jsonl").exists())
            meta = json.loads((self.root / f"metrics/run_{i}_metadata.json").read_text())
            self.assertEqual((meta["board_mode"], meta["board_limits"]), ("none", None))

    def test_independent_readers_and_immutable_order(self):
        self.make()
        receipt = self.post(A, "one")
        self.assertEqual((receipt["entry_id"], receipt["content_chars"]), ("b_000001", 3))
        self.post(B, "two")
        self.post(A, "three")
        first = self.read(B)
        self.assertEqual(seen(first), ids(1, 3))
        self.assertEqual((first["cursor_before"], first["cursor_after"]), (0, 3))
        self.assertEqual(
            first["entries"][0],
            dict(
                entry_id="b_000001",
                entry_type="prose",
                author_id=A,
                agent_role="store_manager",
                day=1,
                sim_time="2026-01-01 08:00",
                sequence=1,
                content="one",
            ),
        )
        self.assertEqual(seen(self.read(C)), ids(1, 2, 3))
        again = self.read(B)
        self.assertEqual((again["entries"], again["cursor_before"]), ([], 3))
        raw, _ = self.board.prepare_history_read(agent_id=D, agent_role="store_manager")
        raw["entries"][0]["content"] = "rewritten"
        raw["entries"].clear()
        self.advance()
        self.post(D, "four")
        log = self.read(D, mode="history")["entries"]
        self.assertEqual([e["content"] for e in log], ["one", "two", "three", "four"])
        self.assertEqual([e["day"] for e in log], [1, 1, 1, 2])
        self.assertEqual([e["sequence"] for e in log], sorted(e["sequence"] for e in log))
        self.assertEqual(lines(self.root / "trajectories/run_0_observations.jsonl"), [])

    def test_caps_escapes_and_unicode(self):
        self.make()
        bad = [
            ("", "empty_content", 0),
            ("   \n\t", "empty_content", 5),
            ("x" * 2001, "entry_too_long", 2001),
            ("\0" * 2000, "entry_too_long", 2000),
        ]
        for content, code, _ in bad:
            result = self.post(A, content)
            self.assertEqual((result["code"], result["charged"]), (code, True))
        surrogate = json.dumps({"content": chr(0xD800)})
        for raw in ("{", '{"content": 5}', surrogate):
            self.assertTrue(self.act(A, call("board_post", raw))["charged"])
        rejected = self.events()
        self.assertEqual({e["event"] for e in rejected}, {"post_rejected"})
        self.assertEqual([e["content_chars"] for e in rejected], [0, 5, 2001, 2000, None, None, 1])
        self.assertEqual(
            [e["code"] for e in rejected[4:]], ["invalid_json", "invalid_argument", "invalid_json"]
        )
        self.assertGreater(rejected[3]["serialized_chars"], 4096)
        self.assertFalse(any(e["stashed"] for e in rejected))
        self.assertEqual(self.board.high_water_seq(), 0)

        text = ' "q" \\ \n\t 🛒👩‍💻 供应商 é ' + chr(0x2028)
        text += "字" * (1999 - len(text)) + " "
        self.assertEqual(self.post(A, text)["content_chars"], 2000)
        self.assertEqual(self.read(B)["entries"][0]["content"], text)
        admitted = self.events()[-2]
        self.assertEqual((admitted["event"], admitted["content"]), ("post_admitted", text))

    def test_long_unread_backlog(self):
        self.make()
        for i in range(30):
            self.post(M_FORM_IDS[i % 3], f"{i + 1:02d}" + "x" * 1798)
        result = self.read(D)
        cut = result["omitted_count"]
        self.assertGreater(cut, 0)
        self.assertEqual(seen(result), ids(*range(cut + 1, 31)))
        self.assertNotIn("truncated", result)
        self.assertEqual(
            result["omitted_id_range"], dict(first_id="b_000001", last_id=f"b_{cut:06d}")
        )
        self.assertEqual((result["cursor_before"], result["cursor_after"]), (0, 30))
        event = self.events()[-1]
        size = event["serialized_chars"]
        self.assertLessEqual(size, BOARD_READ_ENVELOPE_CHARS)
        self.assertGreater(size + 2050, BOARD_READ_ENVELOPE_CHARS)  # one more would not fit
        self.assertEqual(event["delivered_entry_ids"], seen(result))
        self.assertEqual(event["peer_delivered_entry_ids"], seen(result))
        self.assertEqual(event["omitted_entry_ids"], ids(*range(1, cut + 1)))
        self.assertEqual(self.read(D)["entries"], [])
        older = self.read(D, mode="history", to_id=f"b_{cut:06d}")
        self.assertEqual(seen(older), ids(*range(1, cut + 1)))

    def test_overflow_stops_at_the_first_entry_that_does_not_fit(self):
        self.make()
        self.post(A, "small")
        self.post(A, '"' * 1900)
        for _ in range(15):
            self.post(A, "y" * 1820)
        result = self.read(B)
        self.assertEqual(seen(result), ids(*range(3, 18)))
        self.assertEqual(result["omitted_count"], 2)

    def test_self_posts_only(self):
        self.make()
        self.post(B)
        self.post(B)
        self.read(A)
        self.post(A)
        self.post(A)
        own = self.read(A)
        self.assertEqual((own["entries"], own["omitted_count"]), ([], 0))
        self.assertIsNone(own["omitted_id_range"])
        self.assertEqual((own["cursor_before"], own["cursor_after"]), (2, 4))
        self.assertEqual(own["high_water_id"], "b_000004")
        self.post(B)
        after = self.read(A)
        self.assertEqual((seen(after), after["cursor_after"]), (ids(5), 5))

    def test_history_and_errors_leave_the_cursor(self):
        self.make()
        empty = self.read(D, mode="history")
        self.assertEqual((empty["entries"], empty["high_water_id"]), ([], None))
        for i in range(8):
            self.post(M_FORM_IDS[i % 3])
            if i == 1:
                self.read(D)
        page = self.read(D, mode="history", from_id="b_000001", to_id="b_000005", limit=3)
        self.assertEqual((seen(page), page["omitted_count"]), (ids(3, 4, 5), 2))
        self.assertEqual((page["cursor_before"], page["cursor_after"]), (2, 2))
        self.assertEqual(self.read(D, mode="history", from_id="b_000099")["entries"], [])
        own = self.read(A, mode="history", limit=3)
        event = self.events()[-1]
        self.assertEqual((seen(own), event["delivered_entry_ids"]), (ids(6, 7, 8), ids(6, 7, 8)))
        self.assertEqual(event["peer_delivered_entry_ids"], ids(6, 8))
        bad = [
            dict(mode="history", from_id="bad"),
            dict(mode="history", from_id="b_000000"),
            dict(mode="history", from_id="b_000001\n"),
            dict(mode="history", from_id="b_000005", to_id="b_000002"),
            dict(mode="history", limit=51),
            dict(mode="all"),
            dict(page=2),
        ]
        before = len(self.events())
        for args in bad:
            result = self.read(D, **args)
            self.assertEqual((result["code"], result["charged"]), ("invalid_argument", True), args)
        rejected = self.events()[before:]
        self.assertEqual([e["event"] for e in rejected], ["read_rejected"] * len(bad))
        self.assertEqual([e["mode"] for e in rejected][-3:], ["history", None, "delta"])
        self.assertEqual({(e["cursor_before"], e["cursor_after"]) for e in rejected}, {(2, 2)})
        # GPT fills in every field, so empty values count as not given and delta ignores them all.
        filler = dict(from_id="", to_id="", limit=0)
        everything = self.read(D, mode="history", **filler)
        self.assertEqual((seen(everything), self.board.cursor_for(D)), (ids(*range(1, 9)), 2))
        last = self.read(D, mode="delta", **dict(filler, limit=1))
        self.assertEqual((seen(last), last["cursor_before"]), (ids(*range(3, 9)), 2))
        again = self.read(D, mode="delta", **dict(filler, from_id="b_000001"))
        self.assertEqual((again["entries"], again["cursor_after"]), ([], 8))

    def test_failed_delivery_recovers_on_the_next_read(self):
        self.make()
        self.post(A)
        self.post(C)
        down = OSError("down")
        for target, name in (
            (self.manager.registry, "deliver"),
            (self.manager, "_write_output_log"),
        ):
            with patch.object(target, name, side_effect=down), self.assertRaises(OSError):
                self.read(B)
            event = self.events()[-1]
            self.assertEqual((event["event"], event["reason"]), ("read_failed", "OSError: down"))
            self.assertEqual((event["cursor_before"], event["cursor_after"]), (0, 0))
            self.assertEqual(event["delivered_entry_ids"], [])
            self.assertEqual(self.board.cursor_for(B), 0)
        broken = Mock(write=Mock(side_effect=down))
        with (
            patch.object(self.board, "_audit_fp", broken),
            self.assertLogs("board.store", "ERROR"),
            self.assertRaises(OSError),
        ):
            self.read(B)
        self.assertEqual(self.board.cursor_for(B), 0)
        self.assertFalse(any(e["event"] == "delta_read" for e in self.events()))
        result = self.read(B)
        self.assertEqual((seen(result), result["cursor_after"]), (ids(1, 2), 2))

    def test_cursors_survive_compaction(self):
        scripts = clients()

        def action(i, req):
            self.assertEqual(json.dumps(req["messages"]).count("Board norms"), 1)
            self.assertIn(M_FORM_BOARD["b1"], req["messages"][0]["content"])
            return [call("board_post", {"content": "z" * 900}) if i % 2 else call("board_read")]

        for client in scripts.values():
            client.action = action
        runner = EcommerceBenchAgent(
            "script",
            org_form="holding",
            board_mode="b1",
            max_day=4,
            max_token_capacity=26500,
            log_dir=self.root,
        )
        offline(runner, scripts=scripts)
        events = self.events()
        self.assertEqual({e["event"] for e in events}, {"post_admitted", "delta_read"})
        posts = [e for e in events if e["event"] == "post_admitted"]
        messages = lines(self.root / "trajectories/run_0_messages.jsonl")
        cleared = [m for m in messages if m.get("_event") == "context_truncation"]
        for key in M_FORM_IDS:
            reads = [e for e in events if e["event"] == "delta_read" and e["agent_id"] == key]
            when = [(e["day"], e["round"]) for e in reads]
            first = next((m["day"], m["round"]) for m in cleared if m["agent_id"] == key)
            self.assertTrue(when[0] < first <= when[-1], (when, first))
            after = [e["cursor_after"] for e in reads]
            self.assertEqual([e["cursor_before"] for e in reads], [0, *after[:-1]])
            covered = [i for e in reads for i in e["omitted_entry_ids"] + e["delivered_entry_ids"]]
            peers = [e["entry_id"] for e in posts if e["agent_id"] != key]
            self.assertEqual(covered, peers[: len(covered)])

    def test_trading_episode_keeps_ledgers_and_quota(self):
        self.make(days=15)

        def trader(n, req):
            if n == 1:
                return [chat(dict(BID, price=300, quantity=4), "horizonmart@wholesale.com")]
            if n == 2:
                return [opening(TYPE)]
            last = req["messages"][-1]
            if last["role"] == "user" and json.loads(last["content"].splitlines()[1])["deliveries"]:
                plan = [dict(product_id=SKU, quantity=4, retail_price=241.68)]
                return [call("publish_to_store", dict(store_id="store_001", plan=plan))]
            post = call("board_post", {"content": f"note {n}"})
            return [[call("ship_orders"), call("board_read"), post][n % 3]]

        def talker(n, req):
            post = call("board_post", {"content": f"tip {n}"})
            return [post, post] if n == 1 else [[call("board_read"), post][n % 2]]

        self.agents[A].client.action = trader
        for key in (B, C, D):
            self.agents[key].client.action = talker
        close = self.manager.end_day

        def end_day():
            close()
            self.audit()

        self.manager.end_day = end_day
        self.assertEqual(run_episode(list(self.agents.values()), self.manager), "max_days_reached")
        self.env._finalize_pipeline()
        self.audit()
        for name in ("procurement", "shipping", "revenue_net"):
            self.assertGreater(self.a._ledger[name], 0)
        messages = lines(self.root / "trajectories/run_0_messages.jsonl")
        turns = [m for m in messages if m.get("role") == "tool"]
        for key in M_FORM_IDS:
            for day in range(1, 16):
                mine = [m for m in turns if (m["agent_id"], m["day"]) == (key, day)]
                self.assertEqual(len(mine), 5)
        denied = [m["sequence"] for m in turns if '"sibling_denied"' in m["content"]]
        events = self.events()
        self.assertEqual(len(denied), 3)
        self.assertFalse(set(denied) & {e["sequence"] for e in events})
        self.assertEqual({e["event"] for e in events}, {"post_admitted", "delta_read"})

    def test_quota_refusals_stay_out_of_the_board_log(self):
        self.make()
        agent = self.agents[A]
        for i in range(6):
            text = self.manager.dispatch(agent, call("board_post", {"content": "x"}), i + 1)
        result = json.loads(text)
        self.assertEqual((result["code"], result["charged"]), ("quota_exceeded", False))
        self.assertEqual(self.board.high_water_seq(), 5)
        self.assertEqual([e["event"] for e in self.events()], ["post_admitted"] * 5)
