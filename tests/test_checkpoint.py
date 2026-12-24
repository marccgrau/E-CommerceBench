"""Offline checks for stopped and resumed runs."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent import checkpoint
from agent.ecommerce_agent import EcommerceBenchAgent
from agent.ecommerce_tool_manager import EcommerceToolManager
from tests.test_mform_isolated_budgets import M_FORM_IDS
from tests.test_multi_agent_env import OPEN, SKU, Script, call, chat, count, supplier
from tools.ecommerce_env import FLAT_IDS, HEAD_OFFICE, U_FORM_ROSTER

DAYS = 8
ROSTERS = {
    ("solo", "none"): ["solo"],
    ("flat", "b1"): FLAT_IDS,
    ("holding", "b1"): M_FORM_IDS,
    ("m-form", "b1"): (HEAD_OFFICE, *M_FORM_IDS),
    ("u-form", "b3"): [key for key, _ in U_FORM_ROSTER],
}
PLAN = [{"product_id": SKU, "quantity": 2, "retail_price": 240}]
MOVE = {"from_account": "manager_1", "to_account": HEAD_OFFICE}
DECISION = {"action": "avoid", "target_kind": "sku", "target_id": SKU}
ACTIONS = [  # calls that a role may not make are refused, which has to survive a restart too
    call("open_store", OPEN),
    chat({"action": "offer", "sku_id": SKU, "price": 300, "quantity": 9}),
    call("board_post", {"content": "Stock is on its way."}),
    call("decide_payment", {"pending_id": "pay_000001", "decision": "approve"}),
    call("publish_to_store", {"store_id": "store_001", "plan": PLAN}),
    call("board_post", {"entry_type": "decision", "payload": DECISION}),
    call("board_read"),
    call("ship_orders", {"action": "ship"}),
    call("operate_memory", {"action": "add", "title": "sku", "content": SKU}),
    call("check_warehouse"),
    call("supplier_search", {"category": "Beauty"}),
    call("move_cash", {**MOVE, "amount": 1000}),
    call("move_slot", MOVE),
]


class Stopped(Exception):
    pass


class Replayable(Script):
    """Acts on the length of its own conversation, so a restarted process does the same."""

    def __init__(self, stop_at=None):
        super().__init__(lambda n, req: [ACTIONS[(n - 1) % len(ACTIONS)]])
        self.stop_at = stop_at

    def send(self, request):
        self.n = sum(m["role"] == "assistant" for m in request.body["messages"])
        if self.n == self.stop_at:
            raise Stopped
        return super().send(request)


def content(root):
    files = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    meta = json.loads(files.pop("metrics/run_0_metadata.json") or "{}")
    return files, meta


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        clock = patch("agent.coordinator.monotonic", return_value=0)
        clock.start()
        self.addCleanup(clock.stop)

    def play(self, folder, cell=("solo", "none"), stop_at=None, resume=False, days=DAYS):
        form, mode = cell
        runner = EcommerceBenchAgent(
            "script",
            max_day=days,
            log_dir=self.root / folder,
            org_form=form,
            board_mode=mode,
            resume=resume,
        )
        clients = {key: Replayable() for key in ROSTERS[cell]}
        clients[ROSTERS[cell][-1]].stop_at = stop_at
        return runner.run(clients=clients, supplier_llm=supplier, count_tokens=count)

    def test_a_resumed_run_equals_one_that_never_stopped(self):
        for cell in ROSTERS:
            with self.subTest(cell):
                name, per_day = cell[0], 20 // len(ROSTERS[cell])
                self.play(name, cell)
                stopped = f"{name}_stopped"
                with self.assertRaises(Stopped):
                    self.play(stopped, cell, stop_at=3 * per_day + 2)
                with self.assertRaises(Stopped):
                    self.play(stopped, cell, stop_at=5 * per_day + 1, resume=True)
                self.assertEqual(len(list((self.root / stopped).glob("*checkpoint*"))), 1)
                self.play(stopped, cell, resume=True)
                (files, meta), (again, meta2) = (content(self.root / d) for d in (name, stopped))
                self.assertEqual(
                    (meta.pop("resumed_days"), meta2.pop("resumed_days")), ([], [4, 6])
                )
                self.assertEqual(meta, meta2)
                self.assertEqual(files.keys(), again.keys())
                for path in files:
                    self.assertTrue(files[path] == again[path], path)
                self.assertFalse(any("checkpoint" in path for path in files))
                posted = "revenue_net" if name == "solo" else "procurement"
                self.assertGreater(meta["ledger"][posted], 0)
                self.assertEqual("transfer_in" in meta["ledger"], name == "m-form")

    def test_a_run_that_cannot_be_resumed_is_left_alone(self):
        with self.assertRaisesRegex(ValueError, "Nothing to resume"):
            self.play("nowhere", resume=True)
        self.assertFalse((self.root / "nowhere").exists())
        with self.assertRaises(Stopped):
            self.play("run", stop_at=30)
        before = content(self.root / "run")
        with self.assertRaisesRegex(ValueError, "settings"):
            self.play("run", resume=True, days=DAYS + 1)
        with patch.object(checkpoint, "CODE", "other"), self.assertRaisesRegex(ValueError, "code"):
            self.play("run", resume=True)
        running = (self.root / "run/trajectories/run_0_output.log").open("a")
        self.addCleanup(running.close)
        checkpoint.lock(running)
        with self.assertRaisesRegex(ValueError, "still going"):
            self.play("run", resume=True)
        self.assertEqual(content(self.root / "run"), before)
        (self.root / "run/trajectories/run_0_usage.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "usage.jsonl is missing or incomplete"):
            self.play("run", resume=True)

    def test_a_new_run_never_overwrites_an_old_one(self):
        with self.assertRaises(Stopped):
            self.play("run", stop_at=30)
        with self.assertRaises(FileExistsError):
            self.play("run")

    def test_a_crash_while_saving_keeps_the_last_checkpoint(self):
        with self.assertRaises(Stopped):
            self.play("run", stop_at=30)
        path = checkpoint.path_for(self.root / "run", "run_0")
        before, job = path.read_bytes(), {"agent_info": {"max_day": 1, "seed": 7, "run_index": 0}}
        manager = EcommerceToolManager.init(job, log_dir=self.root / "other", supplier_llm=supplier)
        self.addCleanup(manager.close)
        manager.log_dir = self.root / "run"
        with patch.object(checkpoint._Pickler, "dump", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                checkpoint.save(manager, [])
        self.assertEqual(path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
