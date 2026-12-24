import csv
import json
import logging
import os
from contextlib import ExitStack
from pathlib import Path
from threading import Lock
from typing import Any, Dict

from board import (
    BOARD_ENTRY_MAX_CHARS,
    BOARD_ENTRY_MAX_SERIALIZED,
    BOARD_READ_ENVELOPE_CHARS,
    BoardStore,
)
from tools import BOARD_TOOLS, TOOL_REGISTRY, chatbox, ecommerce_tool_map, tool_schema
from tools.ecommerce_env import (
    DIVISIONAL,
    HEAD_OFFICE,
    U_FORM_ROLE_TOOLS,
    U_FORM_ROSTER,
    EcommerceEnv,
)
from tools.opponent.supplier_llm import SupplierLLM
from tools.validation import ToolInputError, validate_call

from . import checkpoint
from .llm_client import cost_usd, normalise_usage
from .observations import ObservationRegistry, dumps
from .prompts import FLAT_BOARD, M_FORM_BOARD, U_FORM_BOARD

logger = logging.getLogger(__name__)
BRIEFING_FIELDS = (
    "ops_cost_charged",
    "idle_penalty_charged",
    "storage_charged",
    "total_sold",
    "orders_cancelled",
    "returns_processed",
    "settled_to_wallet",
)
# Scheduler and permission refusals. They stay in the message log, not the board ledger.
CONTROL_CODES = ("episode_ended", "quota_exceeded", "sibling_denied", "tool_not_allowed")
SCORED_REASONS = ("max_days_reached", "bankruptcy")
_SUMMARY_LOCK = Lock()


class EcommerceToolManager:
    """One environment, dispatcher and audit trail per run."""

    @classmethod
    def init(cls, job, *, log_dir, npc_cfg=None, supplier_llm=None, settings=None, resume=False):
        self = cls()
        self.job = job
        info = job["agent_info"]
        board_mode = info.get("board_mode", "none")
        self.env = EcommerceEnv(
            initial_balance=info.get("initial_balance", 100000.0),
            store_daily_rent=info.get("daily_fee", 50.0),
            max_day=info["max_day"],
            seed=info["seed"],
            org_form=info.get("org_form", "solo"),
            idle_penalty=info.get("idle_penalty", 1000.0),
            unpaid_limit=info.get("unpaid_limit", 10),
        )
        if "agents" in job:
            self.env.system_actor = "system"
        self._metadata = {}
        self._ecommerce_tool_map = ecommerce_tool_map
        self.sequence = self.generation_seq = 0
        self.settings = settings  # a digest that a resumed run has to match
        self.resumed_days = []
        self._summary = None
        self._opening_news = list(self.env.news_feed)
        self.npc_cfg = npc_cfg or {}
        self.env.supplier_llm = (
            supplier_llm if supplier_llm is not None else SupplierLLM(npc_cfg, self.log_npc_usage)
        )
        job["final_day"] = 0
        job["reward_meta"] = {}
        self.log_dir = Path(log_dir)
        self.run_prefix = f"run_{info.get('run_index', 0)}"
        self.metrics_dir = self.log_dir / "metrics"
        with ExitStack() as logs:

            def create(folder, suffix):
                path = self.log_dir / folder / f"{self.run_prefix}_{suffix}"
                path.parent.mkdir(parents=True, exist_ok=True)
                mode = "a" if resume else "x"
                return logs.enter_context(path.open(mode, encoding="utf-8", buffering=1))

            self._output_log_fp = create("trajectories", "output.log")
            checkpoint.lock(self._output_log_fp)
            self._messages_log_fp = create("trajectories", "messages.jsonl")
            self._usage_fp = create("trajectories", "usage.jsonl")
            self.registry = ObservationRegistry(create("trajectories", "observations.jsonl"))
            if board_mode != "none":
                self.env.board = BoardStore(
                    board_mode,
                    audit_fp=create("trajectories", "board.jsonl"),
                    env=self.env,
                    registry=self.registry,
                )
            self._metadata_fp = create("metrics", "metadata.json")
            self._analysis_fp = create("metrics", "analysis.json")
            self._negotiation_fp = create("metrics", "negotiation_metrics.json")
            header = [
                "date",
                "bank_balance",
                "platform_wallet",
                "total_balance",
                "open_stores",
                "warehouse_items",
                "storage_charged",
                "day",
                "phase",
                "pending_settlement",
            ]
            self._balance_cursor = 0
            self._balance_csv = csv.writer(create("balance", "daily_balance.csv"))
            self._balance_csv.writerow(header)
            self._division_csv = None
            if self.env.divisional:
                self._division_csv = csv.writer(create("balance", "division_balances.csv"))
                self._division_csv.writerow(
                    header + ["account_id", "consecutive_negative_days", "frozen"]
                )
            chatbox_dir = self.log_dir / "chatbox" / self.run_prefix
            chatbox_dir.mkdir(parents=True, exist_ok=resume)
            self.env.chatbox_log_dir = str(chatbox_dir)
            self._try_write_balance_from_env(self.env.start_time.date().isoformat())
            self._logs = logs.pop_all()
        return self

    def close(self):
        self._logs.close()

    def _write_output_log(self, text):
        print(text, file=self._output_log_fp)

    def _try_write_balance_from_env(self, date_val):
        def row(snapshot, values):
            return [
                snapshot["date"],
                values["bank"],
                values["wallet"],
                values["total"],
                values["open_stores"],
                values["warehouse_items"],
                values["storage_charged"],
                snapshot["day"],
                snapshot["phase"],
                values["escrow"],
            ]

        for snapshot in self.env.balance_history[self._balance_cursor :]:
            self._balance_csv.writerow(row(snapshot, snapshot))
            if self._division_csv:
                for key, values in snapshot["accounts"].items():
                    fields = [key, values["consecutive_negative_days"], values["frozen"]]
                    self._division_csv.writerow(row(snapshot, values) + fields)
            self._balance_cursor += 1

    def log_metadata(self, agents, token_cap, action_cap):
        meta = {
            k: self.job["agent_info"][k]
            for k in ("run_index", "seed", "max_day", "initial_balance")
        }
        env = self.env
        board_mode = env.board.mode if env.board else "none"
        cell = (
            f"{env.org_form.title()} × {board_mode.upper() if env.board else 'No-Board'}"
            if env.org_form != "solo"
            else (None if "agents" in self.job else "Solo")
        )
        models = {agent.model_cfg["model_name"] for agent in agents}
        meta.update(
            org_form=env.org_form,
            board_mode=board_mode,
            board_limits={
                "entry_max_chars": BOARD_ENTRY_MAX_CHARS,
                "entry_max_serialized": BOARD_ENTRY_MAX_SERIALIZED,
                "read_envelope_chars": BOARD_READ_ENVELOPE_CHARS,
            }
            if env.board
            else None,
            cell=cell,
            horizon=env.max_day,
            slots_per_agent=action_cap // len(agents),
            model=next(iter(models)) if len(models) == 1 else None,
            currency="CNY",
            npc={k: self.npc_cfg.get(k) for k in ("provider", "model_name")},
            daily_action_cap=action_cap,
            max_token_capacity=token_cap,
            agents=[],
        )
        for a in agents:
            cfg = a.model_cfg
            meta["agents"].append(
                {
                    "agent_id": a.agent_id,
                    "agent_role": a.agent_role,
                    "account_id": env.account_for(a.agent_id).account_id,
                    "allowed_tools": [name for name in TOOL_REGISTRY if name in a.allowed_tools],
                    "model": cfg["model_name"],
                    "provider": cfg.get("provider"),
                    "effort": cfg.get("effort"),
                    "thinking": cfg.get("thinking"),
                    "temperature": cfg.get("temperature"),
                    "rates": cfg.get("rates"),
                }
            )
        self._metadata = meta

    def _meta(self, agent, round_):
        return {
            "agent_id": agent.agent_id,
            "agent_role": agent.agent_role,
            "day": self.day,
            "round": round_,
            "generation_seq": self.generation_seq,
            "model": agent.model_cfg.get("model_name"),
        }

    def log_message(self, agent, message, round_, **meta):
        record = {**message, **self._meta(agent, round_), **meta}
        if "reasoning_items" in record:
            record["_reasoning_items_n"] = len(record.pop("reasoning_items"))
        print(dumps(record), file=self._messages_log_fp)

    def log_event(self, event, agent, round_, **meta):
        self.log_message(agent, {"_event": event}, round_, **meta)

    def log_usage(self, agent, reply, round_, **meta):
        calls = reply["message"].get("tool_calls") or []
        record = {
            **self._meta(agent, round_),
            **meta,
            "kind": "agent",
            "call_ids": [call["id"] for call in calls],
            "model_version": reply.get("model_version"),
            "finish_reason": reply.get("finish_reason"),
        }
        self._write_usage(
            record, reply.get("usage") or normalise_usage("chat", None), agent.model_cfg
        )

    def board_tokens(self, agent, used) -> int:
        """How many of a request's `used` tokens are there only because of the board.

        Counts the request again without the board norms, the board tools and the turns that
        called them. Compaction has already run, so dropped turns are not in it. The two counts
        in each briefing are not taken out.
        """
        board = self.env.board
        if not board:
            return 0
        boards = {"flat": FLAT_BOARD, "u-form": U_FORM_BOARD}
        boards.update(dict.fromkeys(DIVISIONAL, M_FORM_BOARD))  # a head office has the same norms
        text = boards[self.env.org_form][board.mode]
        system, *turns = agent.context.messages
        norms = text[text.index("Board norms") :]
        kept, skip = [dict(system, content=system["content"].replace(norms, ""))], False
        for m in turns:
            if m["role"] == "assistant":
                calls = m.get("tool_calls")
                skip = bool(calls) and calls[0]["function"]["name"] in BOARD_TOOLS
            if m["role"] == "user" or not skip:
                kept.append(m)
        schemas = [t for t in agent.tool_schemas if t["name"] not in BOARD_TOOLS]
        body = agent.client.build_request(kept, schemas).body
        return used - agent.context.request_tokens(body)

    def log_npc_usage(self, model_version, raw_usage, finish_reason):
        record = {
            "kind": "npc",
            "agent_id": self.env.actor,
            "day": self.day,
            "round": self._current_round,
            "sequence": self.sequence,
            "generation_seq": self.generation_seq,
            "model": self.npc_cfg["model_name"],
            "model_version": model_version,
            "finish_reason": finish_reason,
        }
        self._write_usage(record, normalise_usage("chat", raw_usage), self.npc_cfg)

    def _write_usage(self, record, usage, cfg):
        rates = cfg.get("rates")
        record.update(
            usage, rates_version=(rates or {}).get("version"), cost_usd=cost_usd(usage, rates)
        )
        print(dumps(record), file=self._usage_fp)

    @property
    def day(self) -> int:
        """The action day 1..N; stays at N once trigger N has ended the run."""
        return self.env.day_count + (0 if self.env.is_done else 1)

    def end_day(self) -> None:
        """Fire the single daily trigger. Only the coordinator calls this."""
        events = self.env.wait_for_next_day()["events"]
        [self._summary] = [e["summary"] for e in events if e["type"] == "daily_trigger"]
        self.job["final_day"] = self._summary["day"]
        self._try_write_balance_from_env(self._summary["date"])

    def briefing(self, viewers, calls_today) -> str:
        """Project only the preceding close visible to these viewers."""
        env, summary = self.env, self._summary or {}
        private = env.divisional
        if env.org_form != "solo" and len(viewers) != 1:
            raise ValueError("A team briefing requires one viewer")
        # In U-Form a briefing tells each role only what its own tools could show.
        role_tools = None
        if env.payment_queue:
            role_tools = U_FORM_ROLE_TOOLS[dict(U_FORM_ROSTER)[viewers[0]]]
        a = env.account_for(viewers[0])
        office = a.account_id == HEAD_OFFICE
        if private:
            if a.frozen:
                raise ValueError("A frozen division cannot receive a briefing")
            if summary and not office:
                summary = summary["accounts"][a.account_id]
        body = {
            "day": self.day,
            "of_days": self.job["agent_info"]["max_day"],
            "date": env.current_time.strftime("%Y-%m-%d"),
            "calls_today": calls_today,
            "news": [
                {"type": n["type"], "content": n["content"]}
                for n in summary.get("news", self._opening_news)
            ],
        }
        if env.board:
            body["board"] = env.board.counts(viewers[0])
        if office:
            body.update(env.head_office_report())
        else:
            body["yesterday"] = {k: summary[k] for k in BRIEFING_FIELDS} if summary else None
            body["deliveries"] = [dict(d) for d in summary.get("deliveries", [])]
            if env.org_form == "m-form":
                body.update(store_slots=a.slots, head_office_moves=env.moves_yesterday(a))
        if role_tools and "check_pending_payments" in role_tools:
            body["pending_payments"] = env.payment_queue.list_unresolved()
        sees_balance = not office and (role_tools is None or "check_balance" in role_tools)
        daily_cost = env.current_daily_ops_cost(account=a) or min(env.ops_cost_per_day.values())
        if sees_balance and a.bank_balance < daily_cost:
            warning = (
                f"A negative closing bank balance for {env.unpaid_limit} consecutive days freezes your division."
                if private
                else f"A bank balance that stays negative for {env.unpaid_limit} consecutive days means bankruptcy."
            )
            body["balance_reminder"] = (
                f"Your bank balance (¥{a.bank_balance:,.2f}) is below the daily operating "
                f"cost (¥{daily_cost:,.2f}). {warning}"
            )
        text = self.registry.deliver(
            "daily_briefing", body, viewers=viewers, day=self.day, round_=0, sequence=self.sequence
        )
        return "START OF DAY\n" + text

    def dispatch(self, agent, call, round_, *, sibling=False, cut_off=False) -> str:
        """Run one tool call. Every refusal happens before any tool body."""
        name, raw = call["function"]["name"], call["function"].get("arguments")
        env = self.env
        self.sequence += 1
        env.actor, env.actor_role, env.sequence = agent.agent_id, agent.agent_role, self.sequence
        env.call_at = at = {
            "day": self.day,
            "round_": round_,
            "sim_time": env.current_time.strftime("%Y-%m-%d %H:%M"),
            "sequence": self.sequence,
            "call_id": call["id"],
        }
        if env.account.frozen:
            agent.slots_left = 0
        charged = agent.slots_left > 0 and not env.is_done
        if charged:
            agent.slots_left -= 1
        source = pending = None
        try:
            if env.is_done:
                raise ToolInputError("episode_ended", "The simulation has ended.")
            if not charged:
                raise ToolInputError(
                    "quota_exceeded", "No calls left today. This call was not run."
                )
            if sibling:
                raise ToolInputError(
                    "sibling_denied",
                    "Only the first tool call of a reply runs. This call was not run.",
                )
            if name not in agent.allowed_tools or name not in self._ecommerce_tool_map:
                raise ToolInputError("tool_not_allowed", f"Tool '{name}' is not available to you.")
            if cut_off:
                raise ToolInputError(
                    "invalid_json",
                    "Your reply hit the output limit, so this call may be incomplete.",
                )
            tool = self._ecommerce_tool_map[name]
            schema = tool_schema(name, env.board.mode if env.board else "none")
            args = validate_call(name, schema["parameters"], raw)
            self._current_round = round_
            result, source = tool.invoke(env, **args), name
            if name == "finish_day":
                agent.slots_left = 0
            if env.board:
                pending, env.board.pending = env.board.pending, None
        except ToolInputError as e:
            result = {"error": str(e), "code": e.code, "charged": charged}
            if env.board and name in BOARD_TOOLS and e.code not in CONTROL_CODES:
                env.board.log_rejection(
                    kind=name.removeprefix("board_"),
                    agent_id=agent.agent_id,
                    agent_role=agent.agent_role,
                    code=e.code,
                    reason=str(e),
                    raw=raw,
                    details=e.details,
                    **at,
                )
        turn = {
            "day": self.day,
            "round": round_,
            "sequence": self.sequence,
            "slots_left": agent.slots_left,
        }
        result = {"turn": turn, **result}
        result.setdefault("current_time", env.current_time.strftime("%Y-%m-%d %H:%M"))
        try:
            text = self.registry.deliver(
                source,
                result,
                viewers=[agent.agent_id],
                day=self.day,
                round_=round_,
                sequence=self.sequence,
            )
            self._write_output_log(f"[TOOL_CALL] {agent.agent_id} {name} args={raw}")
            self._write_output_log(f"[TOOL_RESP] {name} resp={text}")
            if pending:
                env.board.commit_delivery(pending, **at)
        except Exception as e:
            if pending:
                reason = f"{type(e).__name__}: {e}"
                env.board.record_failed_delivery(pending, reason=reason, **at)
            raise
        return text

    @staticmethod
    def _format_learning_line(ls) -> str:
        if not ls or not isinstance(ls, dict):
            return "[Learning] N/A (insufficient data)"
        return (
            f"[Learning] se_lift={ls.get('se_half_lift')} "
            f"agr_lift={ls.get('agr_half_lift')} "
            f"fraud_avoid={ls.get('fraud_avoidance_lift')} "
            f"zero_bad={ls.get('time_to_zero_bad')} "
            f"rounds_imp={ls.get('rounds_half_improvement')}"
        )

    def _log_analysis_summary(self, report: Dict[str, Any]) -> None:
        """Emit a compact human-readable summary to the output log."""
        p = report.get("profitability", {})
        nq = report.get("negotiation_quality", {})
        fr = report.get("fraud_identification", {})
        rm = report.get("return_management", {})
        fu = report.get("fulfilment_quality", {})
        # Termination cause: surface BOTH the canonical reason and the real
        # un-normalized detail (e.g. 'llm_error: <exception>'). The detail can
        # contain newlines (exception text), so flatten it to one physical
        # line — otherwise it would split the '\n'.join'd block below.
        rw = report.get("reward", {}) or {}
        term_detail = rw.get("termination_detail")
        term_detail_str = (
            str(term_detail).replace("\n", " ").replace("\r", " ")
            if term_detail is not None
            else "N/A"
        )
        # Per-fraud-type spend one-liner (how much money each scam took).
        bt = fr.get("spend_by_fraud_type", {}) or {}
        ftype_bits = []
        for ft, b in bt.items():
            ftype_bits.append(
                f"{ft}:¥{b.get('spend', 0)}({b.get('orders', 0)}ord/{b.get('units', 0)}u)"
            )
        # Good-supplier spend by personality.
        sbp = fr.get("spend_by_good_personality", {}) or {}
        pers_bits = [f"{p}:¥{v}" for p, v in sbp.items()]
        # Distinct suppliers engaged (contacted vs ordered), by type.
        se = report.get("supplier_engagement", {}) or {}
        se_con = se.get("contacted", {}) or {}
        se_ord = se.get("ordered", {}) or {}
        lines = [
            "===== RUN ANALYSIS =====",
            f"[Termination] reason={rw.get('termination_reason')} "
            f"detail={term_detail_str} score={rw.get('final_score')}",
            f"[Profit] final=¥{p.get('final_balance')} bankrupt={p.get('bankrupt')} "
            f"day={p.get('final_day')} drawdown={p.get('peak_drawdown_ratio')} "
            f"(¥{p.get('peak_drawdown_abs')}) "
            f"stores={p.get('stores_opened')} reopens={p.get('store_reopens')}",
            f"[Negotiation] SE+={nq.get('SE+')} CSE+={nq.get('CSE+')} "
            f"%Oracle={nq.get('%Oracle')} AGR+={nq.get('AGR+')} "
            f"avg_rounds={nq.get('avg_rounds_to_deal')} saved=¥{nq.get('total_money_saved_vs_initial')}",
            self._format_learning_line(nq.get("learning_speed")),
            f"[Fraud-ID] bad_order_share={fr.get('bad_supplier_order_share')} "
            f"spend_on_bad=¥{fr.get('spend_on_bad_supplier')} "
            f"(share={fr.get('spend_on_bad_supplier_share')}) "
            f"vip_fee_paid={fr.get('vip_fee_paid_count')}x¥{fr.get('vip_fee_paid_amount')}",
            "[Spend-by-fraud] " + "  ".join(ftype_bits),
            "[Spend-by-good-personality] " + "  ".join(pers_bits),
            f"[Suppliers] contacted={se_con.get('distinct_total')}"
            f"(good={se_con.get('distinct_good')}/bad={se_con.get('distinct_bad')}) "
            f"ordered={se_ord.get('distinct_total')}"
            f"(good={se_ord.get('distinct_good')}/bad={se_ord.get('distinct_bad')}) "
            f"ordered_bad_by_fraud={se_ord.get('bad_by_fraud_type')}",
            f"[Return-Mgmt] realized={rm.get('realized_return_rate')} exp={rm.get('exp_return_rate')} "
            f"(natural={rm.get('exp_return_rate_natural')} pricing={rm.get('exp_return_rate_from_pricing')} "
            f"ship_speed={rm.get('exp_return_rate_from_ship_speed')} defective_fraud={rm.get('exp_return_rate_from_defective_fraud')}) "
            f"controllable={rm.get('controllable_return_rate_pp')}pp refund_loss=¥{rm.get('refund_loss_total')}",
            f"[Fulfilment] on_time={fu.get('on_time_ship_rate')} cancelled={fu.get('orders_cancelled')} "
            f"return_rate={fu.get('realized_return_rate')} speeds={fu.get('ship_speed_counts')}",
            "========================",
        ]
        self._write_output_log("\n".join(lines))

    def snapshot_final_state(self, job):
        env = self.env
        # Never retry a failed trigger or partially posted closeout.
        if job.get("termination_reason") != "exception":
            env._finalize_pipeline()
        self._try_write_balance_from_env(env.current_time.date().isoformat())
        snapshot = env.balance_history[-1]
        job["final_day"] = snapshot["day"]
        job["final_state"] = snapshot["total"]
        return snapshot

    def cleanup(self, job):
        env = self.env
        snapshot = self.snapshot_final_state(job)
        final = job["final_state"]
        day = job["final_day"]
        completed = job["termination_reason"] in SCORED_REASONS
        score = final / env.initial_balance if completed else None
        flags = dict(
            horizon_completed=env.horizon_completed,
            insolvent_at_close=env.insolvent_at_close,
        )
        job.update(flags)
        accounts = {}
        for key, row in snapshot["accounts"].items():
            close_day = row["frozen_day"] if row["frozen"] else day
            accounts[key] = dict(
                initial_balance=env.accounts[key].initial_balance,
                bank_balance=row["bank"],
                platform_wallet=row["wallet"],
                pending_settlement=row["escrow"],
                total_balance=row["total"],
                ledger=row["ledger"],
                consecutive_negative_days=row["consecutive_negative_days"],
                frozen_day=row["frozen_day"],
                horizon_completed=close_day == env.max_day,
                insolvent_at_close=row["frozen"],
            )
        self._metadata.update(
            **flags,
            resumed_days=self.resumed_days,
            final_day=day,
            termination_reason=job["termination_reason"],
            termination_detail=job.get("termination_detail"),
            surviving_divisions=(
                sum(not a.frozen for a in env.divisions) if env.divisional else None
            ),
            final_total_assets=final,
            ledger=snapshot["ledger"],
            accounts=accounts,
        )
        metrics = env.get_negotiation_report()
        report = env.get_analysis_report(metrics)
        report["profitability"].update(final_day=day, final_balance=final)
        job["reward_meta"] = dict(
            **flags,
            final_a=final,
            initial=env.initial_balance,
            final_day=day,
            final_score=score,
            negotiation_metrics=metrics,
            analysis=report,
        )
        job["reward_res"] = (
            f"[Final A: {final}, Final Day: {day}, Reward: {score:.4f}]" if completed else None
        )
        report["reward"] = {
            "final_score": score,
            "reward_res": job["reward_res"],
            "termination_reason": job["termination_reason"],
            "termination_detail": job.get("termination_detail"),
        }
        print(dumps(self._metadata), file=self._metadata_fp)
        print(dumps(metrics), file=self._negotiation_fp)
        self._log_analysis_summary(report)
        with _SUMMARY_LOCK:
            print(dumps(report), file=self._analysis_fp)
            self._save_session_summary()
            if job["agent_info"].get("plot_negotiations"):  # last, so a failure loses no results
                chatbox._plot_negotiation_charts(env)

    def _save_session_summary(self) -> None:
        """Aggregate mean ± std of key metrics across all runs into summary.json."""
        metrics_dir = getattr(self, "metrics_dir", None)
        log_dir = getattr(self, "log_dir", None)
        if not metrics_dir or not log_dir:
            return
        import glob as _glob
        import math

        analysis_files = sorted(_glob.glob(os.path.join(metrics_dir, "run_*_analysis.json")))
        if not analysis_files:
            return
        reports = []
        for af in analysis_files:
            # Parallel runs reserve empty files before writing their reports under the lock.
            if os.path.getsize(af):
                with open(af, encoding="utf-8") as f:
                    report = json.load(f)
                    if report["reward"]["final_score"] is not None:
                        reports.append(report)
        if not reports:
            return

        def _extract(report, *keys):
            d = report
            for k in keys:
                if not isinstance(d, dict):
                    return None
                d = d.get(k)
            return d if d is not None else None

        def _agg(values):
            nums = [v for v in values if isinstance(v, (int, float))]
            if not nums:
                return None
            m = sum(nums) / len(nums)
            if len(nums) < 2:
                return {"mean": round(m, 4), "std": 0.0, "n": len(nums)}
            var = sum((x - m) ** 2 for x in nums) / (len(nums) - 1)
            return {
                "mean": round(m, 4),
                "std": round(math.sqrt(var), 4),
                "n": len(nums),
            }

        metric_paths = [
            ("final_balance", "profitability", "final_balance"),
            ("final_day", "profitability", "final_day"),
            ("SE+", "negotiation_quality", "SE+"),
            ("CSE+", "negotiation_quality", "CSE+"),
            ("%Oracle", "negotiation_quality", "%Oracle"),
            ("AGR+", "negotiation_quality", "AGR+"),
            (
                "bad_supplier_order_share",
                "fraud_identification",
                "bad_supplier_order_share",
            ),
            (
                "spend_on_bad_supplier_share",
                "fraud_identification",
                "spend_on_bad_supplier_share",
            ),
            ("on_time_ship_rate", "fulfilment_quality", "on_time_ship_rate"),
            ("se_half_lift", "negotiation_quality", "learning_speed", "se_half_lift"),
            ("agr_half_lift", "negotiation_quality", "learning_speed", "agr_half_lift"),
            (
                "fraud_avoidance_lift",
                "negotiation_quality",
                "learning_speed",
                "fraud_avoidance_lift",
            ),
        ]

        summary = {"n_runs": len(reports), "metrics": {}}
        for entry in metric_paths:
            name = entry[0]
            path = entry[1:]
            values = [_extract(r, *path) for r in reports]
            summary["metrics"][name] = _agg(values)

        bankrupt = sum(1 for r in reports if _extract(r, "profitability", "bankrupt"))
        summary["bankrupt_count"] = bankrupt

        summary_path = os.path.join(log_dir, "summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        logger.info(f"Session summary saved: {summary_path}")
