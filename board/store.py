"""Append-only team board with per-agent read cursors and its own audit ledger."""

import json
import logging
import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

from agent.observations import dumps
from tools.validation import ToolInputError

from .gate import ProvenanceError, live_state, stash_rejected_draft, verify_b3_provenance
from .schema import ENTRY_TYPES, validate_b2_post

logger = logging.getLogger(__name__)

BOARD_MODES = ("none", "b1", "b2", "b3")
BOARD_ENTRY_MAX_CHARS = 2_000
BOARD_ENTRY_MAX_SERIALIZED = 4_096  # JSON escapes one control character as six
BOARD_READ_ENVELOPE_CHARS = 32_768  # stays below observations.MAX_RESULT_CHARS, so never cut
BOARD_HISTORY_DEFAULT_LIMIT = 20
ENTRY_ID = re.compile(r"b_([0-9]{6})")


@dataclass(frozen=True)
class BoardEntry:
    entry_seq: int
    entry_id: str
    entry_type: str
    author_id: str
    agent_role: str
    day: int
    sim_time: str
    sequence: int
    content: Optional[str] = None
    payload: Optional[Dict[str, Any]] = None
    evidence_id: Optional[str] = None

    def to_public_dict(self):
        """A fresh copy without the unused optional fields."""
        return {k: v for k, v in asdict(self).items() if v is not None and k != "entry_seq"}


@dataclass(frozen=True)
class PendingBoardDelivery:
    """A read that was prepared but has not reached the agent yet."""

    agent_id: str
    agent_role: str
    mode: str
    cursor_before: int
    cursor_after: int
    audit: Dict[str, Any]


def admit_prose(raw_args, *, author_role, max_day):
    """B1 admission. validate_call has already rejected missing and blank content."""
    content = raw_args["content"]
    if len(content) > BOARD_ENTRY_MAX_CHARS:
        raise ToolInputError(
            "entry_too_long", f"Board post exceeds {BOARD_ENTRY_MAX_CHARS} characters."
        )
    return {"entry_type": "prose", "content": content}


VALIDATORS = {"b1": admit_prose, "b2": validate_b2_post, "b3": validate_b2_post}


def _entry_seq(name, entry_id, default):
    if entry_id is None:
        return default
    match = ENTRY_ID.fullmatch(entry_id)
    if not match or int(match[1]) < 1:
        raise ToolInputError("invalid_argument", f"{name} must look like 'b_000001'.")
    return int(match[1])


class BoardStore:
    """Entries are never edited, removed or reordered.

    Reads take two steps. prepare_* only looks. commit_delivery moves the cursor
    once the result is ready to send, so a failed delivery loses nothing.
    """

    def __init__(self, mode, *, audit_fp=None, validator=None, env=None, registry=None):
        if mode not in BOARD_MODES or mode == "none":
            raise ValueError(f"Unsupported board mode: {mode}")
        self.mode = mode
        self.pending = None  # set by board_read, taken by the dispatcher
        self._audit_fp = audit_fp
        self._env, self._registry = env, registry  # what B3 checks claims against
        # Returns the BoardEntry fields of an admitted post.
        self._validator = validator or VALIDATORS[mode]
        self._entries = []
        self._cursors = {}

    def cursor_for(self, agent_id) -> int:
        return self._cursors.get(agent_id, 0)

    def high_water_seq(self) -> int:
        return len(self._entries)

    def counts(self, agent_id):
        """For the daily briefing. Own posts are never unread, but they are part of the total."""
        unseen = self._entries[self.cursor_for(agent_id) :]
        unread = sum(e.author_id != agent_id for e in unseen)
        return dict(unread_posts=unread, total_posts=self.high_water_seq())

    def post(self, *, author_id, agent_role, raw_args, **at):
        """Append one entry, or in B3 refuse and stash a claim that its evidence does not back.

        `at` holds day, round_, sim_time, sequence and call_id.
        """
        fields = self._validator(raw_args, author_role=agent_role, max_day=at["day"])
        seq = len(self._entries) + 1
        entry = BoardEntry(
            entry_seq=seq,
            entry_id=f"b_{seq:06d}",
            author_id=author_id,
            agent_role=agent_role,
            day=at["day"],
            sim_time=at["sim_time"],
            sequence=at["sequence"],
            **fields,
        )
        size = len(dumps(entry.to_public_dict()))
        if size > BOARD_ENTRY_MAX_SERIALIZED:
            raise ToolInputError(
                "entry_too_long",
                f"Serialized board entry exceeds {BOARD_ENTRY_MAX_SERIALIZED} characters.",
                serialized_chars=size,
            )
        live = live_state(self._env, fields.get("payload"))
        if self.mode == "b3":
            try:
                verify_b3_provenance(
                    env=self._env,
                    registry=self._registry,
                    author_id=author_id,
                    current_day=at["day"],
                    **fields,
                )
            except ProvenanceError as e:
                return self._refuse(e, author_id, agent_role, at, size, fields, live)
        self._entries.append(entry)
        chars = {} if entry.content is None else {"content_chars": len(entry.content)}
        self._audit(
            "post_admitted",
            author_id,
            agent_role,
            at,
            entry_id=entry.entry_id,
            entry_seq=seq,
            serialized_chars=size,
            **chars,
            **fields,
            **live,
        )
        return {
            "success": True,
            "entry_id": entry.entry_id,
            "entry_type": entry.entry_type,
            "day": entry.day,
            "sim_time": entry.sim_time,
            **chars,
        }

    def _refuse(self, e, author_id, agent_role, at, size, fields, live):
        """Stash an unproven B3 post with its author and return the error for the call."""
        rejection = {"code": e.code, "reason": str(e)}
        stash = stash_rejected_draft(
            env=self._env,
            author_id=author_id,
            day=at["day"],
            sequence=at["sequence"],
            **rejection,
            **fields,
        )
        after = {
            "stash_slot": stash["stash_slot"],
            "memo_count_after": stash.pop("memo_count_after"),
        }
        who = author_id, agent_role, at
        self._audit(
            "post_rejected",
            *who,
            **rejection,
            serialized_chars=size,
            stashed=True,
            **stash,
            **fields,
            **live,
        )
        self._audit(
            "draft_stashed",
            *who,
            rejection_code=e.code,
            entry_type=fields["entry_type"],
            overwrote_prior_draft=stash["overwrote_prior_draft"],
            **after,
        )
        if stash["evicted_manual_title"] is not None:
            self._audit(
                "manual_memo_evicted", *who, evicted_title=stash["evicted_manual_title"], **after
            )
        return {"error": str(e), "code": e.code, "charged": True, "stashed": True, **stash}

    def prepare_delta_read(self, *, agent_id, agent_role):
        """Unseen peer entries. The cursor will pass everything posted so far."""
        unseen = self._entries[self.cursor_for(agent_id) :]
        peers = [e for e in unseen if e.author_id != agent_id]
        high = self.high_water_seq()
        return self._prepare("delta", agent_id, agent_role, peers, high, high_water_seq=high)

    def prepare_history_read(
        self,
        *,
        agent_id,
        agent_role,
        from_id=None,
        to_id=None,
        limit=BOARD_HISTORY_DEFAULT_LIMIT,
    ):
        """Entries in an inclusive ID range, own posts included. The cursor stays put."""
        first = _entry_seq("from_id", from_id, 1)
        last = _entry_seq("to_id", to_id, self.high_water_seq())
        if from_id is not None and to_id is not None and first > last:
            raise ToolInputError("invalid_argument", "from_id must not exceed to_id.")
        return self._prepare(
            "history",
            agent_id,
            agent_role,
            self._entries[first - 1 : last],
            self.cursor_for(agent_id),
            from_id=from_id,
            to_id=to_id,
            limit=limit,
        )

    def _prepare(self, mode, agent_id, agent_role, matched, cursor_after, **extra):
        """Take the newest run of whole entries that fits and report the older rest."""
        cursor_before = self.cursor_for(agent_id)
        high_water_id = self._entries[-1].entry_id if self._entries else None

        def envelope(rows):
            omitted = len(matched) - len(rows)
            return {
                "mode": mode,
                "board_mode": self.mode,
                "entries": rows,
                "returned_count": len(rows),
                "omitted_count": omitted,
                "omitted_id_range": {
                    "first_id": matched[0].entry_id,
                    "last_id": matched[omitted - 1].entry_id,
                }
                if omitted
                else None,
                "cursor_before": cursor_before,
                "cursor_after": cursor_after,
                "high_water_id": high_water_id,
            }

        result = envelope([])
        for entry in reversed(matched[-extra["limit"] :] if "limit" in extra else matched):
            larger = envelope([entry.to_public_dict(), *result["entries"]])
            if len(dumps(larger)) > BOARD_READ_ENVELOPE_CHARS:
                break
            result = larger
        cut = result["omitted_count"]
        delivered = matched[cut:]
        audit = {
            "delivered_entry_ids": [e.entry_id for e in delivered],
            "peer_delivered_entry_ids": [e.entry_id for e in delivered if e.author_id != agent_id],
            "delivered_count": len(delivered),
            "omitted_count": cut,
            "omitted_id_range": result["omitted_id_range"],
            "omitted_entry_ids": [e.entry_id for e in matched[:cut]],
            "serialized_chars": len(dumps(result)),
            **extra,
        }
        return result, PendingBoardDelivery(
            agent_id, agent_role, mode, cursor_before, cursor_after, audit
        )

    def commit_delivery(self, pending, **at):
        """Record the read, then move the cursor. An audit failure leaves it in place."""
        self._audit(
            f"{pending.mode}_read",
            pending.agent_id,
            pending.agent_role,
            at,
            cursor_before=pending.cursor_before,
            cursor_after=pending.cursor_after,
            **pending.audit,
        )
        self._cursors[pending.agent_id] = pending.cursor_after

    def record_failed_delivery(self, pending, *, reason, **at):
        """Best effort, because the caller is already raising the original error."""
        try:
            self._audit(
                "read_failed",
                pending.agent_id,
                pending.agent_role,
                at,
                mode=pending.mode,
                reason=reason,
                cursor_before=pending.cursor_before,
                cursor_after=pending.cursor_before,
                delivered_entry_ids=[],
                peer_delivered_entry_ids=[],
            )
        except Exception:
            logger.exception("Could not record a failed board read")

    def log_rejection(self, *, kind, agent_id, agent_role, code, reason, raw, details, **at):
        """Audit a refused call. The raw arguments may be anything the model sent."""
        try:
            args = json.loads(raw)
        except (TypeError, ValueError, RecursionError):
            args = None
        if kind == "post":
            args = args if isinstance(args, dict) else {}
            if self.mode == "b1":
                content = args.get("content")
                sent = {"content_chars": len(content) if isinstance(content, str) else None}
            else:
                entry_type = args.get("entry_type")
                sent = {"entry_type": entry_type if entry_type in ENTRY_TYPES else None}
            fields = {
                **sent,
                "serialized_chars": None,
                "stashed": False,
                **details,
            }
        else:
            mode = args.get("mode", "delta") if isinstance(args, dict) else None
            cursor = self.cursor_for(agent_id)
            fields = {
                "mode": mode if mode in ("delta", "history") else None,
                "cursor_before": cursor,
                "cursor_after": cursor,
            }
        self._audit(
            f"{kind}_rejected", agent_id, agent_role, at, code=code, reason=reason, **fields
        )

    def _audit(self, event, agent_id, agent_role, at, **fields):
        if self._audit_fp is None:
            return
        record = {
            "event": event,
            "board_mode": self.mode,
            "day": at["day"],
            "round": at["round_"],
            "sequence": at["sequence"],
            "sim_time": at["sim_time"],
            "agent_id": agent_id,
            "agent_role": agent_role,
            "call_id": at["call_id"],
            **fields,
        }
        self._audit_fp.write(dumps(record) + "\n")
        self._audit_fp.flush()
