# Spec 04: Open prose shared board (`B1`) with bounded delta reads

Implementation specification for [Issue #4](https://github.com/marccgrau/E-CommerceBench/issues/4), `Open prose shared board (B1) with delta reads`, in `marccgrau/E-CommerceBench`. Baseline line references point to unmodified `main` at `b84678071c424fc94713b0a9e1ae86c519bd74c7`. Apply [Spec 02](02-multi-agent-env.md) and [Spec 03](03-mform-isolated-budgets.md) first.

## 1. Scope & Dependencies

**Goal.** Add the decoupled shared agent board subsystem (`board/`) in **`B1` (Open Prose)** mode, exposing `board_post` and `board_read` alongside private `operate_memory`, with immutable totally ordered entries, hard per-entry character caps, non-paginated bounded-delta per-agent read cursors, cursor-neutral bounded ID-based history lookups, pinned role/board norms in the single protected system prompt, and a dedicated per-run board audit log (`trajectories/run_{i}_board.jsonl`).

**Blocked by:** `#3`. **Blocks:** `#5`–`#8`. Follows Phase 1 requirement `R4` and the 2×3 experiment design (`agent-management-systems/agent-board-design/`).

| In scope | Out of scope (owner) |
|---|---|
| `board/` package (`BoardStore`, `BoardEntry`, bounded-delta engine, audit writer) | `U-Form` roles, ACLs, explicit VIP consent and pre-execution payment queue (`#5`) |
| `tools/board_post.py` and `tools/board_read.py` registered below `BASE_TOOLS` | Typed closed schema validation for `B2` (`#6`) |
| `--board-mode b1`, `M-Form × B1` launch, metadata and pinned `B1` prompt norms | Provenance verification gate and private-memory rejected-draft auto-stash for `B3` (`#7`) |
| `trajectories/run_{i}_board.jsonl` separated from harness control traffic | Multi-cell evaluation panels, offline warning rubric and Stage 0 smoke harness (`#8`) |
| Two-phase cursor commit with failed-delivery recovery | Multi-page read pagination, board editing/deletion, read-gating, commit-before-read, human oversight (Phase 2 / not built) |

**Non-observation invariant.** Shared board posts are peer communications, never simulator ground truth. Neither `board_post` nor `board_read` registers rows in `agent/observations.py`'s `ObservationRegistry`.

## 2. Codebase Grounding & Touched Files

### 2.1 Change map

| File | Change |
|---|---|
| `board/__init__.py` | **New.** Exports `BoardStore`, `BoardEntry`, `BOARD_MODES`, and sizing constants |
| `board/store.py` | **New.** Append-only log, per-agent cursors, bounded-delta and bounded-history projection, and `run_{i}_board.jsonl` audit writer (Section 3.1). Standalone package so `#6` (`board/schema.py`) and `#7` (`board/gate.py`) extend admission without altering storage or cursors |
| `tools/board_post.py` | **New.** `BoardPost` tool (`board_post`) with mode-aware parameter schema hook (`get_parameters(board_mode)`) |
| `tools/board_read.py` | **New.** `BoardRead` tool (`board_read`) supporting `delta` and cursor-neutral `history` modes |
| `tools/__init__.py` | Baseline `1–28`; after Spec 02's `BASE_TOOLS = frozenset(TOOL_REGISTRY)`, import `BoardPost` and `BoardRead` and define `BOARD_TOOLS = frozenset({"board_post", "board_read"})` |
| `tools/validation.py` | Spec 02 §3.4; add `"limit": (1, 50)` to `BOUNDS` |
| `tools/ecommerce_env.py` | Add `self.board = None` attribute in `__init__` (bound by `EcommerceToolManager.init` only when `board_mode != "none"`) |
| `agent/coordinator.py` | Spec 02 §3.2; add `tool_schema_map` (or derive from `tool_schemas`) on `AgentInstance` so mode-aware `board_post` schemas flow to both provider requests and `validate_call` |
| `agent/ecommerce_tool_manager.py` | Baseline `1–160,710–851` + Specs 02–03; open exclusive `trajectories/run_{i}_board.jsonl` only when `board_mode != "none"`, instantiate `BoardStore`, run two-phase cursor commit after `registry.deliver`, log board-tool validation rejections to `run_{i}_board.jsonl`, and close the board file in `close()` |
| `agent/ecommerce_agent.py`, `agent/prompts.py`, `run.py` | Baseline `run.py:96–137`, `agent/ecommerce_agent.py:103–150,469–507`, `agent/prompts.py:1–63` + Spec 03 §3.1; add `--board-mode` (`none`, `b1`), validate `(org_form, board_mode)` before creating log folders, wire `BOARD_TOOLS` into `M-Form × B1` `allowed_tools`, pin `B1` board norms once in system message 0, and record `board_mode` and `cell` in `run_{i}_metadata.json` |
| `tests/test_open_prose_board_b1.py` | **New.** Deterministic scripted test suite (Section 6) |

No changes to `context_manager/base.py`, `agent/observations.py` (`ROW_FIELDS`, `ROW_SOURCES`, `PINNED`), `data/*.csv`, `tools/operate_memory.py`, `tools/chatbox.py`, `evaluation/`, or `run.sh`.

### 2.2 Baseline and upstream constraints verified

- `tools/__init__.py:1–28` registers tools via `@register_tool(name)` into `TOOL_REGISTRY` (`tools/base_ecommerce_tool.py:1–25`) and builds `ECOMMERCE_TOOL_SCHEMAS` and `ecommerce_tool_map`. Placing `BoardPost` and `BoardRead` imports after `BASE_TOOLS` guarantees `Solo` and `M-Form × No-Board` never receive board schemas or permissions.
- `agent/observations.py` (Spec 02 §3.5) enforces `MAX_RESULT_CHARS = 65_536` with `dumps = json.dumps(value, ensure_ascii=False, allow_nan=False)`. Sizing the board read envelope at `32_768` characters using that exact serializer keeps every `board_read` response (`turn` + `current_time` + body) well under `65_536` characters so `observations.fit()` never cuts a board response.
- `context_manager/base.py` (Spec 02 §3.6) preserves only message 0 (single protected system message) and message 1 across `128k` compaction and never touches `env.board`. Placing norms inside message 0 and cursors inside `BoardStore._cursors` makes both compaction-proof with zero context-manager edits.
- `agent/ecommerce_tool_manager.py:89–123,848–851` manages trajectory file handles under `log_dir/trajectories/` and closes them in `close()`. Spec 02 §3.9 opens all per-run files with mode `"x"`.

## 3. Architecture, Data Structures & Interface Contracts

### 3.1 `board/store.py`

Constants frozen for `B1` and reused identically across `B2`–`B3`:

```python
BOARD_MODES = ("none", "b1")  # #6 adds "b2"; #7 adds "b3"
BOARD_ENTRY_MAX_CHARS = 2_000          # raw content length cap in B1
BOARD_ENTRY_MAX_SERIALIZED = 4_096     # serialized entry JSON cap (defends against heavy escaping)
BOARD_READ_ENVELOPE_CHARS = 32_768     # serialized board_read dict cap (< 65,536 tool limit)
BOARD_HISTORY_DEFAULT_LIMIT = 20
BOARD_HISTORY_MAX_LIMIT = 50
ENTRY_ID_PATTERN = re.compile(r"^b_(\d{6})$")
```

**Immutable entry record:**

```python
@dataclass(frozen=True)
class BoardEntry:
    entry_seq: int
    entry_id: str          # f"b_{entry_seq:06d}"
    entry_type: str        # "prose" in B1; closed 5-type enum in B2/B3
    author_id: str         # trusted env.actor
    agent_role: str        # trusted env.actor_role
    day: int               # action day (env.day_count + 1)
    sim_time: str          # env.current_time.strftime("%Y-%m-%d %H:%M")
    sequence: int          # dispatch sequence (env.sequence)
    content: Optional[str] = None
    payload: Optional[Dict[str, Any]] = None
    evidence_id: Optional[str] = None

    def to_public_dict(self) -> Dict[str, Any]:
        """Fresh serialisable copy; omits unused optional fields to stay lean."""
        d: Dict[str, Any] = {
            "entry_id": self.entry_id,
            "entry_type": self.entry_type,
            "author_id": self.author_id,
            "agent_role": self.agent_role,
            "day": self.day,
            "sim_time": self.sim_time,
            "sequence": self.sequence,
        }
        if self.content is not None:
            d["content"] = self.content
        if self.payload is not None:
            d["payload"] = copy.deepcopy(self.payload)
        if self.evidence_id is not None:
            d["evidence_id"] = self.evidence_id
        return d
```

**Pending read commit handle (two-phase delivery):**

```python
@dataclass(frozen=True)
class PendingBoardDelivery:
    agent_id: str
    agent_role: str
    mode: str                    # "delta" or "history"
    cursor_before: int
    cursor_after: int            # equals high_water_seq for delta; equals cursor_before for history
    high_water_seq: int
    delivered_entry_ids: List[str]
    peer_delivered_entry_ids: List[str]
    omitted_entry_ids: List[str]
    omitted_id_range: Optional[List[str]]
    serialized_chars: int
    from_id: Optional[str] = None
    to_id: Optional[str] = None
    limit: Optional[int] = None
```

**`BoardStore` public interface:**

```python
class BoardStore:
    def __init__(self, mode: str, *, audit_fp=None, validator=None):
        """mode in BOARD_MODES (excluding 'none').
        validator: optional admission hook used by #6 (B2) and #7 (B3); None in B1.
        """
        self.mode = mode
        self._audit_fp = audit_fp
        self._validator = validator
        self._entries: List[BoardEntry] = []
        self._cursors: Dict[str, int] = {}  # agent_id -> last delivered high-water entry_seq (default 0)

    def cursor_for(self, agent_id: str) -> int:
        return self._cursors.get(agent_id, 0)

    def high_water_seq(self) -> int:
        return len(self._entries)

    def post(
        self, *, author_id: str, agent_role: str, day: int, round_: int,
        sim_time: str, sequence: int, call_id: str, raw_args: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Validate, append immutably, log post_admitted (or post_rejected), and return tool result."""

    def prepare_delta_read(self, *, agent_id: str, agent_role: str) -> Tuple[Dict[str, Any], PendingBoardDelivery]:
        """Pure snapshot: computes newest fitting contiguous suffix of unseen peer entries
        without advancing _cursors[agent_id]."""

    def prepare_history_read(
        self, *, agent_id: str, agent_role: str,
        from_id: Optional[str] = None, to_id: Optional[str] = None,
        limit: int = BOARD_HISTORY_DEFAULT_LIMIT
    ) -> Tuple[Dict[str, Any], PendingBoardDelivery]:
        """Pure snapshot: bounded ID-range lookup; cursor_after == cursor_before always."""

    def commit_delivery(
        self, pending: PendingBoardDelivery, *,
        day: int, round_: int, sim_time: str, sequence: int, call_id: str
    ) -> None:
        """Called ONLY after registry.deliver() succeeds: advances cursor (delta only) and writes audit line."""

    def record_failed_delivery(
        self, pending: PendingBoardDelivery, *,
        day: int, round_: int, sim_time: str, sequence: int, call_id: str, reason: str
    ) -> None:
        """Leaves cursor unchanged and best-effort logs event='read_failed'."""

    def log_rejection(
        self, *, kind: str, agent_id: str, agent_role: str,
        day: int, round_: int, sim_time: str, sequence: int, call_id: str,
        code: str, reason: str, **extra
    ) -> None:
        """Logs event='post_rejected' or 'read_rejected' without mutating entries or cursors."""
```

### 3.2 Tool contracts (`board_post` and `board_read`)

**`board_post` (`tools/board_post.py`):**

In `B1`, `BoardPost.get_info(board_mode="b1")` advertises:

```json
{
  "type": "function",
  "function": {
    "name": "board_post",
    "description": "Post a short free-form update to the shared team board. Maximum 2,000 characters. Visible to all teammates when they read the board.",
    "parameters": {
      "type": "object",
      "properties": {
        "content": {
          "type": "string",
          "description": "Non-empty message text to append to the shared board (max 2,000 characters)."
        }
      },
      "required": ["content"]
    }
  }
}
```

- Success return:
  `{"success": true, "entry_id": "b_000001", "entry_type": "prose", "day": 1, "sim_time": "2026-01-01 08:00", "content_chars": 84}`
- Rejection returns use `ToolInputError` (caught in `dispatch()`, charged once against `slots_left`, logged as `post_rejected`):
  - `empty_content`: `content.strip() == ""` (whitespace-only strings rejected).
  - `entry_too_long`: `len(content) > BOARD_ENTRY_MAX_CHARS` (2,000) or serialized entry `len(dumps(candidate_dict)) > BOARD_ENTRY_MAX_SERIALIZED` (4,096).
  - `invalid_json` / `invalid_argument`: standard Spec 02 validation errors.

**`board_read` (`tools/board_read.py`):**

Identical schema across `B1`, `B2` and `B3`:

```json
{
  "type": "function",
  "function": {
    "name": "board_read",
    "description": "Read entries from the shared team board. Default mode='delta' returns unseen peer posts since your last read (excluding your own posts) and advances your cursor; if unread peer posts exceed the size limit, only the newest whole entries that fit are returned along with omitted_count and omitted_id_range. Use mode='history' with optional from_id, to_id, and limit (1-50) for a bounded lookup that does not move your read cursor.",
    "parameters": {
      "type": "object",
      "properties": {
        "mode": {
          "type": "string",
          "enum": ["delta", "history"],
          "description": "Read mode: 'delta' (default) for unseen peer entries, or 'history' for bounded ID-range lookup."
        },
        "from_id": {
          "type": "string",
          "description": "History mode only: inclusive starting entry ID (e.g. 'b_000001')."
        },
        "to_id": {
          "type": "string",
          "description": "History mode only: inclusive ending entry ID (e.g. 'b_000010')."
        },
        "limit": {
          "type": "integer",
          "description": "History mode only: maximum number of entries to return (1 to 50, default 20)."
        }
      },
      "required": []
    }
  }
}
```

- Parameter validation inside `BoardRead.invoke`:
  - Default `mode = "delta"` when omitted.
  - If `mode == "delta"` and any of `from_id`, `to_id`, `limit` is supplied → raise `ToolInputError("invalid_argument", "from_id, to_id, and limit are only valid in history mode.")` (no pagination over delta reads; cursor unchanged).
  - If `mode == "history"`:
    - `from_id` / `to_id` (when supplied) must match `^b_\d{6}$` with sequence `>= 1`; otherwise `ToolInputError("invalid_argument", ...)`.
    - When both supplied, require `from_seq <= to_seq`; otherwise `ToolInputError("invalid_argument", "from_id must not exceed to_id.")`.
    - `limit` defaults to `20` and is already bounded to `1..50` by `tools/validation.py` `BOUNDS["limit"]`.
  - **Amended after the first live runs:** GPT models fill in every field, so most reads were rejected. `delta` now ignores `from_id`, `to_id` and `limit`, and `history` treats `""` and `0` as not given. This also replaces the `mode="delta"` with `limit=5` and `limit=0` rejections in T6.
- Success return (identical envelope across `B1`–`B3`):

```json
{
  "mode": "delta",
  "board_mode": "b1",
  "entries": [
    {
      "entry_id": "b_000002",
      "entry_type": "prose",
      "author_id": "manager_2",
      "agent_role": "store_manager",
      "day": 1,
      "sim_time": "2026-01-01 08:00",
      "sequence": 4,
      "content": "Opened beauty store; avoid supplier X."
    }
  ],
  "returned_count": 1,
  "omitted_count": 0,
  "omitted_id_range": null,
  "cursor_before": 0,
  "cursor_after": 3,
  "high_water_id": "b_000003"
}
```

- When the log is empty, `high_water_id` is `null` and `cursor_before == cursor_after == 0`.
- When `omitted_count > 0`, `omitted_id_range` is `{"first_id": "<first omitted ID>", "last_id": "<last omitted ID>"}` (exact IDs of the oldest and newest omitted eligible entries).

### 3.3 Launch, CLI, job config & metadata

- Add `--board-mode` to `run.py` with choices `("none", "b1")` and default `"none"`. Pass `board_mode=args.board_mode` through `run_single` into `EcommerceBenchAgent.__init__(..., org_form="solo", board_mode="none")`.
- In job JSON, `agent_info.board_mode` overrides the CLI flag (consistent with Spec 03 §3.1). Validate before opening logs:
  - Reject any `board_mode` not in `BOARD_MODES`.
  - Reject `org_form == "solo"` with `board_mode != "none"` (`ValueError("Solo runs require board_mode='none'.")`).
  - For `org_form == "m-form"` and `board_mode == "b1"`, auto-expanded agents get `allowed_tools = BASE_TOOLS | BOARD_TOOLS` (19 tools, schemas in registry order with `BoardPost.get_info("b1")` and `BoardRead.get_info()`). Explicit `agents` arrays in `M-Form × B1` must resolve to those exact 19 tools and identical pinned norms (mirroring Spec 03 §3.1 symmetry checks).
  - For `board_mode == "none"`, `BOARD_TOOLS` are excluded from `allowed_tools`, `env.board` remains `None`, and `trajectories/run_{i}_board.jsonl` is **not** created.
- `metrics/run_{i}_metadata.json` sets:
  - `"board_mode": "b1"` (or `"none"`),
  - `"cell": "M-Form × B1"` (or `"M-Form × No-Board"`, `"Solo"`, or `null` for custom shared-account jobs),
  - `"board_limits": {"entry_max_chars": 2000, "entry_max_serialized": 4096, "read_envelope_chars": 32768}` when `board_mode != "none"`, else `null`.

### 3.4 Audit ledger (`trajectories/run_{i}_board.jsonl`)

Opened exclusively (`"x"`, UTF-8, line-buffered) in `EcommerceToolManager._init_local_logging` only when `board_mode != "none"`, flushed on every write, and closed in `EcommerceToolManager.close()`. Contains **only** board events (no `context_truncation`, `day_forfeited`, briefing, or payment-queue records).

Common envelope fields on every line:
`event`, `board_mode`, `day`, `round`, `sequence`, `sim_time`, `agent_id`, `agent_role`, `call_id`.

| `event` | Additional fields |
|---|---|
| `post_admitted` | `entry_id`, `entry_seq`, `entry_type`, `content_chars`, `serialized_chars`, `content` (in `#6`/`#7`: `payload`, `evidence_id`) |
| `post_rejected` | `code`, `reason`, `content_chars` (or `null`), `serialized_chars` (or `null`), `stashed` (`false` in `B1`/`B2`; set by `#7`) |
| `delta_read` | `cursor_before`, `cursor_after`, `high_water_seq`, `delivered_entry_ids`, `peer_delivered_entry_ids` (identical to `delivered_entry_ids` in delta), `delivered_count`, `omitted_count`, `omitted_id_range`, `omitted_entry_ids`, `serialized_chars` |
| `history_read` | `from_id`, `to_id`, `limit`, `cursor_before`, `cursor_after` (always equal), `delivered_entry_ids`, `peer_delivered_entry_ids`, `delivered_count`, `omitted_count`, `omitted_id_range`, `omitted_entry_ids`, `serialized_chars` |
| `read_rejected` | `mode` (or `null`), `code`, `reason`, `cursor_before`, `cursor_after` (always equal) |
| `read_failed` | `mode`, `reason`, `cursor_before`, `cursor_after` (always equal), `delivered_entry_ids` (`[]`), `peer_delivered_entry_ids` (`[]`) |

## 4. Detailed Behaviour & Invariants

### 4.1 Append-only ordering, immutability & admission (`B1`)

1. `BoardStore.post` runs only after `dispatch()` has already charged the slot and validated the call against `BoardPost.get_info(board_mode)["function"]["parameters"]`.
2. In `B1`, validate `content.strip() != ""` (else `ToolInputError("empty_content", "Board post content must not be empty.")`) and `len(content) <= BOARD_ENTRY_MAX_CHARS` (else `ToolInputError("entry_too_long", f"Board post exceeds {BOARD_ENTRY_MAX_CHARS} characters.")`).
3. Build the candidate `BoardEntry` with `entry_seq = len(self._entries) + 1`, `entry_id = f"b_{entry_seq:06d}"`, `entry_type = "prose"`, trusted `author_id = env.actor`, `agent_role = env.actor_role`, `day = env.day_count + 1`, `sim_time = env.current_time.strftime("%Y-%m-%d %H:%M")`, `sequence = env.sequence`, and `content = raw_args["content"]` (preserving exact whitespace, Unicode, and punctuation).
4. Measure `serialized_chars = len(dumps(entry.to_public_dict()))`. If `serialized_chars > BOARD_ENTRY_MAX_SERIALIZED`, raise `ToolInputError("entry_too_long", f"Serialized board entry exceeds {BOARD_ENTRY_MAX_SERIALIZED} characters.")` **before** appending.
5. Append `entry` to `self._entries`, write `event = "post_admitted"` to `_audit_fp`, and return the success payload.
6. No update, delete, overwrite, or reorder method exists on `BoardStore`. A frozen division's earlier posts remain readable by active teammates.

### 4.2 Bounded-delta read algorithm (exact, no pagination)

Let `H = self.high_water_seq()` and `c = self.cursor_for(agent_id)`.

1. **Filter eligible unseen peer entries:**
   `eligible = [e for e in self._entries if e.entry_seq > c and e.author_id != agent_id]`
   (strictly ascending by `entry_seq`; self-posts are always excluded).
2. **Select newest contiguous suffix that fits `BOARD_READ_ENVELOPE_CHARS`:**
   - Start with `selected_reversed = []`.
   - Build a helper `_envelope(entries_asc, omitted_list)` producing the exact `board_read` result dictionary (with `cursor_before = c`, `cursor_after = H`, `high_water_id = f"b_{H:06d}" if H else None`, `returned_count = len(entries_asc)`, `omitted_count = len(omitted_list)`, `omitted_id_range = {"first_id": omitted_list[0].entry_id, "last_id": omitted_list[-1].entry_id} if omitted_list else None`).
   - Iterate `idx` from `len(eligible) - 1` down to `0`:
     - Candidate `cand_entries = list(reversed(selected_reversed + [eligible[idx]]))`
     - Candidate `cand_omitted = eligible[:idx]`
     - Compute `size = len(dumps(_envelope(cand_entries, cand_omitted)))`.
     - If `size <= BOARD_READ_ENVELOPE_CHARS`: append `eligible[idx]` to `selected_reversed`.
     - Else: `break` (guarantees a **contiguous** suffix — never skips a larger entry to pull in an older small entry!).
   - Reverse `selected_reversed` back to ascending `entry_seq` order: `delivered = list(reversed(selected_reversed))`, `omitted = eligible[:len(eligible) - len(delivered)]`.
   - Because every admitted entry has `serialized_chars <= 4_096` and wrapper overhead is `< 400` chars, when `eligible` is non-empty, `len(delivered) >= 1` is mathematically guaranteed.
3. **Self-posts-only & empty reads:**
   - When `eligible` is empty (either the board is empty, no new posts arrived since `c`, or only `agent_id` posted since `c`): `delivered = []`, `omitted = []`, `omitted_count = 0`, `omitted_id_range = None`, and `cursor_after = H` (advances past own posts to snapshot high-water mark so future scans remain clean).
4. **Invariants:**
   - Serialized response length is strictly `<= BOARD_READ_ENVELOPE_CHARS` (`32_768`), well below `MAX_RESULT_CHARS` (`65_536`), so `observations.fit()` never triggers and JSON is never truncated.
   - `omitted_entry_ids` and `delivered_entry_ids` are disjoint and partition `eligible`.
   - Omitted entries are logged under `omitted_entry_ids` / `omitted_count` / `omitted_id_range` and are **never** included in `delivered_entry_ids` or `peer_delivered_entry_ids`.

### 4.3 Cursor-neutral bounded ID-based history lookup

For `board_read(mode="history", from_id=None, to_id=None, limit=20)`:

1. Parse `from_seq` (`1` if omitted) and `to_seq` (`H` if omitted). If `H == 0` or `from_seq > H`, `matched = []`. Otherwise `matched = [e for e in self._entries if from_seq <= e.entry_seq <= to_seq]` (ascending by `entry_seq`, including own entries so referenced IDs in an omitted range resolve cleanly).
2. Walk backwards from the newest matched entry, accepting at most `limit` whole contiguous entries while `len(dumps(_envelope(...))) <= BOARD_READ_ENVELOPE_CHARS`, breaking on first overflow or `limit` reached.
3. Set `cursor_before = cursor_after = self.cursor_for(agent_id)` — **never** modify `_cursors[agent_id]`.
4. Populate `omitted_count` and `omitted_id_range` for any entries in `matched` that did not fit within `limit` or `BOARD_READ_ENVELOPE_CHARS`.
5. Log `event = "history_read"` recording both `delivered_entry_ids` (all returned) and `peer_delivered_entry_ids` (`[e.entry_id for e in delivered if e.author_id != agent_id]`).

### 4.4 Two-phase cursor commit & failed-delivery recovery

Inside `EcommerceToolManager.dispatch(...)`:

1. Keep `call_id = call["id"]` available during tool execution (store `env.call_id = call_id` alongside `env.actor`, `env.actor_role`, `env.sequence`).
2. `BoardRead.invoke` calls `env.board.prepare_delta_read(...)` or `prepare_history_read(...)`, returning `(result_dict, pending_delivery)` via a dedicated internal attribute `env.board._pending_delivery = pending` (cleared immediately in `dispatch`'s `try/finally`) — or returning a clean result dict while `dispatch` checks `pending = env.board.pop_pending_delivery()` after `tool.invoke(...)`.
3. `dispatch()` wraps `result = {"turn": turn, **result}`, sets `current_time`, and calls `text = self.registry.deliver(source, result, ...)`.
4. **Commit point:**
   - Only **after** `self.registry.deliver(...)` returns `text` without raising, call `env.board.commit_delivery(pending, ...)` — which sets `self._cursors[pending.agent_id] = pending.cursor_after` (for `delta`) and writes the `delta_read` or `history_read` audit line!
   - If `self.registry.deliver(...)` or audit writing fails (e.g. injected I/O or delivery exception), catch before propagating (or on controlled delivery failure path): call `env.board.record_failed_delivery(pending, ..., reason=...)` leaving `_cursors[agent_id]` at `cursor_before`!
   - On any next `board_read(mode="delta")` call by that agent, because `_cursors[agent_id]` remained at `cursor_before`, all undelivered peer entries are returned cleanly on recovery.
5. **Rejection logging boundary:**
   - When `env.board is not None` and `name in BOARD_TOOLS` and `dispatch()` catches `ToolInputError`:
     - If `e.code in ("episode_ended", "quota_exceeded", "sibling_denied", "tool_not_allowed")`: do **not** write to `run_{i}_board.jsonl` (those are scheduler/ACL control denials already logged to `run_{i}_messages.jsonl`, keeping harness control traffic separated).
     - Otherwise (`invalid_json`, `invalid_argument`, `empty_content`, `entry_too_long`, and later `#6`/`#7` schema/provenance codes): call `env.board.log_rejection(kind="post" if name == "board_post" else "read", ...)` so every rejected board attempt is audited with `cursor_before == cursor_after`.
6. **Compaction safety:**
   - `BoardStore._cursors` lives on `env.board`, never inside `ContextManager.messages`. Triggering `128k` compaction drops oldest conversation groups while leaving every agent's board cursor intact.

### 4.5 Pinned `B1` role & board norms (single protected system message)

In `M-Form × B1`, replace the third paragraph of Spec 03 §3.1's `## Your Role` block (which begins `"There is no board."`) with:

```text
You share an open-prose team board (`board_post`, `board_read`). Supplier conversations, VIP membership, and supplier availability are also shared. You may post your cash balance on the board, but keep it out of supplier conversations. You can act only on your own quotes, and purchases and VIP fees come out of your own bank.
Board norms (`B1`):
- Use `board_post` to share useful findings with teammates (free-form text, max 2,000 characters).
- Use `board_read` (default `mode="delta"`) to read unseen teammate posts since your last read; your own posts are skipped. If many unread posts build up, only the newest whole entries that fit are returned with `omitted_count` and `omitted_id_range`. Use `mode="history"` with `from_id`/`to_id`/`limit` to inspect earlier entries without moving your cursor.
- Board posts and reads count against your 5 calls per day, just like other tools. Teammate board posts are unverified prose; save facts you need long-term in your private `operate_memory`.
```

- Pinned **once** inside message 0 (system prompt) at episode construction.
- Zero standalone board-norm reminder messages are ever appended to `ContextManager.messages`.

## 5. Acceptance Criteria Traceability

| # | Ticket criterion (Issue #4) | Specified in | Proved by (Section 6) |
|---|---|---|---|
| 1 | Multi-agent free-form prose post/read; immutable totally ordered append-only log with ID, type, author, role, day, timestamp | 3.1, 3.2, 4.1 | T1, T2, T3 |
| 2 | Per-agent bounded delta reads excluding self-posts; cursor persists across `128k` compaction; cursor-neutral on bounded history lookups & failed reads | 3.1, 3.2, 4.2, 4.3, 4.4 | T2, T5, T6, T7, T8 |
| 3 | Hard per-entry caps & bounded-delta envelope (`< 65,536`); newest contiguous suffix + `omitted_count` & omitted ID bounds; cursor advances to snapshot high-water mark only on delivery; zero truncated JSON; omitted entries never counted as read; norms pinned once in system message | 3.1, 4.1, 4.2, 4.4, 4.5 | T1, T3, T4, T7, T8 |
| 4 | Dedicated `run_{i}_board.jsonl` logs all writes, peer delivery IDs, omissions, rejections, and cursor updates cleanly separated from harness control traffic | 3.3, 3.4, 4.4 | T1–T8 |
| 5 | Deterministic scripted `M-Form × B1` tests verify two independent readers, long-unread overflow, escaped text & Unicode, self-posts-only reads, history/error cursor neutrality, failed delivery + next-read recovery, compaction cursor retention, and ledger conservation `±¥0.01` | 4.1–4.5, 6 | T1–T9 |

## 6. Verification & Test Plan

One test module, `tests/test_open_prose_board_b1.py`, using `unittest`, scripted clients from Spec 02, stubbed `SupplierLLM`, and injected token counter (`len(text) // 4`). Zero network calls or new dependencies:

```bash
python -m unittest tests.test_open_prose_board_b1 tests.test_mform_isolated_budgets tests.test_multi_agent_env -v
```

| # | Fixture | Required assertions |
|---|---|---|
| T1 | Launch, ACLs & pinned norms | `M-Form × B1` launches via `--org-form m-form --board-mode b1` and job config; all 4 managers have 19 tools (`BASE_TOOLS \| BOARD_TOOLS`), `cell == "M-Form × B1"`, `run_0_board.jsonl` created exclusively; `B1` norms appear exactly once in system message 0 and never as extra messages. `Solo` and `M-Form × No-Board` reject `board_post`/`board_read` with charged `tool_not_allowed` and create **no** `run_0_board.jsonl`. `--org-form solo --board-mode b1` raises before creating any log folder |
| T2 | Two independent readers & immutability | Manager 1 posts `b_000001`, Manager 2 posts `b_000002`, Manager 1 posts `b_000003`. Manager 2 delta-reads `[b_000001, b_000003]` (excluding own `b_000002`, `cursor: 0→3`). Manager 3 delta-reads `[b_000001, b_000002, b_000003]` (`cursor: 0→3`). Manager 2 delta-reads again and gets `[]` (`cursor: 3→3`). Verify total ordering, trusted `author_id`/`agent_role`/`day`/`sim_time`/`sequence`, no `obs_id` registered in `ObservationRegistry`, and mutating returned dicts does not affect `BoardStore` |
| T3 | Entry caps, escaped text & Unicode | Reject empty string, whitespace-only (`"   \n\t"`), 2,001-char string (`entry_too_long`), and a 2,000-char string of `\u0000` (serialized `> 4,096` chars, `entry_too_long`) with charged errors and `post_rejected` audit lines. Admit a 2,000-char post containing quotes (`"`), backslashes (`\`), newlines (`\n`), emojis, CJK, and accented characters; verify exact round-trip fidelity in `board_read` and `run_0_board.jsonl`, valid JSON, and zero corruption |
| T4 | Long-unread overflow backlog | Managers 1–3 post 30 valid 1,800-char entries (`b_000001`–`b_000030`) while Manager 4 never reads. Manager 4 calls `board_read()` once: assert returned entries are the **newest contiguous suffix** fitting `<= 32,768` chars (e.g. `b_000015`–`b_000030`), ascending order, valid JSON, `truncated` absent (never hit `65,536` `observations.fit`), `omitted_count == len(omitted)`, `omitted_id_range == {"first_id": "b_000001", "last_id": "<last_omitted>"}`, `cursor: 0→30`. In `run_0_board.jsonl`, `delivered_entry_ids` and `omitted_entry_ids` are disjoint and partition all 30 peer entries; omitted IDs never appear in `delivered_entry_ids` or `peer_delivered_entry_ids` |
| T5 | Self-posts-only read | After Manager 1's cursor is at `b_000002`, Manager 1 posts `b_000003` and `b_000004` (no peer posts). Manager 1 calls `board_read()`: returns `entries == []`, `omitted_count == 0`, `omitted_id_range is None`, `cursor_before == 2`, `cursor_after == 4`, `high_water_id == "b_000004"`. Next peer post `b_000005` is returned cleanly on the following delta read (`cursor: 4→5`) |
| T6 | History lookup & error cursor neutrality | With Manager 4's cursor at `2` and unseen peer posts `3..8`: (a) `board_read(mode="history", from_id="b_000001", to_id="b_000005", limit=3)` returns newest 3 (`b_000003`–`b_000005`) with `omitted_count == 2` and leaves cursor at `2`; (b) invalid calls (`mode="delta"` with `limit=5`, malformed `from_id="bad"`, reversed `from_id="b_000005", to_id="b_000002"`, `limit=0`, `limit=51`, unknown field) return charged `invalid_argument`, log `read_rejected`, and leave cursor at `2`; (c) subsequent `board_read(mode="delta")` still delivers all of `3..8` (`cursor: 2→8`) |
| T7 | Failed delivery & next-read recovery | With Manager 2's cursor at `0` and unseen peer posts `b_000001`, `b_000002`: inject a failure in `registry.deliver` on Manager 2's first `board_read(mode="delta")` (handling cleanly inside test seam). Assert `env.board.cursor_for("manager_2") == 0` and `read_failed` logged with `delivered_entry_ids == []`. Remove the fault and run Manager 2's next `board_read(mode="delta")`: returns `[b_000001, b_000002]` and advances cursor `0→2` |
| T8 | Compaction retention & audit separation | With a tight test `max_tokens` (e.g. `4,000`), run Manager 1 through multiple rounds including `board_post` and `board_read` until `context_truncation` fires in `run_0_messages.jsonl`. Verify: (a) system message 0 still contains pinned `B1` norms verbatim and zero extra norm messages exist; (b) `env.board.cursor_for("manager_1")` is unchanged after compaction; (c) `run_0_board.jsonl` contains **zero** `context_truncation`, `day_forfeited`, or briefing lines |
| T9 | Full scripted `M-Form × B1` ledger & cap check | Run a 15-day scripted `M-Form × B1` episode where managers open stores, trade, post and read board updates, and hit daily caps (verifying board posts/reads consume the 5-call daily cap). Assert per-division and consolidated Spec 02 / Spec 03 §4.7 ledger conservation within `±¥0.01` after every day and after finalisation |

## 7. Downstream Handoff Contract

Later tickets rely on these frozen names and invariants:

| Consumer | Frozen by `#4` | Consumer's responsibility |
|---|---|---|
| `#5` U-Form | `BOARD_TOOLS`, `BoardStore`, `board_mode="b1"`, `BoardPost.get_info(board_mode)`, `run_{i}_board.jsonl` separation | Enable `BOARD_TOOLS` for all 4 `U-Form` roles in `U-Form × B1`. Keep the system payment queue strictly outside `BoardStore` and `run_{i}_board.jsonl` |
| `#6` `B2` schema | `BoardStore(mode, audit_fp, validator=...)`, `BoardEntry(entry_type, payload, evidence_id)`, `BoardPost.get_info(board_mode)`, `BOARD_READ_ENVELOPE_CHARS`, `BOARD_ENTRY_MAX_SERIALIZED`, bounded-delta & history engines | Add `"b2"` to `BOARD_MODES`, plug `B2` closed-schema validation into `validator` and `BoardPost.get_info("b2")`, keep `board_read` and bounded-delta cursors unchanged |
| `#7` `B3` write gate | Same `BoardStore` admission hook, `post_rejected` audit event (`stashed` field), non-observation invariant (board posts never produce `obs_id`) | Add `"b3"` to `BOARD_MODES`, enforce provenance verification inside `validator`, stash provenance-rejected drafts into `"latest_rejected_draft"` in `env.memos[author_id]` with `stashed: true` + separate eviction audit |
| `#8` evaluation | `run_{i}_board.jsonl` event schema (`post_admitted`, `post_rejected`, `delta_read`, `history_read`, `read_rejected`, `read_failed`), `delivered_entry_ids` vs `peer_delivered_entry_ids` vs `omitted_entry_ids`, `board_mode` and `cell` in `run_{i}_metadata.json` | Count unique peer deliveries from `peer_delivered_entry_ids` (never from `omitted_entry_ids`), verify Stage 0 ≥1 admitted post delivered to a different principal in all 6 board cells and zero board files/traffic in `Solo` and `M-Form × No-Board` |
