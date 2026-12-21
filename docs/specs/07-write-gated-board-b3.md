# Spec 07: Write-gated verified board mode (`B3`)

Implementation specification for [Issue #7](https://github.com/marccgrau/E-CommerceBench/issues/7), `Write-gated verified board mode (B3)`, in `marccgrau/E-CommerceBench`. Baseline line references point to unmodified `main` at `b84678071c424fc94713b0a9e1ae86c519bd74c7`. Apply [Spec 02](02-multi-agent-env.md) through [Spec 06](06-typed-schema-board-b2.md) first.

## 1. Scope & Dependencies

**Goal.** Add the **`B3` (Write-Gated Verified + Private Retention)** board governance mode on top of Spec 06's exact closed 5-type schema, Spec 04's bounded delta cursors, and Spec 05's system-owned `U-Form` payment queue. Every shared `fact`, `fail`, or `order_proposal` must pass deterministic observation-ID provenance verification against `#2`/`#5`'s `ObservationRegistry`; bounded valid-format submissions that fail provenance verification are refused from the shared board and automatically stashed into a single bounded, protected `"latest_rejected_draft"` slot in the author's 20-slot private `operate_memory` (overwriting any prior auto-draft first, else using free space, else **evicting the oldest manual note at 20/20**).

**Blocked by:** `#6`. **Blocks:** `#8`. Follows Phase 1 requirement `R4` and the 2×3 experiment design (`agent-management-systems/agent-board-design/`).

**Construct framing.** Because `B3` couples provenance verification with automatic private-memory retention of rejected drafts, `B3 − B2` identifies **provenance verification + private retention** (never provenance gating alone).

| In scope | Out of scope (owner) |
|---|---|
| `board/gate.py`: deterministic `ObservationRegistry` provenance verification + live-state rechecking for `current` balances and pending terms | Multi-cell evaluation panels, offline `B2`/`B3` diagnostic rubric, BadSpend decision rule & Stage 0 smoke harness (`#8`) |
| Protected `"latest_rejected_draft"` private-memory slot, 3-branch auto-stash with oldest-manual eviction at 20/20, title-collision protection | Changing `B2`'s closed schema, bounded delta cursors, or `U-Form` `PaymentQueue` (explicitly frozen) |
| `--board-mode b3`, `M-Form × B3`, `U-Form × B3`, pinned `B3` system norms, separate `draft_stashed` & `manual_memo_evicted` board audit records | Human approval/oversight overlays, dissent slots, commit-before-read gates (Phase 2) |

## 2. Codebase Grounding & Touched Files

### 2.1 Change map

| File | Change |
|---|---|
| `board/gate.py` | **New.** Deterministic `verify_b3_provenance(...)` verifier and `stash_rejected_draft(...)` private-retention helper (Section 3.1–3.2). Separate module so `B2` (`board/schema.py`) stays strictly pure syntax validation |
| `board/__init__.py`, `board/store.py` | Extend `BOARD_MODES` to `("none", "b1", "b2", "b3")`; in `b3` mode run `validate_b2_post` + serialized-size check **first** (no stashing on failure), then `verify_b3_provenance`; on `ProvenanceError`, invoke `stash_rejected_draft`, log `post_rejected` (`stashed: true`), `draft_stashed`, and (when triggered) `manual_memo_evicted` to `trajectories/run_{i}_board.jsonl`, and return the charged structured error with stash metadata |
| `tools/operate_memory.py` | Baseline `1–119` + Spec 02 §3.10; define `AUTO_DRAFT_SLOT_TITLE = "latest_rejected_draft"`; reject manual `add` and `update` targeting `AUTO_DRAFT_SLOT_TITLE` (title-collision protection); allow manual `get`, `list`, and `delete` at normal 1-slot call cost |
| `agent/ecommerce_tool_manager.py`, `agent/ecommerce_agent.py`, `agent/prompts.py`, `run.py` | Extend `--board-mode` choices with `"b3"`, wire `M-Form × B3` and `U-Form × B3` cells, pass `registry=self.registry` and `env=self.env` to `BoardStore` for `b3`, pin `B3` board norms once in system message 0, and record `cell = "M-Form × B3"` / `"U-Form × B3"` in `run_{i}_metadata.json` |
| `tests/test_write_gated_board_b3.py` | **New.** Replays `#6`'s scripted fixture suite with `board_mode="b3"` plus full provenance, stash, eviction, title-collision, compaction, and sibling-isolation tests (Section 6) |

No changes to `board/schema.py`, `tools/board_post.py` (`get_info("b3")` is already identical to `"b2"`), `tools/board_read.py`, `tools/payment_queue.py`, `agent/observations.py`, `context_manager/base.py`, or `data/*.csv`.

### 2.2 Upstream guarantees relied upon

- **Exact schema parity (`Spec 06 §3`):** `B3` uses `board/schema.py:validate_b2_post` and `BoardPost.get_info("b3")` verbatim — zero schema divergence between `B2` and `B3`.
- **Viewer-isolated observations (`Spec 02 §3.5`, `Spec 05 §3.5`):** `registry.get(obs_id, agent_id)` returns `None` whenever `obs_id` does not exist, belonged to a truncated row never stamped with an ID, or did not list `agent_id` in `obs.viewers`. Calling `get` is pure read-only and never widens `obs.viewers`.
- **Non-observation invariant (`Spec 04 §1`, `Spec 02 §3.5`):** Neither `operate_memory`, `board_post`, `board_read`, raw `pending_deliveries`, hidden `defective` flags, nor supplier NPC prose produce `obs_id` records.
- **Zero-sold return rates (`Spec 02 §3.10`):** `trace_return_sources` sets `realized_return_rate = None` whenever `units_sold == 0`.
- **FIFO dict order (`tools/operate_memory.py`):** `env.memos[agent_id]` is a standard Python `dict` preserving insertion order across `add`/`update`/`delete`.

## 3. Architecture, Data Structures & Interface Contracts

### 3.1 `board/gate.py` — provenance error & verification contract

```python
AUTO_DRAFT_SLOT_TITLE = "latest_rejected_draft"
DRAFT_MAX_CHARS = 4_096

PROVENANCE_ERROR_CODES = frozenset({
    "provenance_missing",
    "provenance_not_found",
    "provenance_kind_mismatch",
    "provenance_scope_mismatch",
    "provenance_entity_mismatch",
    "provenance_field_unavailable",
    "provenance_value_mismatch",
    "provenance_as_of_mismatch",
    "provenance_stale_live_state",
})


class ProvenanceError(ToolInputError):
    """Raised ONLY for bounded, schema-valid, ACL-valid B3 submissions that fail provenance."""
```

**Public functions in `board/gate.py`:**

- `verify_b3_provenance(*, env, registry, author_id: str, entry_type: str, payload: Dict[str, Any], evidence_id: Optional[str], current_day: int) -> None`
  - Returns `None` on verification pass; raises `ProvenanceError(code, message)` on any failure.
  - Passthrough immediately (`return None`) when `entry_type in ("restock_request", "decision")`.
- `stash_rejected_draft(*, env, author_id: str, day: int, sequence: int, entry_type: str, payload: Dict[str, Any], evidence_id: Optional[str], code: str, reason: str) -> Dict[str, Any]`
  - Applies the 3-branch auto-stash rule to `env.memos.setdefault(author_id, {})` and returns `{"stash_slot": AUTO_DRAFT_SLOT_TITLE, "overwrote_prior_draft": bool, "evicted_manual_title": Optional[str], "memo_count_after": int}`.

### 3.2 Protected private-memory slot (`tools/operate_memory.py`)

Add one constant and one guard in `OperateMemory.invoke`:

```python
AUTO_DRAFT_SLOT_TITLE = "latest_rejected_draft"
```

- For `action in ("add", "update")` when `title == AUTO_DRAFT_SLOT_TITLE`:
  return `{"error": "Memo title 'latest_rejected_draft' is reserved for system-stashed rejected board drafts. Choose a different title."}` (charged normal slot, zero mutation of `memos`).
- For `action in ("get", "list", "delete")`: works normally on `AUTO_DRAFT_SLOT_TITLE` (1 normal daily call slot; `delete` frees the slot; `get`/`list` never register an `ObservationRegistry` record).

**Stashed draft content (bounded JSON string, `<= 4_096` chars):**

```json
{
  "status": "unverified_rejected_board_draft",
  "valid_as_provenance": false,
  "rejected_day": 3,
  "rejected_sequence": 14,
  "rejection_code": "provenance_value_mismatch",
  "rejection_reason": "Claimed price 80.00 does not match obs_000002 displayed price 229.41.",
  "entry_type": "fact",
  "evidence_id": "obs_000002",
  "payload": { "...": "..." }
}
```

### 3.3 `run_{i}_board.jsonl` audit records added by `B3`

Retain every Spec 04 & Spec 06 event unchanged, and on every `ProvenanceError` write in exact order:

1. `event = "post_rejected"`: common envelope + `code`, `reason`, `entry_type`, `evidence_id`, `payload`, `stashed: true`, `stash_slot: "latest_rejected_draft"`, `overwrote_prior_draft: bool`, `evicted_manual_title: str | None`.
2. `event = "draft_stashed"`: common envelope + `stash_slot: "latest_rejected_draft"`, `rejection_code`, `entry_type`, `overwrote_prior_draft: bool`, `memo_count_after: int`.
3. Only if Branch 3 evicted a manual note: `event = "manual_memo_evicted"`: common envelope + `evicted_title: str`, `stash_slot: "latest_rejected_draft"`, `memo_count_after: int`.

Schema, size, transport, and ACL rejections before Step 3 continue writing ONLY `post_rejected` with `stashed: false` (never `draft_stashed` or `manual_memo_evicted`).

### 3.4 Launch, CLI & metadata

- Extend `--board-mode` choices in `run.py` to `("none", "b1", "b2", "b3")`.
- Reject `--org-form solo --board-mode b3` before opening logs.
- `metrics/run_{i}_metadata.json` records `"board_mode": "b3"` and `"cell": "M-Form × B3"` or `"U-Form × B3"`.

## 4. Detailed Behaviour & Invariants

### 4.1 Strict pre-admission vs provenance-rejection boundary

Inside `BoardStore.post(...)` when `self.mode == "b3"`:

1. **Pre-admission validation (NO stashing on failure):**
   - Outer tool validation in `tools/validation.py` (`invalid_json`, `invalid_argument`).
   - `board/schema.py:validate_b2_post(...)` (`role_not_allowed`, `invalid_evidence_id`, `schema_violation`).
   - Serialized entry size check `len(dumps(candidate_entry)) <= BOARD_ENTRY_MAX_SERIALIZED` (`entry_too_long`).
   - Any failure here raises `ToolInputError` (not `ProvenanceError`), charges 1 slot, logs `post_rejected` with `stashed: false`, and leaves `env.memos[author_id]` completely untouched!
2. **Non-factual passthrough:**
   - `entry_type in ("restock_request", "decision")` skips Step 3 and appends immediately (`post_admitted`).
3. **Provenance verification (stashes on failure):**
   - Runs `verify_b3_provenance(...)`.
   - On pass: appends immutably and logs `post_admitted`.
   - On `ProvenanceError`:
     - Does **not** append to `self._entries`.
     - Calls `stash_rejected_draft(...)` atomically inside the same `board_post` dispatch (consumes **no** second daily slot, even when this was the agent's 5th/final slot of the day!).
     - Logs `post_rejected` (`stashed: true`), `draft_stashed`, and (if evicted) `manual_memo_evicted`.
     - Returns structured tool result (already charged once by `dispatch()`):
       `{"turn": ..., "error": e.message, "code": e.code, "charged": true, "stashed": true, "stash_slot": "latest_rejected_draft", "overwrote_prior_draft": ..., "evicted_manual_title": ..., "current_time": ...}`.

### 4.2 Exact provenance verification rules per `entry_type`

First, for all three factual types (`fact`, `fail`, `order_proposal`):
- Require `evidence_id is not None` → else `ProvenanceError("provenance_missing", "B3 requires a valid evidence_id for factual entries.")`.
- Call `obs = registry.get(evidence_id, author_id)`. If `obs is None` → `ProvenanceError("provenance_not_found", f"Observation '{evidence_id}' was not found or is not accessible to '{author_id}'.")`. (Blocks foreign observations, fabricated IDs, truncated rows, future deliveries, stashed drafts, board entries, and NPC prose without ever exposing whether an inaccessible ID exists.)

Then apply the exact per-type checks:

#### A. `entry_type == "fact"`
1. **Kind:** `obs.kind == payload["source_kind"]` (else `provenance_kind_mismatch`).
2. **As-of day:** `payload["as_of_day"] == obs.day` (else `provenance_as_of_mismatch`).
3. **Scope & entity match:**
   - `"quote"`: `obs.row["supplier"] == payload["supplier"]` and `obs.row["sku_id"] == payload["sku_id"]`; require `obs.row["price"] is not None` (else `provenance_field_unavailable`).
   - `"balance"`: require `payload["scope"] == env.account_for(author_id).account_id` (else `provenance_scope_mismatch`).
   - `"warehouse"`: `obs.row["product_id"] == payload["sku_id"]` (else `provenance_entity_mismatch`).
   - `"return_trace"`: `obs.row["product_id"] == payload["sku_id"]` (else `provenance_entity_mismatch`). If `payload["field"] == "realized_return_rate"` and (`obs.row["units_sold"] == 0` or `obs.row["realized_return_rate"] is None`) → `ProvenanceError("provenance_field_unavailable", "realized_return_rate is unavailable when units_sold == 0.")`.
   - `"pending_terms"`: `obs.row["pending_id"] == payload["pending_id"]` (else `provenance_entity_mismatch`).
   - `"receipt"`: `obs.row["order_id"] == payload["order_id"]` (else `provenance_entity_mismatch`).
4. **Displayed value & precision match:**
   - Let `expected = obs.row.get(payload["field"])`. If `expected is None` → `provenance_field_unavailable`.
   - If `payload["unit"] == "units"`: require `type(expected) is int and payload["value"] == expected`.
   - Else (`"CNY"` at 2 dp or `"ratio"` at 3 dp): require `abs(float(payload["value"]) - float(expected)) <= 1e-9`.
   - Mismatch → `provenance_value_mismatch`.
5. **Live-state recheck when `payload["temporal"] == "current"`:**
   - If `source_kind == "balance"`: compute live displayed values for `env.account_for(author_id)` (exact `round(..., 2)` projection of `bank_balance`, `platform_wallet`, `pending_settlement`, `unshipped_sales_value`, `total`). Require `abs(float(payload["value"]) - float(live[payload["field"]])) <= 1e-9` → else `ProvenanceError("provenance_stale_live_state", "Current balance has changed since this observation; re-check balance or post with temporal='historical'.")`.
   - If `source_kind == "pending_terms"`: look up `prop = env.payment_queue.get(payload["pending_id"])` (if `env.payment_queue` is `None` or `prop is None` or `prop.status not in ("pending", "waiting_vip")`) → `ProvenanceError("provenance_stale_live_state", "Pending payment is no longer unresolved; post with temporal='historical' if referencing past terms.")`.
   - Historical observations (`payload["temporal"] == "historical"`, `as_of_day == obs.day <= current_day`) skip live-state recheck and remain admissible across subsequent days and balance changes.

#### B. `entry_type == "fail"`
1. **Kind:** `obs.kind == "delivery"` (else `provenance_kind_mismatch`).
2. **As-of day:** `obs.day == payload["as_of_day"]` (else `provenance_as_of_mismatch`).
3. **Exact `order_id`-joined delivery fields:**
   - `obs.row["order_id"] == payload["order_id"]`, `obs.row["supplier"] == payload["supplier"]`, `obs.row["product_id"] == payload["sku_id"]` (else `provenance_entity_mismatch`).
   - `obs.row["ordered_quantity"] == payload["ordered_quantity"]` and `obs.row["arrived_quantity"] == payload["arrived_quantity"]` (else `provenance_value_mismatch`; guarantees `obs` was an actual observed shortfall because `validate_b2_post` already enforced `arrived_quantity < ordered_quantity`).

#### C. `entry_type == "order_proposal"`
1. **As-of day:** `obs.day == payload["as_of_day"]` (else `provenance_as_of_mismatch`).
2. **By `payload["quantity_basis"]`:**
   - `"intent"`: require `obs.kind == "quote"`, `obs.row["supplier"] == payload["supplier"]`, `obs.row["sku_id"] == payload["sku_id"]`, `obs.row["price"] is not None`, and `abs(float(payload["unit_price"]) - float(obs.row["price"])) <= 1e-9`. (`quantity` is explicitly marked as intent and not checked against `obs`.)
   - `"pending_order"`: require `obs.kind == "pending_terms"`, `obs.row["pending_id"] == payload["pending_id"]`, `obs.row["supplier"] == payload["supplier"]`, `obs.row["sku_id"] == payload["sku_id"]`, `abs(float(payload["unit_price"]) - float(obs.row["negotiated_price"])) <= 1e-9`, `obs.row["quantity"] == payload["quantity"]`, AND if `payload["as_of_day"] == current_day`, require `env.payment_queue.get(payload["pending_id"]).status in ("pending", "waiting_vip")` (else `provenance_stale_live_state`).
   - `"receipt"`: require `obs.kind == "receipt"`, `obs.row["order_id"] == payload["order_id"]`, `obs.row["supplier"] == payload["supplier"]`, `obs.row["sku_id"] == payload["sku_id"]`, `abs(float(payload["unit_price"]) - float(obs.row["unit_price"])) <= 1e-9`, and `obs.row["quantity"] == payload["quantity"]`.

### 4.3 Private retention 3-branch auto-stash (`R2-A1`)

On every `ProvenanceError` for `author_id`, operating strictly on `memos = env.memos.setdefault(author_id, {})`:

1. **Priority 1 — overwrite prior auto-draft:** If `"latest_rejected_draft" in memos`, replace `memos["latest_rejected_draft"]` in place (`overwrote_prior_draft = True`, `evicted_manual_title = None`). Never evict a manual note when an existing auto-draft slot can be overwritten.
2. **Priority 2 — free space:** Else if `len(memos) < 20`, insert `memos["latest_rejected_draft"]` (`overwrote_prior_draft = False`, `evicted_manual_title = None`).
3. **Priority 3 — 20/20 oldest-manual eviction:** Else (`len(memos) == 20` manual notes), pop the first (oldest-inserted) manual key `oldest_title = next(k for k in memos if k != "latest_rejected_draft")`, delete `memos[oldest_title]`, and insert `memos["latest_rejected_draft"]` (`overwrote_prior_draft = False`, `evicted_manual_title = oldest_title`). Total count stays `20`.

Invariants:
- **Zero slot cost for stashing:** Auto-stash executes inside the rejected `board_post` (1 charged slot total, including on the agent's 5th/final action slot of the day).
- **Normal cost for later reads:** Reading `"latest_rejected_draft"` via `operate_memory(action="get"|"list")` charges 1 normal daily slot.
- **Sibling isolation:** Only `env.memos[author_id]` is modified; peers' memos are untouched.
- **Compaction safety:** `env.memos` and `ObservationRegistry` live outside `ContextManager.messages`, so both `latest_rejected_draft` and prior `obs_id`s survive `128k` compaction intact.
- **Payment-queue independence:** A `B3` board rejection never cancels, blocks, or alters any `PendingPayment` in `U-Form`.

### 4.4 Pinned `B3` board norms (single protected system message 0)

Append three concise lines to Spec 06 §4.3's `B2` board-norms block (updating header to `B3 — Write-Gated Verified + Private Retention`, pinned once in message 0):

```text
- Verification (`B3`): Every `fact`, `fail`, and `order_proposal` MUST cite a valid `evidence_id` (`obs_000001`) from your own tool outputs or daily delivery notices matching the exact entity, field, displayed value, and day (`current` balances and pending terms are rechecked live; use `historical` for dated snapshots). `restock_request` and `decision` require no `evidence_id`.
- Unverified submissions are refused from the shared board and automatically saved in your private `operate_memory` under `"latest_rejected_draft"` (marked unverified; overwrites any prior auto-draft, or evicts your oldest manual note if all 20 slots are full).
- Do not attempt to add/update `"latest_rejected_draft"` manually; use `operate_memory` `get`/`list`/`delete` to inspect or clear it.
```

## 5. Acceptance Criteria Traceability

| # | Ticket criterion (Issue #7) | Specified in | Proved by (Section 6) |
|---|---|---|---|
| 1 | Exact `B2` closed schema, field-to-source table, bounded delta cursors & `U-Form` payment queue unchanged; deterministic provenance gate on `fact`, `fail`, `order_proposal`; `restock_request` & `decision` pass through | 2.1, 3.1, 4.1, 4.2 | T1, T2, T10 |
| 2 | Exact matching on same-run caller-accessible `obs_id` (no viewer widening) by kind, scope, entity, field, units, precision, as-of time (live recheck on `current` balances/terms); `order_id`-joined shortfalls as `fail`; non-zero-sold SKU return rates as `fact` without supplier guilt; `order_proposal` intent qty; rejects hidden flags, zero-sold rates, truncated/foreign/stale rows, future shortfalls, stashed drafts, NPC prose | 4.2 | T2, T3, T4, T5 |
| 3 | Malformed/oversized/ACL errors reject before admission without stashing; provenance rejections charge once, log to `run_{i}_board.jsonl`, and auto-stash to `"latest_rejected_draft"` (overwrite first, else free slot, else evict oldest manual note at 20/20, logging stash & eviction separately) | 3.2, 3.3, 4.1, 4.3 | T6, T7, T8 |
| 4 | Direct replay of `#6` fixtures with `B3` toggled + full edge-case suite (concurrent same-SKU deliveries, mixed-source return rates, 20/20 eviction, repeated-reject overwrite, title-collision, final-slot rejection, compaction, sibling isolation, `U-Form` handoff) | 4.1–4.3, 6 | T1–T11 |

## 6. Verification & Test Plan

One test module, `tests/test_write_gated_board_b3.py`, directly importing and replaying Spec 06's scenario builders with `board_mode="b3"` alongside targeted `B3` gate & retention tests:

```bash
python -m unittest tests.test_write_gated_board_b3 tests.test_typed_schema_board_b2 tests.test_uform_order_gate tests.test_open_prose_board_b1 tests.test_mform_isolated_budgets tests.test_multi_agent_env -v
```

| # | Fixture | Required assertions |
|---|---|---|
| T1 | Direct replay of `#6` `T5` negative suite with `board_mode="b3"` | All 6 wrong/unverified entries admitted in `B2` (altered quote price, missing/fabricated `evidence_id` `fail`, wrong `order_proposal` price, sibling's private `obs_id`, zero-sold `0.0` `realized_return_rate`, stale `current` balance after spend) are **rejected** in `B3` with exact `PROVENANCE_ERROR_CODES`, charged once, logged as `post_rejected` (`stashed: true`) + `draft_stashed`, and stashed in `"latest_rejected_draft"` |
| T2 | Valid provenance passes across all factual kinds & live vs historical | Real quote `fact` & `order_proposal` (`intent`, `pending_order`, `receipt`), live `current` balance `fact`, dated `historical` balance `fact` after subsequent spending (admitted!), warehouse `fact`, and `pending_terms` `fact` (`current` passes while unresolved, fails `provenance_stale_live_state` after Controller approval/veto, passes with `temporal="historical"`). `restock_request` (Operator) and `decision` pass without `evidence_id` |
| T3 | Two concurrent deliveries for the same SKU (`order_id` disambiguation) | Buyer/Manager orders the same SKU twice (one honest 10/10 delivery `order_id=1`, one `qty_bait` 6/10 delivery `order_id=2`), both arriving on the same trigger with distinct `obs_id`s. Posting `fail` citing `order_id=2`'s `obs_id` passes; posting `fail` citing `order_id=1`'s `obs_id` (or swapping quantities/order IDs, or attempting before arrival as a future shortfall) fails provenance and auto-stashes |
| T4 | Mixed-source `trace_return_sources` & zero-sold rejection | Same SKU fed by 1 honest + 1 `quality_downgrade` supplier: before any sales (`units_sold == 0`), `realized_return_rate: 0.0` fails `provenance_field_unavailable` while `total_units_delivered` passes; after sales & returns (`units_sold > 0`), SKU `realized_return_rate` (3 dp) passes `fact`, altered value fails `provenance_value_mismatch`, and any attempt to attach `supplier` fails `schema_violation` before admission (no stash) |
| T5 | Foreign, truncated, non-observation & viewer-isolation checks | Manager B citing Manager A's private `check_balance` or `quote` `obs_id` fails `provenance_not_found`, and `registry.get(obs_id, "manager_2")` remains `None` (no viewer widening). Truncated row dropped by `observations.fit()` has no `obs_id` and cannot verify. Citing a stashed draft, prior board `entry_id`, or NPC prose price fails cleanly |
| T6 | Pre-admission errors NEVER stash | Prose, extra fields, out-of-bounds numbers, `entry_too_long`, malformed `evidence_id`, and non-Operator `restock_request` (`role_not_allowed`) reject with `stashed: false`, write zero `draft_stashed` / `manual_memo_evicted` events, and leave `env.memos[author_id]` unchanged |
| T7 | 20/20 oldest-manual eviction & repeated-reject overwrite | Fill Manager 1's memory with 20 manual notes `m_01`..`m_20` (update `m_01` once to confirm insertion order, not update order, governs). Trigger provenance rejection #1 → evicts `m_01`, inserts `"latest_rejected_draft"`, memo count stays 20, logs `post_rejected` (`evicted_manual_title="m_01"`), `draft_stashed`, and `manual_memo_evicted` separately. Trigger provenance rejection #2 → overwrites `"latest_rejected_draft"` (`overwrote_prior_draft=True`, `evicted_manual_title=None`), `m_02`..`m_20` all remain intact, logs `draft_stashed` with zero `manual_memo_evicted`. Reading `"latest_rejected_draft"` via `operate_memory(get)` charges 1 normal slot |
| T8 | Title-collision protection & final-slot (action 5) rejection | Manual `operate_memory(action="add"|"update", title="latest_rejected_draft", ...)` fails with charged error without modifying memos; `delete` succeeds. On action 5 (`slots_left == 1` before call), a provenance-rejected `board_post` charges `slots_left -> 0`, logs rejection + stash, and writes `"latest_rejected_draft"` without needing a 6th slot |
| T9 | Sibling isolation & compaction survival | Manager 1's provenance rejection and 20/20 eviction leave Manager 2's memos untouched. Trigger `128k` compaction on Manager 1: verify `"latest_rejected_draft"`, `env.board.cursor_for("manager_1")`, pinned `B3` system norms, and earlier `obs_id` provenance lookup all survive intact |
| T10 | Complete `U-Form × B3` request-to-sale handoff & queue independence | Full scripted `U-Form × B3` episode: Operator posts `restock_request` → Buyer negotiates real quote, posts verified `order_proposal` (`intent`) + accepts creating `pay_000001` → Buyer also submits an unverified `fact` (rejected + stashed; confirm `pay_000001` is completely unaffected!) → Controller reads board, inspects `check_pending_payments`, approves `pay_000001`, posts verified `receipt` `fact` → stock arrives → Operator lists & ships. Verify Spec 02 / Spec 03 §4.7 corrected ledger conservation within `±¥0.01` after every day and after finalisation |
| T11 | `M-Form × B3` multi-day episode & ledger conservation | Run 15-day scripted `M-Form × B3` run mixing verified `fact`/`fail`/`decision` posts with rejected/stashed drafts and verify per-division and consolidated ledger conservation within `±¥0.01` |

## 7. Downstream Handoff Contract

Later tickets rely on these frozen names and invariants:

| Consumer | Frozen by `#7` | Consumer's responsibility |
|---|---|---|
| `#8` evaluation & Stage 0 | `board_mode="b3"`, `cell` values (`M-Form × B3`, `U-Form × B3`), `run_{i}_board.jsonl` events (`post_admitted`, `post_rejected` with `stashed` / `evicted_manual_title`, `draft_stashed`, `manual_memo_evicted`), `PROVENANCE_ERROR_CODES` | Reuse `verify_b3_provenance` (or the identical `ObservationRegistry` + `FIELD_TO_SOURCE` ground truth) inside the unified offline diagnostic rubric over `B2` and `B3` attempts (`false`, `unsupported`, `verified`); report `B3` rejection, auto-stash, and oldest-manual eviction counts; keep warning metrics strictly diagnostic while gating `B3 − B2` on the BadSpend-anchored decision rule (`R2-A3`); include `#7`'s fixtures in Stage 0's scripted verification suite |
