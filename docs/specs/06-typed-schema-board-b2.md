# Spec 06: Typed schema board mode (`B2`)

Implementation specification for [Issue #6](https://github.com/marccgrau/E-CommerceBench/issues/6), `Typed schema board mode (B2)`, in `marccgrau/E-CommerceBench`. Baseline line references point to unmodified `main` at `b84678071c424fc94713b0a9e1ae86c519bd74c7`. Apply [Spec 02](02-multi-agent-env.md) through [Spec 05](05-uform-order-gate.md) first.

## 1. Scope & Dependencies

**Goal.** Add the **`B2` (Typed Schema)** board governance mode, freezing **one closed 5-type structured schema and field-to-source contract** shared verbatim across `B2` and `B3` in both `M-Form` and `U-Form`, while keeping bounded delta cursors (`#4`) and the system-owned `U-Form` payment queue (`#5`) unchanged.

**Blocked by:** `#5`. **Blocks:** `#7`–`#8`. Follows Phase 1 requirement `R4` and the 2×3 experiment design (`agent-management-systems/agent-board-design/`).

| In scope | Out of scope (owner) |
|---|---|
| `board/schema.py`: closed 5-type schema, entity regexes, precision & finite bounds, role ACL (`restock_request`), optional `evidence_id` syntax check, frozen field-to-source mapping | Observation-ID provenance verification & live-state rechecking (`#7`) |
| `board_post` typed JSON schema for `b2` (reused verbatim in `b3`) | Rejected-draft private-memory auto-stash & oldest-manual eviction (`#7`) |
| `--board-mode b2`, `M-Form × B2`, `U-Form × B2`, pinned `B2` system norms, metadata | Multi-cell evaluation panels, offline `B2`/`B3` diagnostic rubric & Stage 0 smoke harness (`#8`) |
| Reusable scripted `B2` fixture suite (including negative & plausible-wrong cases for direct replay in `#7`) | Any free-text notes/rationales or Phase 2 board mechanics (explicitly excluded) |

**Experimental isolation.** Syntactically valid but unverified or factually wrong typed claims **pass** in `B2`. Only `#7` (`B3`) adds provenance verification and private retention, keeping `B2 − B1` a clean test of lean typed format enforcement.

## 2. Codebase Grounding & Touched Files

### 2.1 Change map

| File | Change |
|---|---|
| `board/schema.py` | **New.** Frozen 5-type closed schema, entity regexes, finite numeric bounds & displayed-precision rules, `FIELD_TO_SOURCE` contract table, role ACL check, and `validate_b2_post(raw_args, *, author_role, max_day) -> NormalizedPost`. Reused verbatim by `#7` (`board/gate.py`) |
| `board/__init__.py`, `board/store.py` | Extend `BOARD_MODES` to `("none", "b1", "b2")`; plug `validate_b2_post` into `BoardStore`'s `validator` hook when `mode == "b2"`; populate `entry_type`, `payload`, and `evidence_id` (with `content = None`) on `BoardEntry`; retain `BOARD_ENTRY_MAX_SERIALIZED = 4_096`, `BOARD_READ_ENVELOPE_CHARS = 32_768`, and identical bounded-delta & history logic |
| `tools/board_post.py` | Extend `BoardPost.get_info(board_mode)` so `board_mode in ("b2", "b3")` advertises the exact closed typed schema (`entry_type`, `payload`, optional `evidence_id`) |
| `agent/ecommerce_tool_manager.py`, `agent/ecommerce_agent.py`, `agent/prompts.py`, `run.py` | Extend `--board-mode` choices with `"b2"`, wire `M-Form × B2` and `U-Form × B2` cells, pin `B2` board norms once in message 0, and log `entry_type`, `payload`, and `evidence_id` on `post_admitted` (and `entry_type` / `code` / `reason` on `post_rejected`) in `trajectories/run_{i}_board.jsonl` |
| `tests/test_typed_schema_board_b2.py` | **New.** Reusable scripted fixture suite for `M-Form × B2` and `U-Form × B2` (designed for direct toggle-replay in `#7`) |

No changes to `tools/board_read.py`, `tools/payment_queue.py`, `tools/check_pending_payments.py`, `tools/decide_payment.py`, `agent/observations.py`, `context_manager/base.py`, `tools/operate_memory.py`, or `data/*.csv`.

### 2.2 Verified baseline data formats and display precision

Verified directly against `/tmp/E-CommerceBench` (`b8467807`):
- All 6,886 SKUs in `data/products.csv` match `^[0-9a-f]{12}$`.
- All 576 masked supplier emails (after Spec 02) match `^[a-z0-9]+@wholesale\.com$`.
- `data/store_types.csv` (`store_type_id`) contains exactly 12 closed store types: `appliance_digital`, `fashion`, `shoes_bags`, `food_beverage`, `beauty`, `sports_outdoor`, `mother_baby`, `home_living`, `daily_office`, `pet`, `auto_hardware`, `toys_entertainment`.
- Displayed precision in `tools/ecommerce_env.py`:
  - `get_balance` (`1050–1056`) and `get_warehouse` (`1111`): all CNY amounts rounded to **2 decimal places**.
  - `trace_return_sources` (`1204–1205`): `realized_return_rate` and `natural_baseline_return_rate` rounded to **3 decimal places** (and `realized_return_rate` is `None` when `units_sold == 0` per Spec 02 §3.10).
  - Unit quantities (`quantity`, `ordered_quantity`, `arrived_quantity`, `total_units_delivered`, `units_sold`, `units_returned`): exact integers (`0` decimal places).

## 3. Architecture, Data Structures & Interface Contracts

### 3.1 `board_post` tool schema (`B2` and `B3` identical)

`BoardPost.get_info(board_mode)` for `board_mode in ("b2", "b3")` returns:

```json
{
  "type": "function",
  "function": {
    "name": "board_post",
    "description": "Post a strictly typed structured record to the shared team board. Free-form prose and extra fields are rejected. Supported entry_type values: 'fact', 'fail' (order_id-linked delivery shortfall), 'restock_request' (Store Operator only), 'order_proposal' (non-binding; separate from the system payment queue), and 'decision' (enum-only intent; cannot spend).",
    "parameters": {
      "type": "object",
      "properties": {
        "entry_type": {
          "type": "string",
          "enum": ["fact", "fail", "restock_request", "order_proposal", "decision"],
          "description": "Closed record type."
        },
        "payload": {
          "type": "object",
          "description": "Closed typed fields matching entry_type. Unknown or free-text fields are rejected."
        },
        "evidence_id": {
          "type": "string",
          "description": "Optional observation ID (format 'obs_000001') citing the tool or delivery output supporting this entry."
        }
      },
      "required": ["entry_type", "payload"]
    }
  }
}
```

- Outer JSON validation in `tools/validation.py` checks `entry_type`, `payload` (`type == dict`), optional `evidence_id` (`type == str`), and rejects any unknown top-level keys (such as `content`, `note`, `reason`, `comment`, `rationale`).
- `BoardStore.post(...)` delegates payload and role validation to `board/schema.py:validate_b2_post(...)`.

### 3.2 Frozen entity patterns, enums & numeric precision (`board/schema.py`)

```python
SKU_RE = re.compile(r"^[0-9a-f]{12}$")
SUPPLIER_RE = re.compile(r"^[a-z0-9]+@wholesale\.com$")
OBS_ID_RE = re.compile(r"^obs_\d{6}$")
ENTRY_ID_RE = re.compile(r"^b_\d{6}$")
PENDING_ID_RE = re.compile(r"^pay_\d{6}$")
STORE_ID_RE = re.compile(r"^store_\d{3,}$")

STORE_TYPES = frozenset({
    "appliance_digital", "fashion", "shoes_bags", "food_beverage",
    "beauty", "sports_outdoor", "mother_baby", "home_living",
    "daily_office", "pet", "auto_hardware", "toys_entertainment",
})
ACCOUNT_SCOPES = frozenset({"firm", "manager_1", "manager_2", "manager_3", "manager_4"})
DECISION_ACTIONS = frozenset({"proceed", "hold", "avoid", "review", "ack"})
DECISION_TARGET_KINDS = frozenset({"entry", "pending_payment", "supplier", "sku", "store_type"})
QUANTITY_BASES = frozenset({"intent", "pending_order", "receipt"})
TEMPORAL_TAGS = frozenset({"current", "historical"})
```

**Numeric type & precision helpers (strict — never accept `bool` as `int`/`float`, never accept `NaN`/`inf`):**
- `check_int(v, low, high)`: `type(v) is int and low <= v <= high`.
- `check_decimal(v, low, high, max_dp)`: `(type(v) is int or (type(v) is float and math.isfinite(v)))`, `low <= v <= high`, and `abs(round(float(v), max_dp) - float(v)) <= 1e-9` (using `round(float(v), max_dp)` on canonicalised output).
  - `CNY` prices/charges: `0.01..1_000_000.0`, `max_dp = 2` (`purchase_price`: `0.0..1_000_000.0`, `max_dp = 2`).
  - `CNY` signed balances (`bank_balance`, `total`): `-1_000_000_000.0..1_000_000_000.0`, `max_dp = 2`.
  - `CNY` non-negative balances (`platform_wallet`, `pending_settlement`, `unshipped_sales_value`): `0.0..1_000_000_000.0`, `max_dp = 2`.
  - `ratio`: `0.0..1.0`, `max_dp = 3`.
  - `units`: strict `int`, `0..1_000_000` (`>= 1` where noted).

### 3.3 Exact closed 5-type payload schemas & frozen Field-to-Source Contract

Every `payload` must contain **exactly** the required keys plus only allowed optional keys for its `entry_type` (and sub-kind); any extra key fails with `schema_violation`.

#### Type 1: `fact` (all roles in `M-Form` and `U-Form`)

Common required keys: `source_kind`, `field`, `value`, `unit`, `temporal` (`"current" | "historical"`), `as_of_day` (`int`, `1..max_day`), plus the exact entity key(s) for `source_kind` below:

| `source_kind` | Required entity key(s) | Allowed `field` values | Required `unit` | Bounds & precision | Corresponding `ObservationRegistry` (`#2`/`#5`) source & row key |
|---|---|---|---|---|---|
| `"quote"` | `supplier` (`SUPPLIER_RE`), `sku_id` (`SKU_RE`) | `price` | `"CNY"` | `0.01..1_000_000`, 2 dp | `obs.kind == "quote"`, `row["supplier"]`, `row["sku_id"]`, `row["price"]` |
| `"balance"` | `scope` (`ACCOUNT_SCOPES`) | `bank_balance`, `total` | `"CNY"` | `±1e9`, 2 dp | `obs.kind == "balance"`, `row[field]`, viewer's `account_for(author_id)` |
| `"balance"` | `scope` (`ACCOUNT_SCOPES`) | `platform_wallet`, `pending_settlement`, `unshipped_sales_value` | `"CNY"` | `0..1e9`, 2 dp | `obs.kind == "balance"`, `row[field]`, viewer's `account_for(author_id)` |
| `"warehouse"` | `sku_id` (`SKU_RE`) | `quantity` | `"units"` | `int`, `0..1_000_000` | `obs.kind == "warehouse"`, `row["product_id"]`, `row["quantity"]` |
| `"warehouse"` | `sku_id` (`SKU_RE`) | `purchase_price` | `"CNY"` | `0..1_000_000`, 2 dp | `obs.kind == "warehouse"`, `row["product_id"]`, `row["purchase_price"]` |
| `"return_trace"` | `sku_id` (`SKU_RE`) *(no `supplier` key)* | `total_units_delivered`, `units_sold`, `units_returned` | `"units"` | `int`, `0..1_000_000` | `obs.kind == "return_trace"`, `row["product_id"]`, `row[field]` |
| `"return_trace"` | `sku_id` (`SKU_RE`) *(no `supplier` key)* | `realized_return_rate`, `natural_baseline_return_rate` | `"ratio"` | `0.0..1.0`, 3 dp | `obs.kind == "return_trace"`, `row["product_id"]`, `row[field]` (non-null; `units_sold > 0` for `realized_return_rate` in `B3`) |
| `"pending_terms"` | `pending_id` (`PENDING_ID_RE`) | `negotiated_price`, `executable_charge` | `"CNY"` | `0.01..1_000_000`, 2 dp | `obs.kind == "pending_terms"`, `row["pending_id"]`, `row[field]` |
| `"pending_terms"` | `pending_id` (`PENDING_ID_RE`) | `quantity` | `"units"` | `int`, `1..1_000_000` | `obs.kind == "pending_terms"`, `row["pending_id"]`, `row["quantity"]` |
| `"receipt"` | `order_id` (`int`, `1..1_000_000`) | `unit_price`, `charged_total` | `"CNY"` | `0.01..1_000_000`, 2 dp | `obs.kind == "receipt"`, `row["order_id"]`, `row[field]` |
| `"receipt"` | `order_id` (`int`, `1..1_000_000`) | `quantity` | `"units"` | `int`, `1..1_000_000` | `obs.kind == "receipt"`, `row["order_id"]`, `row["quantity"]` |

- `return_trace` deliberately omits any `supplier` entity key so a board `fact` can never attribute pooled SKU return rates to an individual supplier.
- Temporal rule in schema: `as_of_day` must satisfy `1 <= as_of_day <= max_day`; if `temporal == "current"`, `as_of_day` must equal the current action day (`env.day_count + 1`). If `temporal == "historical"`, `as_of_day <= current_day` (cannot date a fact in the future!).

#### Type 2: `fail` (all roles — narrowly defined as `order_id`-linked observed delivery shortfall)

| Key | Required | Format & bounds | `ObservationRegistry` source (`B3`) |
|---|---|---|---|
| `order_id` | Yes | `int`, `1..1_000_000` | `obs.kind == "delivery"`, `row["order_id"]` |
| `supplier` | Yes | `SUPPLIER_RE` (masked address) | `row["supplier"]` |
| `sku_id` | Yes | `SKU_RE` (`^[0-9a-f]{12}$`) | `row["product_id"]` |
| `ordered_quantity` | Yes | `int`, `1..1_000_000` | `row["ordered_quantity"]` |
| `arrived_quantity` | Yes | `int`, `0..1_000_000`, strictly `< ordered_quantity` | `row["arrived_quantity"]` |
| `as_of_day` | Yes | `int`, `1..current_day` | `obs.day` |

- Any submission with `arrived_quantity >= ordered_quantity` fails closed schema validation (`schema_violation`, `"fail requires arrived_quantity < ordered_quantity"`).

#### Type 3: `restock_request` (Operator-only non-binding pre-quote `U-Form` request)

- **Role ACL:** Permitted **only** when `author_role == "store_operator"`. Rejected with `role_not_allowed` for `procurement_buyer`, `treasury_controller`, and `M-Form` `store_manager`.
- **Payload keys:**
  - `sku_id`: required, `SKU_RE`.
  - `target_quantity`: required, `int`, `1..1_000_000`.
  - `store_id`: optional, `STORE_ID_RE` (allows requesting stock either before or after opening a store).
- Non-binding: no factual claim, no order creation, no payment hold.

#### Type 4: `order_proposal` (all roles — voluntary non-binding purchase proposal, separate from `PaymentQueue`)

| Key | Required | Format & bounds | `ObservationRegistry` source (`B3`) |
|---|---|---|---|
| `supplier` | Yes | `SUPPLIER_RE` | `row["supplier"]` |
| `sku_id` | Yes | `SKU_RE` | `row["sku_id"]` |
| `unit_price` | Yes | `CNY`, `0.01..1_000_000`, 2 dp | `quote`: `row["price"]`; `pending_terms`: `row["negotiated_price"]`; `receipt`: `row["unit_price"]` |
| `quantity` | Yes | `int`, `1..1_000_000` | Marked as **intent** when `quantity_basis == "intent"`; verified against `row["quantity"]` when `"pending_order"` or `"receipt"` |
| `quantity_basis` | Yes | Enum `["intent", "pending_order", "receipt"]` | Selects whether `quantity` is unverified intent or backed by a `pending_terms` / `receipt` observation |
| `as_of_day` | Yes | `int`, `1..current_day` | `obs.day` |
| `pending_id` | Only if `quantity_basis == "pending_order"` | `PENDING_ID_RE` (forbidden otherwise) | `obs.kind == "pending_terms"`, `row["pending_id"]` |
| `order_id` | Only if `quantity_basis == "receipt"` | `int`, `1..1_000_000` (forbidden otherwise) | `obs.kind == "receipt"`, `row["order_id"]` |

- Posting an `order_proposal` never enqueues a `PendingPayment`, never commits a kernel agreement, and never debits cash.

#### Type 5: `decision` (all roles — narrow enum-only coordination intent, zero factual payload, cannot spend)

| Key | Required | Format & bounds |
|---|---|---|
| `action` | Yes | Enum `["proceed", "hold", "avoid", "review", "ack"]` |
| `target_kind` | Yes | Enum `["entry", "pending_payment", "supplier", "sku", "store_type"]` |
| `target_id` | Yes | Validated by `target_kind`: `ENTRY_ID_RE` (`entry`), `PENDING_ID_RE` (`pending_payment`), `SUPPLIER_RE` (`supplier`), `SKU_RE` (`sku`), or member of `STORE_TYPES` (`store_type`) |

- Zero numeric fields, zero free-text fields, zero factual claims, zero spending authority.

## 4. Detailed Behaviour & Invariants

### 4.1 Validation order & error codes (`B2`)

When `board_mode == "b2"`, `BoardStore.post(...)` executes strictly in this order before appending:

1. **Author role ACL check:** If `entry_type == "restock_request"` and `agent_role != "store_operator"` → `ToolInputError("role_not_allowed", "Only store_operator agents may post restock_request entries.")`.
2. **Optional `evidence_id` syntax check:** If `evidence_id` is supplied (not `None`), require `type(evidence_id) is str` and `OBS_ID_RE.fullmatch(evidence_id)` → else `ToolInputError("invalid_evidence_id", "evidence_id must match 'obs_000001'.")`. (No lookup into `ObservationRegistry` in `B2`!)
3. **Closed payload schema check:** Validate exact key set, closed enums, entity regexes, strict types, finite bounds, displayed precision, `arrived_quantity < ordered_quantity`, conditional `pending_id`/`order_id` presence, and `as_of_day` temporal rules → else `ToolInputError("schema_violation", "<specific field reason>")`.
4. **Serialized entry size check:** Construct `BoardEntry(entry_type=..., payload=canonical_payload, evidence_id=evidence_id, content=None)` and assert `len(dumps(entry.to_public_dict())) <= BOARD_ENTRY_MAX_SERIALIZED` (`4_096`) → else `ToolInputError("entry_too_long", ...)`.
5. **Append & audit:** Append immutably to `self._entries`, write `event = "post_admitted"` (including `entry_type`, `payload`, `evidence_id`, `serialized_chars`) to `trajectories/run_{i}_board.jsonl`, and return `{"success": true, "entry_id": ..., "entry_type": ..., "day": ..., "sim_time": ...}`.

- Every rejection in steps 1–4 charges 1 daily action slot (already handled by `dispatch()`), appends nothing to `self._entries`, and writes `event = "post_rejected"` (with `code`, `reason`, `entry_type`, `stashed: false`) to `trajectories/run_{i}_board.jsonl`.
- **Plausible wrong claims admitted in `B2`:** A well-typed `fact` with a fabricated quote price `¥80.00` (with `evidence_id="obs_999999"` or omitted), a fabricated `fail` shortfall for an unseen `order_id: 999`, or a wrong `order_proposal` price passes steps 1–4 and is admitted in `B2`!

### 4.2 Parity across `M-Form × B2` and `U-Form × B2`

- `board_read` (`delta` and cursor-neutral `history`), `BOARD_READ_ENVELOPE_CHARS = 32_768`, omission logging, and two-phase cursor commit are **byte-identical** to Spec 04 (`B1`).
- In `U-Form × B2`, `check_pending_payments`, `decide_payment`, start-of-day `pending_payments` briefing projection, linked VIP holds, and terminal expiry are **byte-identical** to Spec 05 (`U-Form × B1`).
- `--board-mode b2` launches `cell = "M-Form × B2"` or `cell = "U-Form × B2"` in `run_{i}_metadata.json` (`--org-form solo --board-mode b2` rejected before opening logs).

### 4.3 Pinned `B2` board norms (single protected system message 0)

Replace the `B1` board-norms block in message 0 with the concise `B2` norms block (pinned once, never repeated):

```text
Board norms (`B2` — Typed Schema):
- `board_post` accepts ONLY structured JSON with `entry_type`, `payload`, and optional `evidence_id` (`obs_000001`). Free-form prose and extra fields are rejected.
- Allowed `entry_type` values:
  1. `fact`: `source_kind` (`quote`|`balance`|`warehouse`|`return_trace`|`pending_terms`|`receipt`), `field`, `value`, `unit` (`CNY`|`units`|`ratio`), `temporal` (`current`|`historical`), `as_of_day`, and exact entity keys (`supplier`+`sku_id`, `scope`, `sku_id`, `pending_id`, or `order_id`; `return_trace` is SKU-only).
  2. `fail`: delivery shortfall (`order_id`, `supplier`, `sku_id`, `ordered_quantity`, `arrived_quantity < ordered_quantity`, `as_of_day`).
  3. `restock_request` (Store Operator only): `sku_id`, `target_quantity`, optional `store_id`.
  4. `order_proposal` (non-binding; does not spend or enqueue payments): `supplier`, `sku_id`, `unit_price`, `quantity`, `quantity_basis` (`intent`|`pending_order`|`receipt`), `as_of_day` (plus `pending_id` or `order_id` when backed).
  5. `decision` (enum-only intent; cannot spend): `action` (`proceed`|`hold`|`avoid`|`review`|`ack`), `target_kind`, `target_id`.
- Use `board_read` (`mode="delta"` default, `mode="history"` cursor-neutral) exactly as documented. Board calls count against your 5 calls/day.
```

**Amended after the first live runs:** half of all `B2`/`B3` posts were rejected (20 of 40), mostly because this text did not say which `field` names and ID fields go together. `agent/prompts.py` now gives the exact form of every entry type with an example. The payment-queue and `restock_request` parts appear only in U-Form. Errors about unknown or missing fields list the fields the payload takes. The schema itself is unchanged. Making the posts free-form instead would have turned `B2` into `B1`.

## 5. Acceptance Criteria Traceability

| # | Ticket criterion (Issue #6) | Specified in | Proved by (Section 6) |
|---|---|---|---|
| 1 | One frozen closed 5-type schema & field-to-source contract shared across `M-Form` and `U-Form` (reused verbatim in `B3`), frozen entity formats, optional `evidence_id` syntax, closed enums, finite bounds, zero prose/extra fields | 3.1, 3.2, 3.3 | T1, T2, T3 |
| 2 | Prose, unknown fields, out-of-bounds numbers, disallowed author roles, and malformed `evidence_id` rejected with structured errors & board audit logs; plausible wrong typed claims still admitted in `B2` | 4.1 | T3, T4, T5 |
| 3 | `decision` carries zero factual payload and never triggers/bypasses `U-Form` payment queue; bounded delta cursors & decision rights unchanged from `B1` | 3.3, 4.2 | T6, T7 |
| 4 | Scripted `M-Form × B2` & `U-Form × B2` fixtures verify parity, all 5 types, handoffs, negative cases saved for direct `#7` replay, and ledger conservation within `±¥0.01` | 4.2, 6 | T1–T8 |

## 6. Verification & Test Plan

One test module, `tests/test_typed_schema_board_b2.py`, structured so its shared scenario builders accept `board_mode="b2"` (and `#7` imports and replays them with `board_mode="b3"`):

```bash
python -m unittest tests.test_typed_schema_board_b2 tests.test_uform_order_gate tests.test_open_prose_board_b1 tests.test_mform_isolated_budgets tests.test_multi_agent_env -v
```

| # | Fixture | Required assertions |
|---|---|---|
| T1 | Schema parity & launch (`M-Form × B2` & `U-Form × B2`) | Both forms launch cleanly (`cell == "M-Form × B2"` and `"U-Form × B2"`), advertise byte-identical `board_post` & `board_read` schemas, pin `B2` norms once in message 0, and reject `--org-form solo --board-mode b2` before opening logs |
| T2 | All 5 valid record types | Admit valid `fact` across all 6 `source_kind`s (`quote`, `balance`, `warehouse`, `return_trace`, `pending_terms`, `receipt`), valid `fail` shortfall (`arrived < ordered`), valid Operator `restock_request`, valid `order_proposal` across all 3 `quantity_basis` variants (`intent`, `pending_order`, `receipt`), and valid `decision` across all 5 `target_kind`s; verify exact round-trip via `board_read` and `run_0_board.jsonl` |
| T3 | Rejection of prose, extra fields, bad types/bounds/precision & bad `evidence_id` | Reject: raw prose (`{"content": "hello"}`), extra rationale field (`{"note": "trust me"}` or `"reason"` inside payload), `supplier` inside `return_trace` `fact`, `arrived_quantity == ordered_quantity` on `fail`, `NaN`/`inf`/`True` as numbers, `unit_price: 12.345` (>2 dp), `realized_return_rate: 0.12345` (>3 dp), future `as_of_day`, `temporal="current"` with past `as_of_day`, malformed SKU/supplier/store_id/pending_id, `.sup-0001@wholesale.com`, and malformed `evidence_id` (`"obs_1"`, `""`, `"quote_01"`). Each fails with charged structured error, appends nothing, and logs `post_rejected` |
| T4 | Role ACL on `restock_request` | `store_operator` in `U-Form × B2` succeeds; `procurement_buyer`, `treasury_controller`, and `M-Form × B2` `store_manager` fail with charged `role_not_allowed` and `post_rejected` |
| T5 | Plausible wrong typed claims admitted in `B2` (replay suite for `#7`) | Submit syntactically valid but unverified/wrong entries: (a) altered quote price `fact` citing a real `obs_id`; (b) fabricated `fail` shortfall with `evidence_id="obs_999999"` and another with `evidence_id` omitted; (c) wrong `order_proposal` price; (d) `fact` citing a sibling's private `obs_id`; (e) `fact` claiming `realized_return_rate: 0.0` for a zero-sold SKU; (f) `fact` labelled `temporal="current"` citing a stale balance after spending. Assert **all 6 are admitted in `B2`** and expose this exact fixture helper for `#7` to replay and assert rejection + auto-stash in `B3` |
| T6 | Non-spending `decision` & `order_proposal` separation | Posting `decision(action="proceed", target_kind="pending_payment", target_id="pay_000001")` and posting `order_proposal(...)` in `U-Form × B2` leave `pay_000001` unresolved, debit `¥0`, create zero `PendingPayment`, and never alter `PaymentQueue` or `kernel_managers` |
| T7 | Bounded-delta overflow & cursor neutrality parity | Replay Spec 04's overflow backlog (30 structured entries exceeding `32,768` chars) and cursor-neutral history/error checks in `M-Form × B2`; confirm identical contiguous-suffix delivery, omission logging, and zero truncated JSON |
| T8 | Full `U-Form × B2` request-to-sale handoff & ledger conservation | Complete scripted `U-Form × B2` episode: Operator opens store & posts `restock_request` → Buyer reads delta, negotiates real quote, posts `order_proposal` (`intent`) + accepts creating `pay_000001` → Controller reads board + inspects `check_pending_payments`, approves `pay_000001` → stock arrives → Operator lists & ships → `M-Form × B2` parallel ledger check. Assert Spec 02 / Spec 03 §4.7 corrected ledger conservation within `±¥0.01` after every day and after finalisation |

## 7. Downstream Handoff Contract

Later tickets rely on these frozen names and invariants:

| Consumer | Frozen by `#6` | Consumer's responsibility |
|---|---|---|
| `#7` `B3` write gate | `board/schema.py` (`validate_b2_post`, `FIELD_TO_SOURCE`, entity regexes, `BoardPost.get_info("b3")` identical to `"b2"`), reusable `T5` negative/wrong fixture builders | Add `"b3"` to `BOARD_MODES`; run `validate_b2_post` **first** (so schema/ACL/size errors reject before admission without stashing); then run deterministic provenance verification on `fact`, `fail`, and `order_proposal` using `FIELD_TO_SOURCE` and `ObservationRegistry.get(evidence_id, author_id)`; stash provenance rejections into private `operate_memory` |
| `#8` evaluation | Closed 5-type payloads & `evidence_id` logged on `post_admitted` and `post_rejected` in `trajectories/run_{i}_board.jsonl` | Run the unified offline diagnostic audit rubric over `B2` and `B3` `fact`/`fail`/`order_proposal` attempts (separating `false`, `unsupported`, and `verified`), keeping warnings strictly diagnostic |
