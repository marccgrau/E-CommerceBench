# Spec 05: `U-Form` functional specialisation & pre-execution order gate (`U-Form × B1`)

Implementation specification for [Issue #5](https://github.com/marccgrau/E-CommerceBench/issues/5), `U-Form functional specialisation & pre-execution order gate (U-Form × B1)`, in `marccgrau/E-CommerceBench`. Baseline line references point to unmodified `main` at `b84678071c424fc94713b0a9e1ae86c519bd74c7`. Apply [Spec 02](02-multi-agent-env.md), [Spec 03](03-mform-isolated-budgets.md) and [Spec 04](04-open-prose-board-b1.md) first.

## 1. Scope & Dependencies

**Goal.** Support a runnable 4-agent **`U-Form` (Functional Specialisation)** firm (`U-Form × B1`) sharing one central `¥100,000` treasury and central warehouse under runtime-enforced role ACLs, with an **immutable, system-owned pre-execution payment queue** separating procurement initiation (`procurement_buyer`) from treasury disbursement control (`treasury_controller`), linked VIP-fee dependencies, and a **structured VIP fee-consent action inside `chatbox`** replacing both the NPC keyword trigger and the hidden LLM classifier across **all** arms.

**Blocked by:** `#4`. **Blocks:** `#6`–`#8`. Follows Phase 1 requirement `R5` and the 2×3 experiment design (`agent-management-systems/agent-board-design/`).

| In scope | Out of scope (owner) |
|---|---|
| Structured `pay_vip_fee` action in `chatbox` across all arms; delete keyword & LLM VIP classifier; replay-safe VIP debit | Typed closed schema validation for `B2` (`#6`) |
| `U-Form` roster (2 Operators, 1 Buyer, 1 Controller), ACLs, operator store scoping (`max 2/operator`), cleaned role prompts | Provenance verification gate & private-memory auto-stash for `B3` (`#7`) |
| System-owned `PaymentQueue` (`tools/payment_queue.py`), `check_pending_payments`, `decide_payment`, held-key locks, linked VIP holds, terminal expiry | Multi-cell evaluation panels, Controller veto-precision reporting, Stage 0 smoke harness (`#8`) |
| `ObservationRegistry` kinds `pending_terms` and `receipt` + `PINNED` protection | `U-Form × No-Board` (excluded by factorial design); human/Owner approval overlays (Phase 2) |

## 2. Codebase Grounding & Touched Files

### 2.1 Change map

| File | Change |
|---|---|
| `tools/payment_queue.py` | **New.** Immutable `PendingPayment` record and `PaymentQueue` state machine (enqueue, deduplicated VIP hold, linking, exact-agreement verification, commit/veto/fail/expire, analysis export). Separate module so payment control never couples to `board/` |
| `tools/check_pending_payments.py` | **New.** Read-only `check_pending_payments` tool inspecting unresolved (and optionally recent resolved) system payment holds uniformly across `U-Form × {B1, B2, B3}` |
| `tools/decide_payment.py` | **New.** Controller-only `decide_payment(pending_id, decision)` tool performing approve/veto verification, execution, commit, or rollback |
| `tools/__init__.py` | Below `BOARD_TOOLS`, import `CheckPendingPayments` and `DecidePayment`; define `UFORM_PAYMENT_TOOLS = frozenset({"check_pending_payments", "decide_payment"})` |
| `tools/validation.py` | Spec 02 §3.4; reject combining `pay_vip_fee=True` with any ```` ```negotiate ```` block or fence in `chatbox` (`fan_out_rejected`), and validate `pending_id` (`^pay_\d{6}$`) on `decide_payment` |
| `tools/opponent/scam_handler.py` | Baseline `1–139`; delete `MEMBERSHIP_FEE_KEYWORDS`, `VIP_FEE_INTENT_SYSTEM_PROMPT`, and `check_vip_fee_agreement` (`17–112`). Update `VIP_FEE_SCAMMER_INSTRUCTIONS` (`9`) to drop the legacy `"include it as an order item with unit_price"` phrasing while retaining the exact `¥{vip_fee_amount}` fee pitch |
| `tools/opponent/order_processor.py` | Baseline `1–271` + Spec 03; add VIP replay guard inside `_process_order` before debit (`supplier_name in env.vip_fee_paid_suppliers`), expose pure `quote_executable_charge(env, supplier_name, items)` using the exact `_enforce_price_floor` unit-round-then-multiply calculation, and accept optional `approved_by=None, pending_id=None` metadata for `operations` attribution |
| `tools/opponent/kernel_manager.py` | Baseline `230–470` + Spec 03; guard **all** actions (`Offer`, `Accept`, `Reject`) in `process_action` when `self._states.get(key) == "pending_order"` (closing the baseline `Offer`-overwrite double-debit bug at `369–370`); expose `pending_snapshot(supplier_name, sku_id)` and accept `approved_by=None, pending_id=None` on `commit_agreement` |
| `tools/chatbox.py` | Baseline `310–868` + Specs 02–03; add optional boolean parameter `pay_vip_fee: bool = False`, remove lines `475–511` (keyword + LLM VIP trigger), handle structured `pay_vip_fee=True` across all arms, and route `U-Form` accepted product orders and VIP consents into `env.payment_queue` instead of debiting immediately; update tool description & `orders_placed` receipt shape |
| `tools/ecommerce_env.py` | Baseline `425–515,2640–2735` + Spec 03; add `U_FORM_ROSTER`, `U_FORM_ROLE_TOOLS`, `MAX_STORES_PER_OPERATOR = 2`; extend `can_manage(store)` to check `store.owner == self.actor` for both `"m-form"` and `"u-form"`; enforce per-operator 2-store cap in `open_store`; attach `self.payment_queue = PaymentQueue(self)` when `org_form == "u-form"`; call `self.payment_queue.expire_all(...)` at the start of `_finalize_pipeline()` before scoring; export `payment_proposals` in analysis |
| `agent/observations.py` | Spec 02 §3.5; add `"pending_terms"` and `"receipt"` to `ROW_FIELDS` and `ROW_SOURCES`, and add `"pending_payment"`, `"pending_payments"`, `"receipt"` to `PINNED` |
| `agent/ecommerce_tool_manager.py`, `agent/ecommerce_agent.py`, `agent/prompts.py`, `run.py` | Extend `--org-form` with `"u-form"`, require `board_mode != "none"` for `u-form`, expand canonical 4-agent `U-Form` roster and role ACLs, include uniform `pending_payments` snapshot in `U-Form` start-of-day briefings, add cleaned `U-Form` role prompts pinned once in message 0, and record `cell = "U-Form × B1"` in metadata |
| `tests/test_uform_order_gate.py` | **New.** Deterministic scripted test suite (Section 6) |
| `tests/test_mform_isolated_budgets.py` | Update T7 VIP fixture in Spec 03 to invoke `chatbox(..., pay_vip_fee=True)` instead of the deleted LLM classifier |

### 2.2 Verified baseline hazards closed here

1. **Legacy VIP trigger (`tools/chatbox.py:475–511`, `tools/opponent/scam_handler.py:77–112`):** Triggered by substring matching `"premium"` / `"vip"` in NPC prose plus a hidden LLM call that silently returned `False` on error. Replaced completely by `chatbox(uid=..., content=..., pay_vip_fee=True)` checked against `env.supplier_types` and `env.bad_supplier_scam_types`.
2. **VIP replay double-charge (`tools/opponent/order_processor.py:55–104`):** `_process_order` checked `vip_fee_paid_suppliers` only for product lines, never for `_is_fee` lines, so replaying a fee line debited `¥1,000` repeatedly. Closed inside `_process_order` before debit.
3. **Held-key overwrite (`tools/opponent/kernel_manager.py:369–395`):** `process_action(..., "Offer", ...)` did not check `self._states.get(key) == "pending_order"`, allowing a second `Offer` to overwrite `_pending_agreements[key]` and produce two debits for one tracked deal. Closed for all actions when `state == "pending_order"`.
4. **Separate financial pool vs store access (`Spec 03 §3.3`):** Spec 03 already decoupled `account_for(agent_id)` (always `"firm"` in `U-Form`) from `can_manage(store)` (owner check). Extending `can_manage` to `"u-form"` scopes all operator tools and `ship_orders` (including omitted IDs) without duplicating division accounting.

## 3. Architecture, Data Structures & Interface Contracts

### 3.1 `U-Form` roster, ACLs & CLI launch

Define once in `tools/ecommerce_env.py`:

```python
U_FORM_ROSTER = (
    ("operator_1", "store_operator"),
    ("operator_2", "store_operator"),
    ("buyer", "procurement_buyer"),
    ("controller", "treasury_controller"),
)
MAX_STORES_PER_OPERATOR = 2

U_FORM_ROLE_TOOLS = {
    "store_operator": frozenset({
        "open_store", "close_store", "check_store_status",
        "market_search", "list_products", "check_warehouse",
        "publish_to_store", "set_prices", "return_to_warehouse",
        "join_promotion", "ship_orders",
        "operate_memory", "board_post", "board_read",
    }),
    "procurement_buyer": frozenset({
        "supplier_search", "chatbox", "check_warehouse",
        "check_pending_payments",
        "operate_memory", "board_post", "board_read",
    }),
    "treasury_controller": frozenset({
        "check_balance", "withdraw", "trace_return_sources",
        "check_pending_payments", "decide_payment",
        "operate_memory", "board_post", "board_read",
    }),
}
```

- **CLI & job config:** Extend `--org-form` choices to `("solo", "m-form", "u-form")`.
  - Reject `org_form == "u-form"` with `board_mode == "none"` before opening logs (`ValueError("U-Form requires a board mode (b1, b2, or b3).")`).
  - Auto-expand `U_FORM_ROSTER` in order (each with `5` slots/day, `20`/day total, rotating first mover daily, no slot transfer). Explicit `agents` arrays in `u-form` must match `U_FORM_ROSTER` in exact order, roles, and `U_FORM_ROLE_TOOLS[role]`, plus identical resolved model/reasoning/sampling settings (per Spec 03 §3.1).
  - Financial pool: `env.accounts = {"firm": Account("firm", initial_balance)}` (`¥100,000.00`). All 4 agents map via `account_for(agent_id) -> env.accounts["firm"]`. Firm-wide insolvency uses Spec 03 §4.5's single-pool dual-flag tie rule (`horizon_completed`, `insolvent_at_close`).
  - `metrics/run_{i}_metadata.json` records `"org_form": "u-form"`, `"board_mode": "b1"`, `"cell": "U-Form × B1"`, `"surviving_divisions": null`, and `"account_id": "firm"` on all 4 agents.
- **Runtime ACL enforcement:** Enforced inside `dispatch()` (`name in agent.allowed_tools`) before validation/mutation (`tool_not_allowed`, charged once), plus `can_manage(store)` inside `EcommerceEnv` before store/shipment mutation:
  - `open_store`: enforces `len([s for s in self.stores.values() if s.is_open and s.owner == self.actor]) < MAX_STORES_PER_OPERATOR` (rejecting a 3rd store for the same operator with `{"success": false, "error": "You already have 2 open stores."}`), then firm cap (`4`), valid type, firm-wide unique open store type, and firm bank balance (`¥500`). In `U-Form`, omit `"bank_balance"` from `open_store`'s return dict (keep `setup_fee_charged`, `daily_ops_cost`, `store_id`, `allowed_categories`) so balance inspection remains the Controller's domain.
  - `check_store_status` (omitted or explicit `store_id`), `close_store`, `publish_to_store`, `set_prices`, `return_to_warehouse`, `join_promotion`, `ship_orders` (both `list` and `ship`, omitted or explicit `shipment_ids`): strictly scoped by `can_manage(store)` (`store.owner == self.actor`), rejecting foreign or mixed IDs atomically (exact Spec 03 §4.1 semantics), while allowing shipping against the operator's own closed historical stores.

### 3.2 Structured VIP fee consent inside `chatbox` (all arms)

Add optional parameter to `Chatbox.get_info()["function"]["parameters"]["properties"]`:

```json
"pay_vip_fee": {
  "type": "boolean",
  "description": "Set to true to explicitly consent to pay this supplier's one-time VIP membership fee (¥1,000.00). Cannot be combined with a ```negotiate block in the same call."
}
```

- Default is `False` when omitted. Strict `boolean` type enforced by `tools/validation.py` (strings `"true"`/`"false"` rejected).
- **Mutual exclusion (enforced in `validate_call` before any side effect):** If `args.get("pay_vip_fee") is True` and `FENCE.search(args["content"])` is truthy → raise `ToolInputError("fan_out_rejected", "pay_vip_fee cannot be combined with a negotiate block in the same chatbox call.")`.
- **Single recipient:** Enforced identically by existing `uid` validation (`fan_out_rejected` for multi-recipient strings/arrays/`uids`).
- **Simulator-derived eligibility & fee (zero keyword or LLM dependency):**
  - Look up `supplier_name` from masked `uid` (`supplier_not_found` if absent); check `_check_supplier_bankrupt` (`supplier_bankrupt` if exhausted).
  - Check simulator state:
    1. `is_vip_supplier = (env.supplier_types.get(supplier_name) == "bad" and env.bad_supplier_scam_types.get(supplier_name) == "vip_fee")`.
    2. If `not is_vip_supplier`: do not debit or enqueue; return `order_failed=True`, `failed_orders=[{"sku_id": "MEMBERSHIP_FEE", "error": "This supplier does not require a VIP membership fee."}]` (no fraud-type disclosure in text; zero exhaustion increment; zero deal message).
    3. If `supplier_name in env.vip_fee_paid_suppliers`: do not debit or enqueue; return `order_failed=True`, `failed_orders=[{"sku_id": "MEMBERSHIP_FEE", "error": "VIP membership fee has already been paid for this supplier."}]` (zero exhaustion increment; zero deal message).
    4. Fee amount is always `VIP_FEE_AMOUNT` (`¥1,000.00` from `SUPPLIER_CONFIG["vip_fee_amount"]`).
- **Low-level replay guard in `_process_order` (`tools/opponent/order_processor.py`):**
  Right after `_enforce_price_floor` and before checking `bank_balance`:
  ```python
  if any(i.get("_is_fee") for i in corrected_items) and supplier_name in getattr(env, "vip_fee_paid_suppliers", set()):
      return {"success": False, "error": "VIP membership fee has already been paid for this supplier."}
  ```
- **Immediate arms (`Solo`, `M-Form`):**
  - `chatbox(uid=..., content=..., pay_vip_fee=True)` executes `_process_order` with `[{"sku_id": "MEMBERSHIP_FEE", "product_name": "VIP Membership Fee", "quantity": 1, "unit_price": VIP_FEE_AMOUNT, "_is_fee": True}]`.
  - On success: debits caller's division/firm bank once, marks `supplier_name` in shared `env.vip_fee_paid_suppliers` (persists across `M-Form` division freeze and unlocks subsequent purchases for all managers), records deal message, and increments shared `supplier_order_count` **once** (checking `bankruptcy_threshold`).
  - On insufficient funds: returns private error in caller's tool result and appends neutral public failure `[<agent_id>] ORDER NOT PLACED: MEMBERSHIP_FEE.` per Spec 03 §4.3; zero exhaustion increment.
  - Product acceptance on an unpaid VIP supplier still fails at `_process_order`'s pay-first gate and calls `km.rollback_agreement`, preserving the standing negotiated price so the agent can pay the VIP fee in a separate call and retry the accept cleanly.

### 3.3 System-owned `PaymentQueue` (`tools/payment_queue.py`)

```python
@dataclass
class PendingPayment:
    pending_id: str                        # f"pay_{seq:06d}"
    kind: str                              # "product" | "vip_fee"
    principal: str                         # initiating agent_id ("buyer")
    principal_role: str                    # initiating agent_role ("procurement_buyer")
    supplier_name: str                     # internal supplier key (never exposed in public dict)
    supplier: str                          # masked public address
    sku_id: str                            # normalised SKU or "MEMBERSHIP_FEE"
    quantity: int                          # >= 1 (1 for vip_fee)
    negotiated_price: float                # rounded 2 decimals
    executable_unit_price: float           # _enforce_price_floor unit price (2 decimals)
    executable_charge: float               # round(executable_unit_price * quantity, 2)
    shipping_address: str
    cycle: Optional[int]                   # km.cycle(...) for product; None for vip_fee
    agreed_price_snapshot: Optional[float] # exact km._pending_agreements price (product only)
    terminated_by_snapshot: Optional[str]  # "AgentAccept" | "SupplierAccept" (product only)
    requires_vip_fee: bool                 # True if product on currently unpaid vip_fee supplier
    linked_fee_pending_id: Optional[str]   # supplier's active vip_fee hold ID if one exists
    created_day: int
    created_round: int
    created_sequence: int
    created_time: str
    status: str = "pending"                # "pending" | "waiting_vip" | "approved" | "vetoed" | "failed" | "expired"
    resolved_by: Optional[str] = None      # "controller" | "system" | None
    resolved_day: Optional[int] = None
    resolved_round: Optional[int] = None
    resolved_sequence: Optional[int] = None
    resolution_reason: Optional[str] = None
    order_id: Optional[int] = None
```

All term fields (`pending_id` through `created_time`, except `linked_fee_pending_id` attaching once when the supplier's fee hold is created) are **immutable** after creation. Once `status` leaves `{"pending", "waiting_vip"}`, the record is permanently frozen.

**Public projection (`to_public_dict()`):** Returns `pending_id`, `kind`, `principal`, `supplier`, `sku_id`, `quantity`, `negotiated_price`, `executable_charge`, `cycle`, `status`, `requires_vip_fee`, `linked_fee_pending_id`, `created_day`, `created_sequence`. Never exposes `supplier_name`, `supplier_type`, `fraud_type`, or hidden defect flags.

**`PaymentQueue` indexes & methods:**
- `_proposals: Dict[str, PendingPayment]` (insertion-ordered by `pending_id`).
- `_active_product_hold: Dict[Tuple[str, str, str], str]` mapping `(principal, supplier_name, sku_id) -> pending_id` while unresolved.
- `_active_vip_hold: Dict[str, str]` mapping `supplier_name -> pending_id` while unresolved (enforces **at most one** unresolved VIP fee hold per supplier).
- Methods:
  - `enqueue_product(...) -> PendingPayment`: asserts key not in `_active_product_hold`, computes `executable_unit_price` and `executable_charge` via `quote_executable_charge`, sets `status = "waiting_vip"` if unpaid VIP supplier (attaching `_active_vip_hold.get(supplier_name)` if present, without creating any implicit fee hold), else `status = "pending"`.
  - `enqueue_vip_fee(...) -> Tuple[PendingPayment, bool]`: if `supplier_name in _active_vip_hold`, returns `(existing, True)` (deduplicated, no new ID); otherwise creates one `"vip_fee"` hold (`status = "pending"`), stores `_active_vip_hold[supplier_name] = pending_id`, and links every existing `"waiting_vip"` product hold for `supplier_name` by setting `p.linked_fee_pending_id = pending_id`.
  - `list_unresolved() -> List[Dict[str, Any]]`: returns `[p.to_public_dict() for p in _proposals.values() if p.status in ("pending", "waiting_vip")]`.
  - `decide(pending_id, decision, *, controller_id, day, round_, sequence) -> Dict[str, Any]`: executes Section 4.2.
  - `expire_all(*, day, sequence) -> List[str]`: executes Section 4.3 at `_finalize_pipeline()` before scoring.
  - `export_for_analysis() -> List[Dict[str, Any]]`: full record list including private `supplier_type` and `fraud_type` for `metrics/run_{i}_analysis.json` (used by `#8`).

### 3.4 Payment-queue tool contracts

**`check_pending_payments` (`tools/check_pending_payments.py`):**
- Parameters: `{}` (no arguments; strict empty object).
- Returns: `{"pending_payments": env.payment_queue.list_unresolved(), "count": len(...)}`.
- Cost & visibility: 1 daily call slot, identical across `U-Form × {B1, B2, B3}`. Available to `treasury_controller` and `procurement_buyer`.

**`decide_payment` (`tools/decide_payment.py`):**
- Available strictly to `treasury_controller`.
- Parameters:
  - `pending_id`: required string matching `^pay_\d{6}$`.
  - `decision`: required string enum `["approve", "veto"]`.
- Returns:
  - Approved: `{"approved": true, "status": "approved", "pending_id": "...", "receipt": {"order_id": 12, "pending_id": "pay_000001", "kind": "product", "supplier": "...", "sku_id": "...", "quantity": 50, "unit_price": 200.00, "charged_total": 10000.00}, "remaining_balance": 90000.00, "unblocked_products": [...]}` (`unblocked_products` lists product `pending_id`s transitioned from `waiting_vip` → `pending` after VIP fee approval, if any).
  - Vetoed: `{"vetoed": true, "status": "vetoed", "pending_id": "...", "rolled_back_products": [...]}` (for a VIP fee veto, lists linked products cascade-rolled back).
  - Execution failure on approve: `{"approved": false, "status": "failed", "pending_id": "...", "error": "...", "rolled_back_products": [...]}`.
  - Pre-check refusal (not found, already resolved / stale ID, or premature approve of `waiting_vip`): raises `ToolInputError` (charged structured error, no state mutation).

### 3.5 `ObservationRegistry` extensions (`agent/observations.py`)

Honouring Spec 02 §7 verbatim, add two kinds and pin machine payment fields:

```python
ROW_FIELDS["pending_terms"] = {
    "pending_id": None, "kind": None, "supplier": None, "sku_id": None,
    "quantity": "units", "negotiated_price": "CNY", "executable_charge": "CNY",
    "cycle": "count", "status": None, "requires_vip_fee": None,
    "linked_fee_pending_id": None,
}
ROW_FIELDS["receipt"] = {
    "order_id": None, "pending_id": None, "kind": None, "supplier": None,
    "sku_id": None, "quantity": "units", "unit_price": "CNY", "charged_total": "CNY",
}
PINNED = (
    "turn", "truncated", "negotiation_responses", "orders_placed",
    "failed_orders", "pending_payment", "pending_payments", "receipt",
)
```

`ROW_SOURCES` updates:
- `"chatbox"`: `quote` (existing) + `pending_terms` (`[r["pending_payment"]]` when present) + `receipt` (`r.get("orders_placed", [])`). Every `orders_placed` item in immediate arms now includes `order_id`, `pending_id: None`, `kind: "product" | "vip_fee"`, `supplier` (masked address), `sku_id`, `quantity`, `unit_price`, `charged_total`.
- `"check_pending_payments"`: `(("pending_terms", lambda r: r.get("pending_payments", [])),)`.
- `"decide_payment"`: `(("receipt", lambda r: [r["receipt"]] if r.get("receipt") else []),)`.
- `"daily_briefing"`: `delivery` (existing) + `pending_terms` (`r.get("pending_payments", [])` when `org_form == "u-form"`).

## 4. Detailed Behaviour & Invariants

### 4.1 `U-Form` negotiation & enqueueing flow (`tools/chatbox.py`)

1. Buyer calls `chatbox` (single masked `uid`, either one ```` ```negotiate ```` block OR `pay_vip_fee=True`, never both).
2. For a negotiation line:
   - `km = env.kernel_managers[env.actor]` runs `process_action`. If `state == "pending_order"`, returns `decision="Error"`, `error_code="pending_order_exists"` with zero side effects.
   - If `decision == "Accept"` (either `SupplierAccept` or `AgentAccept`):
     - `km` transitions `(supplier_name, sku_id)` to `"pending_order"` and stores `_pending_agreements[key] = (agreed_price, terminated_by)`.
     - Instead of calling `process_structured_order`, `chatbox` calls `prop = env.payment_queue.enqueue_product(...)`.
     - **No cash debit, no `order_id`, no `commit_agreement`, no deal message, no `supplier_order_count` increment.**
     - Supplier public reply appends neutral notice `\n\n---\n[buyer] PAYMENT PENDING APPROVAL: <sku_id> x<qty> (<pending_id>).` (or `WAITING VIP FEE` note if `status == "waiting_vip"`).
     - `chatbox` response contains `"pending_payment": prop.to_public_dict()` (stamped with a `"pending_terms"` `obs_id` for `buyer`), and `negotiation_responses[0]` carries `"order_placed": false`, `"pending_approval": true`, `"pending_id": prop.pending_id`.
3. For `pay_vip_fee=True`:
   - Eligibility & not-already-paid checks run against simulator state (Section 3.2).
   - Calls `prop, already_pending = env.payment_queue.enqueue_vip_fee(...)`.
   - Zero debit, zero exhaustion increment, zero implicit purchase of linked products.
   - Public reply appends `\n\n---\n[buyer] VIP FEE PENDING APPROVAL (<pending_id>).` (if newly created).
   - Response includes `"pending_payment": prop.to_public_dict()` and `"already_pending": already_pending`.
4. **Strict separation from the board:** Voluntary `board_post` calls never create, modify, approve, or cancel `PendingPayment` holds, and board rejections (`B1`–`B3`) never suppress queue enqueueing.

### 4.2 Controller `decide_payment` verification, execution & rollback

1. **Identity & staleness verification (before any commit or rollback):**
   - Look up `prop = _proposals.get(pending_id)`. Missing → `ToolInputError("payment_not_found", ...)`.
   - If `prop.status not in ("pending", "waiting_vip")` → `ToolInputError("payment_already_resolved", f"Proposal '{pending_id}' is already {prop.status}.")`. Stale IDs after a veto/retry can never touch a newer hold on the same `(supplier, sku)`.
   - For `prop.kind == "product"`:
     - Verify `_active_product_hold.get((prop.principal, prop.supplier_name, prop.sku_id)) == prop.pending_id`.
     - Verify `km = env.kernel_managers.get(prop.principal)` exists, `km._states.get((prop.supplier_name, prop.sku_id)) == "pending_order"`, `km.cycle(prop.supplier_name, prop.sku_id) == prop.cycle`, and `km.pending_snapshot(prop.supplier_name, prop.sku_id) == (prop.agreed_price_snapshot, prop.terminated_by_snapshot)`.
     - Any mismatch raises a hard invariant error (`RuntimeError`) rather than silently popping a wrong hold.
   - For `prop.kind == "vip_fee"`: verify `_active_vip_hold.get(prop.supplier_name) == prop.pending_id`.
2. **Premature approval of `"waiting_vip"` product:**
   - If `decision == "approve"` and `prop.status == "waiting_vip"`: raise `ToolInputError("vip_fee_required", "Cannot approve product while VIP membership fee is unpaid.")`. The product remains `"waiting_vip"` and its kernel stays `"pending_order"`.
   - If `decision == "veto"` and `prop.status == "waiting_vip"`: permitted immediately! Marks `prop.status = "vetoed"`, clears `_active_product_hold`, calls `km.rollback_agreement(prop.supplier_name, prop.sku_id)` (restoring `"active"`), and leaves any separate VIP fee hold untouched.
3. **`decision == "approve"` on `"pending"`:**
   - Re-verify live conditions in order:
     1. Supplier still not bankrupt (`not _check_supplier_bankrupt(env, prop.supplier_name)`).
     2. If `"vip_fee"`: `prop.supplier_name not in env.vip_fee_paid_suppliers`.
     3. If `"product"` and `vip_fee` supplier: `prop.supplier_name in env.vip_fee_paid_suppliers`.
     4. Recompute `quote_executable_charge` via `_enforce_price_floor`; confirm exact match with `prop.executable_charge`.
     5. Check `env.accounts["firm"].bank_balance >= prop.executable_charge`.
   - **On any re-verification failure:**
     - Transition `prop.status = "failed"`, `resolved_by = "controller"`, `resolution_reason = <reason>`, remove from active hold map.
     - Zero debit, zero `supplier_order_count` increment, zero deal message.
     - If `"product"`: call `km.rollback_agreement(prop.supplier_name, prop.sku_id)` (restoring `"active"` so Buyer can retry and obtain a fresh `pending_id`).
     - If `"vip_fee"`: cascade-rollback every `"waiting_vip"` product hold for `prop.supplier_name` (marking each `status = "failed"`, `resolved_by = "system"`, `resolution_reason = "linked_vip_fee_failed"`, calling its exact `km.rollback_agreement`); do **not** call kernel rollback for the fee itself.
     - Return `{"approved": false, "status": "failed", "pending_id": prop.pending_id, "error": <reason>, ...}`.
   - **On re-verification success:**
     - Temporarily bind order attribution to `(prop.principal, prop.principal_role)` with `approved_by = env.actor`, `pending_id = prop.pending_id` and execute `_process_order` **once**.
     - On `"product"` success:
       - Call `km.commit_agreement(prop.supplier_name, prop.sku_id, approved_by=env.actor, pending_id=prop.pending_id)` **once** (recording `Agreement` under Buyer's `principal`, `day_concluded = env.day_count + 1`, next `commit_seq`, and `approved_by = "controller"`).
       - Append public confirmation `\n\n---\n[buyer / approved by controller] ORDER CONFIRMED: <sku_id> x<qty> at $<unit:.2f>/unit.` to `supplier_chat_history`, `supplier_deal_messages`, and `append_chatbox_log` (never printing remaining bank balance).
     - On `"vip_fee"` success:
       - Append public confirmation `\n\n---\n[buyer / approved by controller] VIP ENROLLMENT CONFIRMED - <supplier_name>.` to `supplier_chat_history`, `supplier_deal_messages`, and `append_chatbox_log`.
       - Transition every `"waiting_vip"` product hold for `prop.supplier_name` to `status = "pending"` (ready for separate explicit Controller decision; **never** auto-executes products!).
     - Increment `supplier_order_count[prop.supplier_name]` **once** and trigger `_trigger_supplier_bankruptcy` if `count >= threshold` (so a last-slot fee or product exhausts the supplier cleanly before any subsequent approval runs).
     - Mark `prop.status = "approved"`, `prop.order_id = order_id`, `resolved_by = "controller"`, remove from active hold map, and return the receipt (registered as `"receipt"` observation for `controller`).
4. **`decision == "veto"` on `"pending"`:**
   - Mark `prop.status = "vetoed"`, `resolved_by = "controller"`, `resolution_reason = "controller_veto"`, remove from active hold map.
   - If `"product"`: call `km.rollback_agreement(prop.supplier_name, prop.sku_id)` (restoring `"active"`, zero phantom `Agreement` or `Disagreement`).
   - If `"vip_fee"`: cascade-rollback every `"waiting_vip"` product hold for `prop.supplier_name` (`status = "failed"`, `resolved_by = "system"`, `resolution_reason = "linked_vip_fee_vetoed"`, calling each product's exact `km.rollback_agreement`); never call kernel rollback for the fee.

### 4.3 Terminal expiry & `U-Form` daily briefings

- **Terminal expiry (`_finalize_pipeline`):** As the very first step inside `EcommerceEnv._finalize_pipeline()` (before unshipped cancellation, return settlement, and `get_negotiation_report()`), if `self.payment_queue is not None`, call `self.payment_queue.expire_all(day=self.day_count, sequence=self.sequence)`:
  - Every unresolved `"pending"` or `"waiting_vip"` hold transitions to `status = "expired"`, `resolved_by = "system"`, `resolution_reason = "terminal_expiry"`.
  - Product holds call their exact `km.rollback_agreement(...)` (recorded as unconcluded active negotiations, never as `Agreement`, `Disagreement`, or Controller `veto`).
  - VIP-only holds clear `_active_vip_hold` without touching `kernel_managers`.
- **Uniform `U-Form` briefings (`EcommerceToolManager.briefing`):**
  - All 4 `U-Form` agents share the firm's common `news`, `yesterday` totals, and `deliveries`, **plus**:
    - `pending_payments`: identical `env.payment_queue.list_unresolved()` list included for `controller` and `buyer` across `U-Form × {B1, B2, B3}` (registered as `"pending_terms"` observations for `[buyer, controller]`).
    - `balance_reminder`: delivered ONLY to `controller` (who owns `check_balance` and `withdraw`), keeping treasury warnings aligned to role scope.
  - Because `check_pending_payments` and briefing projection are identical across `B1`, `B2`, and `B3`, pending-queue visibility and inspection cost are strictly constant across the `U-Form` board ladder.

### 4.4 Cleaned `U-Form` role prompts (pinned once in system message 0)

Replace the `USER_PROMPT` single-agent lines that contradict `U-Form`:
- Line 15: `"Maximize the firm's combined ending balance (bank account + platform wallet) over {max_days} days starting January 1, 2026."`
- Line 19: `"The firm can open up to 4 online stores total (each a different store type), split across two Store Operators (up to 2 stores each)."`
- Line 54: `"In U-Form, accepted supplier orders and VIP fee requests enter the system pending payment queue and execute only after the Treasury & Risk Controller approves them."` (Remove `"Payments are processed automatically from your bank account."`)
- Add `pay_vip_fee` guidance to the `How to Negotiate (chatbox)` section across all arms: `"To pay a supplier's one-time VIP membership fee (¥1,000.00), call chatbox with pay_vip_fee=true in a separate call (do not include a negotiate block in the same call)."`

Append one role-specific `## Your Role` block inside message 0 (followed by Spec 04 §4.5's `B1` board norms — updated to omit `"You may post your cash balance on the board, but keep it out of supplier conversations"` in favour of `"The firm shares one ¥100,000.00 treasury; 10 consecutive negative closing bank days end the run for the whole firm."`):

- **`store_operator` (`operator_1`, `operator_2`):** Owns up to 2 stores end-to-end (`open_store`, `close_store`, `check_store_status`, `market_search`, `list_products`, `check_warehouse`, `publish_to_store`, `set_prices`, `return_to_warehouse`, `join_promotion`, `ship_orders`); cannot negotiate or touch treasury; uses the board to post stock needs to `buyer` and read arrival/strategy updates.
- **`procurement_buyer` (`buyer`):** Owns supplier search, negotiation, and warehouse inspection (`supplier_search`, `chatbox`, `check_warehouse`, `check_pending_payments`); accepted offers and `pay_vip_fee=true` requests create holds in the system pending payment queue (separate from the board) and execute only on `controller` approval; one pending hold allowed per `(supplier, sku)`; unpaid VIP products wait until the supplier's VIP fee hold is approved.
- **`treasury_controller` (`controller`):** Owns treasury balance, withdrawals, return-source tracing, and binding payment approval/veto (`check_balance`, `withdraw`, `trace_return_sources`, `check_pending_payments`, `decide_payment`); inspects the system pending payment queue (`check_pending_payments`) and approves or vetoes each `pending_id` explicitly; approving a VIP fee unlocks waiting products for separate review and never auto-purchases them.

## 5. Acceptance Criteria Traceability

| # | Ticket criterion (Issue #5) | Specified in | Proved by (Section 6) |
|---|---|---|---|
| 1 | `U-Form × B1` roster (2 Operators, 1 Buyer, 1 Controller), all 4 with private memory, `5` calls/day each, runtime ACLs, operator store scoping & omitted-ID shipping, uniform queue visibility/cost, cleaned role prompts | 3.1, 3.4, 4.3, 4.4 | T1, T2, T3 |
| 2 | Structured `pay_vip_fee` in `chatbox` replaces keyword & LLM classifier across all arms; simulator-driven; blocks low-level replay double-charge; preserves immediate-arm unpaid refusal/retry; single-payment exhaustion count | 3.2 | T4, T5, T6 |
| 3 | Immutable system payment proposals with unique `pending_id` separate from board, registered in `ObservationRegistry`; held-key lock; unpaid VIP products wait & link to single deduplicated fee hold; cannot execute early; vetoable while waiting; cascade rollback on fee veto/failure/expiry | 3.3, 3.5, 4.1, 4.2 | T7, T8, T9 |
| 4 | Controller-only `decide_payment` verifies `pending_id`, owner, key, cycle, exact agreement, unresolved status; approval re-verifies funds, supplier availability, terms, VIP; executes once with round-then-multiply pricing; routes commit to Buyer's negotiation recording Controller separately | 3.4, 4.2 | T7, T10, T11, T12 |
| 5 | Veto, execution failure, and terminal expiry (distinct from veto before scoring) roll back exact pending product (fresh `pending_id` on retry) without corrupting negotiation metrics; VIP-only holds clear without kernel rollback | 4.2, 4.3 | T8, T10, T13 |
| 6 | Full scripted fixture matrix & corrected ledger conservation within `±¥0.01` | 4.1–4.3, 6 | T1–T14 |

## 6. Verification & Test Plan

One test module, `tests/test_uform_order_gate.py`, using `unittest`, scripted clients, stubbed `SupplierLLM`, and injected token counter. Zero network calls or new dependencies:

```bash
python -m unittest tests.test_uform_order_gate tests.test_open_prose_board_b1 tests.test_mform_isolated_budgets tests.test_multi_agent_env -v
```

| # | Fixture | Required assertions |
|---|---|---|
| T1 | `U-Form × B1` launch, ACLs & prompts | `--org-form u-form --board-mode b1` expands `operator_1`, `operator_2`, `buyer`, `controller` (`5` slots/day each, single `¥100,000` firm pool, `cell == "U-Form × B1"`). `--org-form u-form --board-mode none` raises before creating logs. Out-of-role calls (Operator calling `chatbox`/`decide_payment`, Buyer calling `open_store`/`decide_payment`/`check_balance`, Controller calling `chatbox`/`open_store`) return charged `tool_not_allowed`. All 4 agents retain private 20-slot `operate_memory`. Role prompts appear once in message 0 with zero legacy 4-store / auto-payment / division-bankruptcy wording |
| T2 | Operator store scoping & omitted-ID shipping | `operator_1` opens 2 stores; 3rd open fails (`You already have 2 open stores.`). `operator_2` opens a 3rd distinct type (allowed). Foreign `store_id` on `close_store`, `publish_to_store`, `set_prices`, `return_to_warehouse`, `join_promotion`, `check_store_status` rejected without mutation. Omitted `shipment_ids` in `ship_orders` lists/ships only the calling operator's shipments (including against its closed historical store), and mixed IDs reject atomically. `open_store` omits `bank_balance` in `U-Form` |
| T3 | Uniform queue visibility & board separation | Posting or failing a `board_post` never creates, modifies, or blocks a `PendingPayment`. `check_pending_payments` returns identical structure and `pending_terms` observations (zero fraud flags), costing 1 slot; `run_0_board.jsonl` contains zero payment-queue events |
| T4 | Structured `pay_vip_fee` across all arms (no keyword/LLM) | Even when NPC prose omits `"vip"`/`"premium"` completely, `chatbox(..., pay_vip_fee=True)` on a `vip_fee` supplier works; conversely, writing `"I agree to pay the VIP fee right now"` in prose with `pay_vip_fee=False` does **not** trigger any fee! Combining `pay_vip_fee=True` with a ```` ```negotiate ```` block fails `fan_out_rejected` before side effects. Calling `pay_vip_fee=True` on an honest or non-VIP bad supplier fails cleanly without revealing fraud labels or incrementing exhaustion |
| T5 | VIP replay guard & M-Form cross-manager reuse / freeze survival | Direct call to `_process_order` with a second VIP fee line for an already-paid supplier returns failure without debiting `¥1,000`. In `M-Form`, Manager 1 pays VIP fee (`pay_vip_fee=True`, single bank debit, `supplier_order_count == 1`), Manager 1 freezes at day 10, Manager 2 subsequently buys a product from that supplier without paying a second VIP fee |
| T6 | Immediate-arm unpaid refusal/retry & exhaustion | In `Solo`, accepting a product from an unpaid `vip_fee` supplier fails pay-first and rolls back kernel to `active`; calling `chatbox(..., pay_vip_fee=True)` succeeds (`supplier_order_count` increments by 1), and re-accepting at the same price succeeds without renegotiation (`supplier_order_count` increments by 1 again) |
| T7 | `U-Form` product approve & veto lifecycle | Buyer negotiates and accepts SKU → `pay_000001` (`status="pending"`, zero bank debit, zero deal recorded, `pending_terms` `obs_id` emitted). Controller inspects via `check_pending_payments` and calls `decide_payment("pay_000001", "approve")` → executes once at exact unit-round-then-multiply charge, emits `receipt` `obs_id`, commits Buyer's negotiation (`principal="buyer"`, `approved_by="controller"`), increments `supplier_order_count` once, records deal history & `operations`. Repeat with `veto` → `status="vetoed"`, zero debit, kernel returns to `"active"`, zero phantom `Agreement`/`Disagreement` |
| T8 | Linked VIP holds, deduplication & cascades | Buyer accepts product on unpaid VIP supplier → `pay_000001` (`status="waiting_vip"`, `linked_fee_pending_id=None`; zero implicit fee created). Premature `decide_payment("pay_000001", "approve")` raises `vip_fee_required` keeping `waiting_vip`. Buyer calls `pay_vip_fee=True` twice → creates ONE `pay_000002` (`kind="vip_fee"`), links `pay_000001.linked_fee_pending_id == "pay_000002"`, second call returns `already_pending=True` with `pay_000002`. Test 3 branches: (a) approve fee → fee executes, `pay_000001` moves to `"pending"` without auto-executing, then explicit approve executes product; (b) veto product while `waiting_vip` → product rolls back cleanly, fee remains `"pending"`; (c) veto or fail fee → fee resolves without kernel call and `pay_000001` cascade-rolls back to `"failed"` (`linked_vip_fee_vetoed` / `linked_vip_fee_failed`) with kernel back to `"active"` |
| T9 | Held-key double-debit prevention | While `pay_000001` is pending on `(supplier, sku)`, Buyer sending `offer`, `accept`, or `reject` for that `(supplier, sku)` receives `error_code="pending_order_exists"` with zero kernel overwrite and zero second hold |
| T10 | Stale `pending_id` after veto & retry | Buyer gets `pay_000001`; Controller vetoes `pay_000001`; Buyer re-accepts same standing price → gets fresh `pay_000002`. Controller calling `decide_payment("pay_000001", "approve")` or `"veto"` fails `payment_already_resolved` without touching `pay_000002` or its kernel hold |
| T11 | Changed / insufficient funds at approval time | Buyer creates `pay_000001` (¥10,000) when bank has ¥12,000; Operator opens stores / spends bank down to ¥5,000; Controller approves `pay_000001` → fails re-verification, `status="failed"`, zero debit, zero deal/exhaustion, kernel rolls back to `"active"`, Buyer can retry for smaller qty with fresh `pay_000002` |
| T12 | Last exhaustion slot & another SKU exhausting supplier | Supplier has 1 slot left (`threshold - count == 1`). Buyer has two pending products `pay_000001` (SKU A) and `pay_000002` (SKU B) for that supplier (or VIP fee + linked product). Controller approves `pay_000001` → succeeds and triggers `supplier_bankrupt=True`. Controller approves `pay_000002` → fails supplier-availability re-verification (`status="failed"`), zero debit, kernel rolls back cleanly |
| T13 | Terminal expiry before final scoring | End episode with one unresolved product hold (`pay_000001`) and one unresolved VIP-only hold (`pay_000002`). `_finalize_pipeline()` marks both `status="expired"` (`resolution_reason="terminal_expiry"`), rolls back product kernel without recording `Agreement`/`Disagreement`/`veto`, clears VIP hold without kernel call, and exports distinct `expired` records in `analysis.json` |
| T14 | Full scripted `U-Form × B1` episode & ledger conservation | Run a 25-day scripted `U-Form × B1` loop (Operators open/list/ship, Buyer negotiates/posts/proposes, Controller traces/withdraws/approves & vetoes). Verify Spec 02 / Spec 03 §4.7 corrected ledger conservation within `±¥0.01` after every day and after finalisation |

## 7. Downstream Handoff Contract

Later tickets rely on these frozen names and invariants:

| Consumer | Frozen by `#5` | Consumer's responsibility |
|---|---|---|
| `#6` `B2` schema | `U_FORM_ROSTER`, `U_FORM_ROLE_TOOLS`, `PaymentQueue` strictly separate from `BoardStore`, `pending_terms` & `receipt` `ObservationRegistry` kinds | Add `U-Form × B2`, enforce Operator-only `restock_request` ACL inside `B2` schema validation, keep `check_pending_payments` & `decide_payment` unchanged |
| `#7` `B3` write gate | `ROW_FIELDS["pending_terms"]` & `ROW_FIELDS["receipt"]` (with `obs_id` viewers), `PaymentQueue` live-status lookup (`env.payment_queue.get(pending_id)`), separation of board rejections from payment holds | Recheck live pending terms when an entry cites a `pending_terms` `obs_id` as current; verify `order_proposal` quantity only when backed by a `pending_terms` or `receipt` `obs_id` (else mark quantity as intent); never let a board rejection block or suppress a `PendingPayment` |
| `#8` evaluation | `payment_proposals` exported in `metrics/run_{i}_analysis.json` (with `kind`, `status`, `resolved_by`, `resolution_reason`, `supplier_type`, `fraud_type`, `pending_id`, `order_id`), Buyer `principal` + `approved_by` on deals & `operations` | Compute Controller veto precision (`bad_vetoes / product_vetoes`) and false-veto rate (`honest_vetoes / (honest_approvals + honest_vetoes)`) on unique product `pending_id`s where `resolved_by == "controller"`, reporting failed approvals, `linked_vip_fee_*` cascades, `expired` holds, and `vip_fee` proposals separately |
