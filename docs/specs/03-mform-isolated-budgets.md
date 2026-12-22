# Spec 03: M-Form divisional autonomy with isolated cash budgets (No-Board baseline)

Implementation specification for [Issue #3](https://github.com/marccgrau/E-CommerceBench/issues/3) in `marccgrau/E-CommerceBench`. Source locations refer to unmodified `main` at `b84678071c424fc94713b0a9e1ae86c519bd74c7`. Apply [Spec 02](02-multi-agent-env.md) first. The tests in Section 6 are implementation gates. This specification was checked against the source without building the changes.

## 1. Scope & Dependencies

**Goal.** Run `M-Form × No-Board`, the **no-board comparator with shared supplier communication**. Four symmetric Store Managers each control one store slot, one quarter of the opening capital, their own stock, negotiations and 20 private memos. One environment runs the market and scores the sum of their signed wealth.

**Blocked by** `#2`. **Blocks** `#4` and through it `#5`–`#8`. Follows Phase 1 requirements `R1`–`R3`, `R6` and the 2×3 experiment design (`agent-management-systems/agent-board-design/`) for the capital boundary, shared channel, matched daily action caps and survival rule.

| Fixed here | Retained or deferred |
|---|---|
| Division ownership, atomic resource checks, private briefings, isolated active negotiations and pooled outcomes | One clock, catalogue, transit stream, open-type constraint, supplier history, membership and exhaustion |
| Division closeout, signed consolidation, independent horizon and insolvency flags in every arm | The upstream CNY market calibration, sale model, commission, settlement delay and shipping rules |
| Runnable comparator and records needed to audit it | Board access (`#4`), U-Form rights, structured VIP consent and payment queue (`#5`), schema and verification (`#6`, `#7`), evaluation and live gates (`#8`) |

No transfers of money, stock, calls or memory. Managers can still affect each other through supplier messages, fees that unlock membership, supplier exhaustion, store-type availability, order timing and the idle charge. Measure that exposure even when overlap is zero. The comparison with Solo matches the **20-call daily ceiling**. Solo has 20 private memo slots. The team has four sets of 20. Token use can differ.

## 2. Codebase Grounding & Touched Files

### 2.1 Change map

| File | Baseline location and required edit |
|---|---|
| `run.py`, `agent/ecommerce_agent.py`, `agent/prompts.py` | Runner `33–53,96–137`, agent `103–116,408–414,454–507`, prompt `13–54`. Resolve the form before constructing prompts, preserve raw termination and score the firm |
| `agent/coordinator.py` (Spec 02 §§3.2, 7) | Keep `run_episode` and the full rotation. Change briefing distribution and frozen slots |
| `agent/ecommerce_tool_manager.py` | `26–75,89–123,152–228,566–615,696–754,848–851`. Extend Spec 02's manager with scoped briefings, snapshots, final state, reports and file closure |
| `tools/ecommerce_env.py` | `21–56,61–272` state, `427–1352` store and account operations, `1585–1589` store limit, `1836–1859,1901–2300` sales and queues, `2383–2546,2573–2593,2641–2736,2823–2901` triggers, closeout and reporting |
| `tools/ship_orders.py` | `10–15,37–49`. The list branch discards supplied IDs. Forward them and describe both actions |
| `tools/check_store_status.py`, `tools/return_to_warehouse.py`, `tools/stock_store.py`, `tools/trace_return_sources.py` | Description changes at `18,24`, `20`, `18`, `18–30,37` respectively. `PublishToStore` is registered as `publish_to_store` in `tools/stock_store.py:4–10` |
| `tools/opponent/order_processor.py` | `10–47,50–154,156–243,246–271`. Bind payer and inbound stock at execution. Separate bank errors from public text |
| `tools/chatbox.py` | `34–63,197–221,312–394,399–473,476–521,529–715,718–792,827–829`. Select the caller's kernel, attribute both speakers and split private receipts from the shared transcript |
| `tools/opponent/chatbox_helpers.py`, `tools/opponent/supplier_llm.py`, `tools/opponent/scam_handler.py` | Helpers `44–120,132–151,154–232`, supplier `129–174,177–250`, existing VIP classifier `77–99`. Carry attributed public text through both history builders, both NPC inputs and the supplier log |
| `tools/opponent/kernel_manager.py`, `tools/opponent/negotiation_tracker.py` | Kernel `67–86,150–156,192–232,236–465`, tracker `12–107,125–167,345–364,433–468,529–534,566–612`. Bind the principal and pool records in conclusion order |
| `tests/test_mform_isolated_budgets.py` | **New** scripted tests in Section 6. No new runtime module or dependency |

Tool wrappers listed in Section 4.1 otherwise keep forwarding to the environment. Retain Spec 02's `tools/validation.py`, `agent/observations.py`, `context_manager/base.py`, `BASE_TOOLS` and provider logic. No edits to market data, `evaluation/` or `run.sh`.

### 2.2 Baseline traps

- The 12 rows in `data/store_types.csv` partition 60 categories. All 6,886 products in `data/products.csv` match that partition and each of the 576 suppliers in `data/suppliers.csv` serves one category. Two managers can buy the same SKU before either opens. They can only **list it in succession**. Store names, types and supplier names cannot identify a stock owner.
- `tools/ecommerce_env.py:119` describes consuming lots on listing. The code at `704–708,824–828,2040–2043` changes allocations on listing or delisting and consumes lots on sale. Correct the comment. The loaded salvage rate is **0.10**, overriding the constructor's 0.5 (`106,366–368`, `data/store_type_config.py:278`).
- The global guard is `_pipeline_finalized` (`tools/ecommerce_env.py:2675–2677`). The baseline has no `_finalized` field, permanent orders or sales table, or environment-wide completed negotiation list. The tracker owns `_completed`.
- A failed product can follow a successful fee in **one** call. The success survives in `order_result`, so the failed product text can reach a deal record (`tools/chatbox.py:580–583,648–680`). Even a successful product currently writes the remaining balance to disk (`tools/opponent/chatbox_helpers.py:226–230`).
- The balance writer de-duplicates by date and sums rounded buckets. The plotter reads total from column four and discovers `run_*_daily_balance.csv` (`evaluation/plot_daily_balance.py:31–68,76–98,307–318`). Preserve that column and give division data a different suffix.

## 3. Architecture, Data Structures & Interface Contracts

### 3.1 Launch and principals

Add `--org-form` with choices `solo` (default) and `m-form`. Pass it through `run_single` to a trailing `org_form="solo"` argument of `EcommerceBenchAgent.__init__`. Use `agent_info.org_form` in the job and `agent_info.board_mode="none"` by default. Only `none` is valid here. The following command and job overrides select the same configuration.

```bash
python run.py --model claude-opus-4-8 --org-form m-form --initial-balance 100000 --seed 7 --max-days 10
```

```json
{"agent_info":{"org_form":"m-form","board_mode":"none","initial_balance":100000.0,"seed":7,"max_day":10}}
```

The example model key exists at `models_config.json:50–55`. Merge Spec 02 §3.8 options before generating defaults. The job wins key by key within `agent_info`, except explicit `--seed`. Keep base seed plus run index, `--model` fallback, `max_turn` and all test injections in `EcommerceBenchAgent.run(job=None, *, clients=None, supplier_llm=None, count_tokens=None)`. Reject invalid forms, modes and non-finite or non-positive opening capital before opening logs. Never infer M-Form from agent count.

- Define `M_FORM_IDS = ("manager_1", "manager_2", "manager_3", "manager_4")` once in `tools/ecommerce_env.py`. With `m-form` and no `agents`, expand these in order to four Spec 02 entries with `agent_role="store_manager"`, the same model and `allowed_tools=BASE_TOOLS` (use registry order in JSON). Each ID is also its division ID. No identity, owner or role argument enters a tool schema.
- An explicit M-Form `agents` array must have those IDs in that order, that role and the full 17-tool set after defaults. Allow Spec 02's model and override resolution. Require the same resolved provider, model checkpoint, API style, reasoning, sampling and token settings, and identical optional instruction text. Credentials remain per client. Reject mismatches before logging. Construct separate clients, contexts, message copies and memo dictionaries. Ignore incoming `tool_schemas`.
- Without M-Form, retain Spec 02's default `solo` ID and role **and** explicit shared-account jobs, including its mixed-client tests. An explicit multi-agent job in the default mode is a shared-account test job, never an experimental Solo cell. No U-Form switch yet.

**Prompt.** In `agent/prompts.py` keep the native CNY marketplace, merchant, calendar, address, tools, clock, context and observation instructions (Spec 02). For the generated M-Form base substitute the division opening amount at line 26 using `:,.2f`, retain the setup fee and repeat-charge rule at 34, and drop the portfolio advice there and at 42. Replace the goal at 15 with “Maximize the firm's combined ending balance over {max_days} days starting January 1, 2026.” Remove the four-store grant at 19 and firm-ending sentence at 30. Keep automatic payment at 54. Use these M-Form variants before placeholder substitution. Custom job `messages` supply the common base as in Spec 02 and must be rebuilt for this form. Add the following mandatory text once under `## Your Role` in message 0, followed by any common job instructions. Fill the ID, share, fee and limit from the run. No additional system turn.

```text
You are {agent_id}, one of four Store Managers. Run one store at a time, from sourcing through shipping and returns. Only one store of each type can be open across the firm. Closing a store frees its type. You still handle its outstanding orders.
Your division starts with ¥{division_balance}. Only your division can use its bank, wallet, inventory, and 20 private memos. You have five calls per day. Unused calls expire.
There is no board. Supplier conversations, VIP membership, and supplier availability are shared. Keep your balance private. You can act only on your own quotes. Purchases and VIP fees come out of your bank.
Starting on day 8, if the firm has no open stores, active divisions split one ¥{idle_penalty} daily fee. After {unpaid_limit} consecutive days with a negative closing bank balance, your division shuts down. The other managers can keep working.
```

### 3.2 One market, one or four accounts

Append keyword-only `org_form="solo"` after Spec 02's `idle_penalty` in `EcommerceEnv.__init__`. `EcommerceToolManager.init(job, *, log_dir, npc_cfg=None, supplier_llm=None)` passes the resolved form, **whole** `initial_balance`, rent fallback, seed and horizon. Keep `env.initial_balance` at firm size. Construct `env.accounts: dict[str, Account]` in canonical order. The keys are `M_FORM_IDS` for M-Form and `("firm",)` otherwise. Each starts with `initial_balance / len(accounts)` in bank, unrounded (`initial_balance / 4` for M-Form). At defaults this is four lots of ¥25,000 or one of ¥100,000. Never divide in the runner as well.

Define `Account` beside `StoreState`. Use a fresh container per instance for every mutable field, including nested maps. Move the following state, keeping baseline field names except for the streak.

| Account fields | Initial state and meaning |
|---|---|
| `account_id`, `initial_balance`, `bank_balance`, `platform_wallet`, `pending_settlement` | Key, opening share, opening share, 0.0, 0.0. The last field mirrors outstanding net escrow |
| `_ledger` | Fresh zero floats for `setup`, `ops`, `storage`, `shipping`, `procurement`, `revenue_net`, `refunds_gross`, `vip_fees`. Add `commission_reversed` only on first use |
| `warehouse`, `warehouse_lots`, `warehouse_purchase_prices` | Empty maps by product ID. Free units, FIFO list of `[quantity, inbound_date]` covering free and listed units, blended unit cost |
| `sku_total_delivered`, `sku_defective_delivered`, `sku_supplier_delivered`, `sku_units_sold`, `sku_units_returned` | Empty cumulative maps by product ID. Supplier mix is a nested supplier name → arrived units map |
| `pending_deliveries`, `pending_shipments`, `pending_returns`, `escrow_batches` | Four empty lists. Retain the row shapes in Section 4.2. The containing account fixes ownership |
| `consecutive_negative_days`, `frozen_day`, `_last_storage_charged` | 0, `None`, 0.0. `frozen` is the property `frozen_day is not None`. A freeze day is a completed trigger number |

Keep **one** `env.stores` keyed by all store IDs, including closed stores. Append `owner="solo"` to `StoreState.__init__` for old Solo fixtures. In `open_store` always pass `owner=self.actor` and set `StoreState.owner` once. Retain all per-store quantities, prices, promotion, reputation, yesterday and lifetime counters. Keep `next_store_id`, `next_order_id`, `next_shipment_id`, `next_batch_id` global, monotone and starting at 1. Keep `store_type_open_count`, `max_stores`, market data, `rng`, event/news state, clock, termination, `balance_history` and `daily_summaries` on the environment.

Keep `contacted_suppliers`, `supplier_chat_history`, `supplier_deal_messages`, `supplier_order_count`, `supplier_bankrupt`, `supplier_bankrupt_until`, `vip_fee_paid_suppliers`, supplier data, `supplier_llm` and `chatbox_log_dir` firm-wide. Keep `fraud_stats`, `fulfilment_stats` and `return_stats` as run counters updated once at the original sites. They drive reports only. Never use them for a manager's balances, defect mix, traces or yesterday totals. `env.memos` remains keyed by actor, independent of account count.

### 3.3 Selection, compatibility and totals

```python
def account_for(self, agent_id):
    key = agent_id if self.org_form == "m-form" else "firm"
    return self.accounts[key]

@property
def account(self):
    return self.account_for(self.actor)

def can_manage(self, store):
    return self.org_form != "m-form" or store.owner == self.actor
```

- Spec 02's `env.actor` starts as `"solo"` and is set from `AgentInstance.agent_id` on dispatch. Set `env.actor_role` and `env.sequence` alongside it from `agent.agent_role` and `manager.sequence` (initially `"solo"` and 0). For direct M-Form engine fixtures bind the chosen ID and `"store_manager"` together. An unbound or unknown M-Form actor fails lookup. Never select the first division by default. Resolve `a = env.account` once on entry to a caller operation. Use `account_for(store.owner)` for store-driven work and the explicit account of the queue for deferred work. Assert each queued store ID resolves to that same account even after closure. No barrier, finaliser or report may depend on the previous caller.
- Preserve the former environment attributes in the table as read/write properties forwarding to `self.account`, including whole-list replacement in fixtures. Exceptions are the firm opening capital, the new fields and `env.unpaid_streak`, which forwards to `account.consecutive_negative_days`. Keep public positional arguments. Add trailing `*, account=None` to `current_daily_ops_cost`, `_warehouse_add`, `_warehouse_lots_remove`, `_effective_return_rate`, `_cancel_overdue_shipments`, `_process_pending_returns`, `_refund_from_escrow`, `_process_settlements` and `_process_due_deliveries`. Default to `self.account` for direct calls. Pass `account=a` explicitly at the barrier and closeout, including nested calls. Sum rents only for open stores resolving to that account.
- `env.totals() -> dict` is independent of the actor. Return `initial_balance`, `bank_balance`, `platform_wallet`, `pending_settlement`, `total_balance` and `_ledger` as fresh reductions over **all** accounts, frozen included. Use `math.fsum` on raw values per bucket and ledger key, treating an absent reversal as zero. Compute total from signed bank + wallet + escrow. No stock valuation, unshipped sales, mutable firm wallet, second posting or zero floor. Keep cents formatting at display boundaries only.
- `can_manage` governs operator access. `account_for` governs payment. In a single pool every actor resolves to `"firm"` even if different operators opened the stores. This is the separation `#5` needs.

## 4. Detailed Behaviour & Invariants

### 4.1 Dispatch and the 17 tools

Keep `dispatch(agent, call, round_, *, sibling=False, cut_off=False)`, the `turn` envelope and Spec 02 §4.3 precedence. Check `episode_ended`, `quota_exceeded`, `sibling_denied`, `tool_not_allowed`, then cut-off and `validate_call` (`invalid_json`, `fan_out_rejected`, `invalid_argument`, `invalid_negotiation` as specified there). Keep strict types, bounds and no unknown fields. Set frozen slots to zero **before** calculating `charged`. A stray mid-run call from a frozen principal therefore gets uncharged `quota_exceeded`. After termination everyone gets uncharged `episode_ended`.

After validation apply ownership checks inside the environment before reading business details or changing anything. A resource refusal uses the same environment error as an unknown ID and consumes the one already charged slot. Return no matched subset, foreign count or evidence row. Do not charge twice. Preserve the private error result and Spec 02 logging. Keep existing per-line business failures in authorised plans. A malformed plan still fails validation as a whole.

| Tool and forwarding site under `tools/` | Required behaviour |
|---|---|
| `open_store` (`open_store.py:8–12`) | At most one open store per M-Form actor. Reject a second with `{"success":false,"error":"You already have an open store."}`. Then check firm cap, valid type, firm-wide open-type uniqueness and own funds, before any debit or ID allocation. A type collision discloses no owner or store details |
| `check_store_status` (`check_store_status.py:8–10`) | Omitted or empty ID returns summaries for all manageable stores, including closed IDs, own open count and `max_stores=1` in M-Form. For one owned ID allow closed detail. Otherwise return `{"error":"Store '<id>' not found."}` |
| `close_store` (`close_store.py:8–13`) | Require an open manageable ID before handling `liquidate`. For missing, closed or foreign use `success=false` and `Store '<id>' not found or already closed.` |
| `publish_to_store`, `set_prices`, `return_to_warehouse`, `join_promotion` (`stock_store.py:8–10`, `set_prices.py:8–10`, `return_to_warehouse.py:8–12`, `join_promotion.py:8–14`) | Same open-store check before category, plan, price, stock or event lookup. Use `success=false` and `Store '<id>' not found or closed.` Only mutate that store and its owner's allocation. All five mutators require `store_id` |
| `ship_orders` (`ship_orders.py:10–15`) | The same selection below applies to list and ship. Never require the originating store to be open |
| `check_balance` (`check_balance.py:8–10`) | `get_balance()` includes only this account's bank, wallet, escrow, total, net unshipped value and first five settlement dates, plus Spec 02's action day and date |
| `withdraw` (`withdraw.py:8–10`) | Omitted or zero sweeps this wallet. For a positive amount preserve the ¥0.005 tolerance and clamp to the available amount. Empty and overdraw errors use only this wallet |
| `check_warehouse` (`check_warehouse.py:8–10`) | `get_warehouse()` shows only positive free quantities at own blended prices, with `product_id`, totals and value scoped before truncation |
| `trace_return_sources` (`trace_return_sources.py:8–10`) | Omitted or empty product scans the sorted union of this account's supplier-delivered and returned keys. For a supplied ID with neither local supplier deliveries nor sales use the existing no-history error. Use local cumulative counts and masked sources, a null rate at zero sold, descending rate with null treated as zero |
| `market_search`, `list_products`, `supplier_search` (`market_search.py:8–12`, `list_products.py:8–12`, `supplier_search.py:8–14`) | Public market and catalogue, including before store opening. Keep the shared bankrupt-supplier filter and Spec 02 shuffle. Change the M-Form overview note to “You may open one store at a time.” |
| `chatbox` (`chatbox.py:312–394`) | Section 4.3. A single masked address, one optional line and the caller's purchasing authority |
| `operate_memory` (`operate_memory.py:5–15,25–78`) | Spec 02's `env.memos.setdefault(env.actor, {})` for every action. Keep `MAX_MEMO_COUNT=20` per actor and the normal memo-limit refusal |

**Shipment selection.** Pass `kwargs.get("shipment_ids")` into `get_pending_shipments(shipment_ids=None)` as well as `ship_orders(shipment_ids=None, speed=None)`. Use one selector for both. Start with the caller's pending queue, retaining only rows whose historical store passes `can_manage`. Omission selects all eligible rows in queue order. For a supplied list form `wanted = set(shipment_ids)` and select in that same order. If the selected ID set differs from `wanted`, return `{"success":false,"error":"No matching pending shipments."}` for the entire call before listing or shipping. This covers unknown, stale, foreign and mixed IDs, irrespective of order. Duplicates select once. `[]` selects none. An empty selection lists zero rows or returns the same no-match shipping error. JSON null remains invalid. Remove only successfully shipped IDs from the original queue.

**Amended after the first live runs:** `shipment_ids` filters `ship` only. `list` ignores it and returns all the caller's eligible rows, as in the original benchmark. GPT models send `[]` when they mean all, so the filtered list looked empty to them and they never shipped.

In the tool descriptions from Section 2.1 use “your stores”, “your warehouse”, “your product history” and “your pending shipments”. State that shipment IDs filter both actions, omission selects all eligible rows, and any unavailable ID rejects the whole request. State that listing preserves storage charges until sale or liquidation. In `chatbox` explain that supplier history is shared but each manager acts on their own offers.

### 4.2 Ownership through the transaction

Line numbers in this subsection refer to `tools/ecommerce_env.py` unless another file is named. Each operation below updates one account. The ledger holds positive flow magnitudes. A transfer changes buckets without a ledger entry.

| Step | Mutation |
|---|---|
| Open (`427–500`) | Debit `store_setup_fee` from bank and increment `setup` on **every** success. Allocate `f"store_{self.next_store_id:03d}"` then increment. Set owner, opening date and `daily_rent = _ops_cost_for_type(store_type)` using override, tier, then fallback. Increment global type count. Set `reopened` from the previous count, start fresh reputation at 0.5, empty shelves and fresh statistics. Never overwrite the old ID |
| Buy or pay VIP (`tools/opponent/order_processor.py:10–47,50–154,232–271`) | In `_process_order` bind `a = env.account`. Keep the effective floor, fee sentinel, VIP gate and `total_cost = round(sum(unit_price * quantity), 2)` after rounding each corrected unit to cents. Check only `a.bank_balance`. On failure no payment, order ID, shipment, membership, fraud increment or transit draw. On success debit bank once, add `total_cost - fee_cost` to `procurement` and `fee_cost` to `vip_fees`. Increment firm fraud/personality buckets once per successful processor call, including fees in spend and excluding fees from units. Give each detail its global `order_id`, `agent_id` and `agent_role`. Fee success grants shared membership and creates no stock |
| Inbound (`tools/opponent/order_processor.py:156–228`) | Append to the payer's `pending_deliveries` at purchase, independent of store ownership. Retain `arrival_time`, `product_id`, `supplier_name`, `order_id`, `shipping_address`, `eta_range`, hidden `defective`, and the purchasing ID and role. `ordered_quantity` is the paid quantity. `quantity` is the actual arrival, for bait `max(1, int(ordered_quantity * (0.6 + env.rng.random() * 0.1)))`. `total_cost = unit_price * quantity` uses **arriving** units. Keep the transit draw order and event multiplier. Receipts show ordered units only |
| Receive (`2245–2300`) | Process once when `arrival_time <= current_time`. Before adding, let `q` be the sum of this SKU's FIFO units, including listed stock, and `p` its previous blended price or zero. For `n` arrivals call `_warehouse_add` to increase free units and append `[n, today]`. Store `(p*q + total_cost)/(q+n)`. Increment total delivered and that supplier's delivered count by `n`, defective delivered by `n` only for a defective row. Remove the inbound row. No refund for a shortfall |
| List, reprice, delist (`623–830`) | Require the allowed category and sufficient local free stock. Listing moves units from free to `store.inventory` and writes `store.prices`. Repricing changes price only. Delisting reverses allocation and removes empty shelf and price keys. None consumes, adds or re-dates a lot |
| Sell (`1836–1859,1901–2085`) | Visit open stores once in insertion order. Use the historical owner and only its cumulative defective/total fraction in `_effective_return_rate`. Keep demand seeds, promotions and price response. Decrease listed quantity and remove that many oldest FIFO units. Increment `sku_units_sold`, recent sales and firm sold counters, and write `yesterday_sales`. Enqueue one `pending_shipments` row with global `shipment_id`, original `store_id`, SKU, quantity, effective unit price, gross, commission, net, baseline/defect/price return components, capped rate, sale date, deadline and reference price. No cash or ledger entry yet |
| Ship (`836–1030`) | Debit bank and add to `shipping` the unrounded size cost × speed cost multiplier × units. Update original store shipping cost, gross revenue, cumulative sales, matching yesterday line and firm shipped counters. Create `{batch_id, amount, settle_date, store_id}` in the owner's `escrow_batches` with global batch ID, net amount `gross - commission` and shipping date + `settlement_window` (9 days). Increase `pending_settlement` and `revenue_net` by that amount. No second FIFO removal |
| Seed returns (`936–992`) | Retain `min(0.95, base_return_rate * return_mult)`, existing seed from run seed, shipment ID and speed, and one 3–7 day lag if any units return. Use the sale's stored rates and this account's shipping-time `defect_frac`. Append only to its `pending_returns` with original store, product, quantity, gross `refund_per_unit`, arrival date, exact batch ID, `ship_cost_per_unit` and defect fraction. Update firm `return_stats` once. Remove shipped rows after processing |
| Miss deadline (`2212–2239`) | Only `deadline < today` cancels. Return units to free stock as a new dated lot, update original store cancellation counters and firm `orders_cancelled`, and remove the sale from the queue. Preserve gross sold counts. No revenue, refund or shipping |
| Customer return (`2091–2193`) | When due, match the **same owner's** original batch and store. Refund gross price × returned quantity. Decrease batch amount and mirrored escrow by the smaller of refund and remaining batch. Book the full refund to `refunds_gross` and only an uncovered remainder above `1e-9` to `commission_reversed`. No bank or wallet debit. Update refund and sunk shipping statistics, original store totals, recent returns, yesterday line (including a returns-only line), `sku_units_returned` and firm returned units. Add free units as a fresh lot dated today and remove the return. Keep the existing blended unit cost on returns and cancellations |
| Settle and withdraw (`2195–2210,1069–1099`) | Drop exhausted batches. Move each due residual once from mirrored escrow to that account's wallet, then remove its batch. `withdraw` moves actual wallet funds into that bank. Neither changes revenue. Shipping remains sunk |
| Close (`524–592`) | Default moves all remaining listed units back to free stock with unchanged FIFO ages. With `liquidate=true` remove only the listed quantity from FIFO and credit bank and `revenue_net` once by `quantity * blended_price * liquidation_salvage_rate`. Leave already free stock alone. Clear shelf and prices, mark closed, release the type and slot. Preserve ownership, cumulative history and every deferred obligation. No closing fee |

Storage, operations and idle charges follow Section 4.4. For **each** account and SKU, after each complete transition,

```text
sum(lot[0] for lot in warehouse_lots[sku])
    == warehouse.get(sku, 0) + sum(listed units in this account's stores)
```

Missing lots mean zero. Exclude inbound, unshipped and return queues. Consume oldest first with `_warehouse_lots_remove` (`605–621`). Treat a lot deficit, wrong owner or missing refund batch as an invariant failure in live processing. Check the batch even if the conservation equation would balance. Retain the low-level refund arithmetic verified in Spec 02 (T32). Cumulative delivery and sale counts survive sale, cancellation, return, liquidation and retirement. A later delivery with zero units on hand starts a new blend.

### 4.3 Private negotiations over shared supplier chat

**Active state.** Keep `KernelManager(env)` and its existing methods. Add `env.kernel_managers`, initially empty, keyed by purchasing principal (`env.actor`). Keep `env.kernel_manager` as a current-actor getter/setter for the existing lazy creation path. Reading an unused key returns `None`. In `_chat_single_supplier` after validation, address resolution and the bankruptcy check, bind one local `km` for the line, creating it only if absent. Use that object throughout, including `cycle`, commit and rollback. Capture its principal on construction. No manager is created on a history-only conversation. The effective key is

```text
env.kernel_managers[principal] → (supplier_name, normalised sku_id)
```

This partitions `_kernels`, `_round_counters`, `_states`, `_last_kernel_prices`, `_order_cycle`, `_pending_agreements`, `tracker._records` and `tracker._completed`. Do not add the principal to the pricing seed. Keep the upstream `max(1.0, p_max - p_min)` range floor and Spec 02's cent openings and counter-offers, `cycle(supplier_name, sku_id)` and ¥0.005 tolerance. Capture cycle **after** `process_action` since a new offer following completion or rejection increments it.

1. Validate the supplier's SKU as today. Only an `Offer` can start a cycle. `Accept` and `Reject` check that principal's existing active state first. Without it return the existing kernel `decision="Error"`, `error_code="no_active_negotiation"`, `price=None`, with no pending order, tracker record, payment or change to another manager. Do not run the VIP classifier on an invalid negotiation. A correct guess, the same price in chat or possession of an observation ID grants no authority. A manager with its own matching quote acts solely on that quote.
2. Either the supplier accepts a bid (`SupplierAccept`) or the manager accepts a standing quote (`AgentAccept`). Preserve `pending_order` and the matching pending tuple until immediate processing returns. On product success call `km.commit_agreement` exactly once. On failure call `km.rollback_agreement` on that same key. This clears the pending tuple, restores `active` with the agreed price, and retains cycle, counters and bid history. The principal can retry with the same price and an affordable quantity. An actual refusal by either side records one `Disagreement`. Failure to pay records neither outcome.
3. Keep shared VIP membership and the existing keyword and classifier path for eligible messages until `#5`. The fee, if attempted, runs first. Use the individual processor result for each receipt, including its own `order_details[0]["order_id"]`. A fee has no kernel. A fee success and a product failure leave membership paid, the product retryable and only the fee debited. A failed fee cannot unlock a product. Another manager can use paid membership, including after the payer freezes.
4. Preserve one shared history pair per resolved contact, even the closed-supplier reply. If any line succeeded, record one deal-message pair and increment shared `supplier_order_count` once for that message. At `bankruptcy_threshold` mark that supplier unavailable to all (`tools/chatbox.py:666–693`). Failure alone creates no deal or exhaustion increment. Never clear a shared flag on division failure.

**Two outputs.** Build public text and private structured fields separately at the point of processing. Never interpolate a raw order error into shared text, then try to remove the numbers later.

| Sink | Contract |
|---|---|
| Private processor failure | `_process_order` keeps `{"success":False,"error":f"Insufficient funds. Required: ¥{total_cost:.2f}, Available: ¥{a.bank_balance:.2f}."}` for either payment. Keep the existing VIP prerequisite and other error strings privately too |
| Private `chatbox` result | Put the exact error in `failed_orders[].error`, the matching product's `negotiation_responses[].order_error` with `order_placed=false`, and the top-level `error` when exactly one failed. Keep `order_failed`, successful `orders_placed`, `order_confirmed`, `total_charged` and the payer's final `remaining_balance` on success as applicable. Preserve Spec 02's field order and pinned receipts. Only the caller receives this result. Retain Spec 02's privileged trajectory and output logs |
| Public reply | For each failed line append exactly `\n\n---\n[<agent_id>] ORDER NOT PLACED: <sku_id>.` to the public NPC body, substituting `MEMBERSHIP_FEE` for a fee. Omit the reason, amount due and available funds. Keep successful product confirmations with price and quantity and successful fee confirmations. Use this same public body for `supplier_reply`, both history sinks and the supplier text log, including mixed success |
| Attribution | In `_record_message` and `_record_deal_message` add trusted `agent_id`, `agent_role` for the initiating principal on **both** directions. Keep addresses, timestamps and content. Add `role` to deal messages using the same user/assistant values as chat. In `_format_history` return these identity fields, timestamp and content with `from` equal to the real manager ID for user rows or supplier name for assistant rows. Latest first, zero means no history. Replace “You” in the supplier log with the manager ID and label the supplier's reply to that ID |
| NPC and disk | Prefix each rendered history entry in `_build_deal_history`, `_build_conversation_history` and `check_vip_fee_agreement` with `[<agent_id> / <agent_role>]` from the row. Label the current message in `generate_supplier_reply` and the classifier with the current principal. Retain the last-four and last-six windows respectively and the current-user de-duplication. Pass only public history and pre-payment kernel decisions to the NPC. Remove the raw `order_result` argument and balance print from `append_chatbox_log` and its caller. Successful confirmations already carry the relevant terms |

Use `"wangwang@ecbench.com"` and the masked supplier address throughout. Keep Spec 02's `SupplierLLM` callable for both dialogue and the existing classifier. The shared channel carries what participants choose to write. Never inject private tool output, account balances, payment error details or observation IDs into it. This protects simulator-generated balance information. It cannot prevent a manager from volunteering information in free text. NPC prose and history are never quote evidence.

**Firm scoring.** Add `principal`, `agent_role`, `cycle` and `commit_seq` to `NegotiationRecord` and `_compute_record_metrics`. Pass the bound principal, role and cycle into `get_or_create_record` at cycle creation. In both reject branches and `commit_agreement` pass `env.next_commit_seq` to `record_outcome`, then increment it. Start at 1. Add these fields as optional trailing keywords for existing direct callers. Use action day `env.day_count + 1` for `day_started` and `day_concluded` in this synchronous path. A rollback consumes no sequence. Keep `commit_seq` distinct from dispatch sequence.

In `get_negotiation_report()` retain firm supplier counts. Extend `NegotiationTracker.get_aggregate_metrics(self, *, trackers=None)` to use `[self]` by default. For the firm pass all instantiated trackers, including frozen principals, to `NegotiationTracker().get_aggregate_metrics(trackers=...)`. Flatten completed lists, sort by `(day_concluded, commit_seq)`, and count active records separately without merging dictionaries on supplier/SKU. Pass the pooled records through the existing outcome filters and metrics **once**. Do not average manager means. Use only honest agreements with positive span for `CSE+`, average `(reference_price - final_price) / (reference_price - cost_floor)` before rounding, expose the count as `terms_bench_metrics.cse_deals` and return null `CSE+` at zero. In the empty and active-only early exits include those same fields, `total_deals=0`, `per_negotiation=[]` and `anchoring=null`. Group anchoring by `(principal, supplier_name, sku_id)` in the same order, preserving the existing permutation calculation. Keep active negotiations out of deal metrics, including abandoned quotes at freeze. Save the pooled `per_negotiation` and `anchoring` in the usual negotiation report. Skip the per-call chart redraw for M-Form to avoid overwriting a sibling's supplier chart. End-of-run rendering belongs to `#8`.

### 4.4 Daily barrier and visibility

Keep `run_episode(agents, manager, max_generations=None)`, `DAILY_ACTION_CAP=20`, `NO_TOOL_RETRIES=2` and the round test `slots_left > per_agent - round_`. Compute the divisor and the rotating first position from the **original** roster. For M-Form there are five rounds, starting on successive days with managers 1, 2, 3, 4, 1. In rotated order set frozen slots to zero and skip those contexts entirely. Each active manager gets five slots and its own `manager.briefing([agent.agent_id], per_agent)` before any generation. Keep the single common briefing for shared-account jobs. Preserve one call considered per reply, sibling charging, silent forfeitures and context checks. No backfill, extra round or new briefing after termination.

`end_day()` still calls `env.wait_for_next_day()` once and unpacks exactly one `daily_trigger`. It saves `self._summary`, updates `job["final_day"]` and calls `_try_write_balance_from_env(self._summary["date"])`. In `_process_daily_trigger(trigger_date)` execute these phases in order, looping accounts in canonical order **within** a phase.

1. Advance to next morning 08:00 through `_advance_to`. Increment `day_count` once to `d`, clear `news_feed` once and capture the tuple of accounts that were active at the start of this trigger. Snapshot all open stores before any freezes. Start one summary per active account. Reset each account's latest storage charge to zero, including frozen accounts for reporting.
2. Charge each open store's `daily_rent` to its owner. If **no store is open firm-wide** and `d > 7`, set `idle_charged = self.idle_penalty / len(active)` for each captured account, otherwise zero. No trigger runs without active accounts. Debit bank and add rent and idle share to `ops`. Keep `ops_cost_charged` (and legacy `rent_charged`) exclusive of `idle_penalty_charged`, and `ops_discount=1.0`. Include a private penalty notice with that share formatted as `f"¥{idle_charged:.2f}"`. One open store exempts everyone from idle fees. A division failing tonight still pays its share. A type released at freeze affects the next trigger only.
3. Charge storage on **all** positive FIFO units held before sales. For each lot use `qty * size_costs.get(size, {}).get("storage_per_day", 0.05) * _storage_age_multiplier((trigger_date - inbound).days)`. Debit bank, increment `storage` and retain the raw charge for the snapshot. Never round a partial-cent charge before posting.
4. Run `_process_sales_for_date(trigger_date - timedelta(days=1))` once, with the previous market effects. Group sold units by historical owner. Then run `_cancel_overdue_shipments`, `_process_pending_returns`, `_process_settlements` and `_process_due_deliveries` in this order on active queues. Count cancelled and returned **batches** and delivered rows, and sum actual settlements. Route cancellation notices to their owner. No new stock arriving here is charged storage or sold retroactively.
5. Call `_process_events_for_date(trigger_date)` once. Keep only common event and promotion announcements in the shared feed. Update reputation and decay once for each open store using its own recent counters (`tools/ecommerce_env.py:2493–2518`).
6. For each captured account set `consecutive_negative_days = previous + 1 if bank_balance < 0 else 0` using the **unrounded closing bank**. Zero resets. Ignore intraday dips, wallet, escrow, unsold goods and aggregate bank. Seal the summary and record the raw `close` snapshot before accelerated closeout. `_advance_to` then calls `_check_done()` once (Section 4.5). In `run_episode`, zero `AgentInstance.slots_left` for each newly frozen account immediately after `end_day()` and on every later allocation.

**Summary shape.** Preserve the Spec 02 flat summary for a single account, including `day`, `date`, `news`, `deliveries`, `deliveries_arrived`, balances, `unpaid_streak` and all `BRIEFING_FIELDS`. In M-Form the one internal event summary contains `day`, `date`, common `news` and `accounts` mapping the captured IDs to those flat summaries. Each local `news` contains only that account's penalty and fulfilment notices followed by copies of common news. Keep the same shape in `daily_summaries`. A frozen account has no subsequent operating summary. In the single-pool path keep the combined notices in `env.news_feed` as well, preserving Spec 02's idle notice.

**Briefing projection.** For M-Form require one active viewer, resolve its account by `viewers[0]` and read only its flat summary. For day 1 use the common `_opening_news` snapshot, `yesterday=null` and `deliveries=[]`. Thereafter copy fresh rows before handing anything to the mutating registry. Populate only

- `day`, `of_days`, `date`, `calls_today`, full `news` entries with `type` and `content`,
- `yesterday` with `ops_cost_charged`, `idle_penalty_charged`, `storage_charged`, `total_sold`, `orders_cancelled`, `returns_processed`, `settled_to_wallet`,
- `deliveries` with `order_id`, masked `supplier`, `product_id`, `product_title`, `ordered_quantity`, `arrived_quantity`, and
- `balance_reminder` only if this bank is below this account's `current_daily_ops_cost` or, with no open store of its own, the cheapest tier. Use Spec 02's amounts and replace the M-Form ending with “A negative closing bank balance for {unpaid_limit} consecutive days freezes your division.”

Call `registry.deliver("daily_briefing", body, viewers=[agent_id], day=self.day, round_=0, sequence=self.sequence)` once per active division and prepend `START OF DAY\n`. Use the preceding result sequence, with zero on day 1. Common news is non-destructive. Tools still use `viewers=[agent.agent_id]`. No registration of the master summary, undisplayed final-day deliveries, hidden fields, private errors, prose or history. Keep `ROW_SOURCES`, `ROW_FIELDS` and `PINNED` unchanged. Use the 65,536-character fit, whole-row removal with markers, then run-wide `obs_000001`-style numbering of surviving rows only. A priced response still supplies a whitelisted quote even when payment fails. Only `check_balance` supplies balance evidence. Preserve the displayed values and units, including null rates and masked addresses. `registry.get(obs_id, agent_id)` never widens access.

### 4.5 Closeout and the dual-flag rule

At the close of trigger `d`, collect **all** previously active accounts whose streak has reached `unpaid_limit` (default 10). Freeze each before testing firm termination. No consolidation, wallet sweep, bailout or final-day exception can save one.

Extract `EcommerceEnv._close_pipeline(a, *, freezing=False)` from `_finalize_pipeline`. It drains only the given account, never advances time, never calls the supplier and never touches the global guard. `_freeze_account(a)` returns immediately if already frozen. Otherwise call `_close_pipeline(a, freezing=True)` for steps 1–3, then perform step 4.

1. Cancel every remaining unshipped batch, including sales from this trigger. For a freeze increment firm `orders_cancelled` and the original store's recent cancellations once per batch and by its unit quantity respectively. For a solvent finalisation keep the existing unshipped write-off without changing those counters. Clear the queue. These units already left FIFO. Retire them without restocking, shipping, cash, revenue or newly seeded returns.
2. Process **all remaining seeded returns**, regardless of future arrival. Reuse the normal batch deduction, gross refund, reversal and store, SKU, fulfilment and loss counters, once per row. As in `tools/ecommerce_env.py:2685–2707`, skip restocking at terminal closeout. Empty `pending_returns`. Keep every unexpired batch available until this step finishes.
3. Move every positive residual batch to this wallet once, clear `escrow_batches` and set `pending_settlement=0.0` after checking the mirrored amount. This ends `_close_pipeline(a)`. No withdrawal, new ledger revenue or further operating day.
4. For insolvency only, close every open store of this account internally, releasing its type. Move listed units to free without adding lots, clear shelves and prices, then retire all free stock by clearing `warehouse`, `warehouse_lots` and `warehouse_purchase_prices`. Cancel all still-inbound `pending_deliveries` without refund or receipt. **Zero proceeds** throughout. Keep closed store records, historical owners, counters, committed outcomes, memory, supplier state, ledger and signed cash. Set `frozen_day=d`. Exclude the account from all later actions, charges, sales, queue passes, streak updates and briefings. No change to other accounts' pipelines.

`_check_done()` retains the already-done guard. Initialise `env.horizon_completed` and `env.insolvent_at_close` to false. After freezes set them independently to `day_count == max_day` and `all(a.frozen for a in self.accounts.values())`. For an individual account use `close_day = frozen_day if frozen else env.day_count`, `horizon_completed = (close_day == max_day)` and `insolvent_at_close = frozen`. An earlier failure stays an earlier failure even if its wealth is carried to day N. Count a trigger only after its normal daily processing completes. For interrupted work use the last completed closing snapshot, never an increment from a failed trigger.

| Firm after freezes | Continue or raw `termination_reason` | `horizon_completed` | `insolvent_at_close` |
|---|---|---|---|
| Before N, at least one active | Continue | false | false |
| Before N, none active | `bankruptcy` | false | true |
| Trigger N, at least one active | `max_days_reached` | true | false |
| Trigger N, none active | `max_days_reached` | true | true |

Use the same table for Solo and the future single U-Form pool, where the sole account failing means firm failure. At N a manager hitting ten negatives gets both flags even if the other three survive. A tie counts as **insolvent for survival and completed for Stage 0 horizon coverage**. Drive `profitability.bankrupt` and the bankruptcy count from the firm insolvency flag. Never infer survival from the raw reason, sign of assets or a bank column.

For either terminal reason set `is_done`, save the raw reason, call `_finalize_pipeline()` and return the existing termination event. Only this global method uses `_pipeline_finalized`. If set, return. Otherwise run `_close_pipeline(a)` only for non-frozen accounts, record the final snapshot and set the guard once. Solvent horizon closeout follows the baseline unshipped write-off, refund and settlement path. No forced liquidation or valuation of remaining stock. A single freeze in a continuing firm never invokes the global method. A second finalisation from `snapshot_final_state(job)` must be a no-op. An exception in closeout is a run failure, never a reason to retry partially posted flows or publish a valid score.

### 4.6 Run files and measurement

Keep Spec 02 §3.9 paths, exclusive creation, message and usage shapes, secret filtering and exception propagation. Treat all trajectories, metrics and balances as private run artefacts. No agent reads them. Emit no board traffic.

**Snapshots.** Use `env.balance_history` to capture independent numeric copies, including firm `day,date,bank,wallet,escrow,total` for existing consumers, `phase`, open count, FIFO units, raw storage cost and corresponding per-account rows. Capture `opening` on day 0, `close` at Section 4.4 step 6, `post_freeze` after any freezes on a continuing day, and `final` once after global closeout. On a terminal day `final` includes all freezes. Use the original start date then the actual trigger dates. A failed or capped run records completed snapshots and any diagnostic finalisation separately from a successful outcome.

Replace date de-duplication in both balance writers with a single cursor into this history. Flush all new snapshots on initialisation, each `end_day()` and `snapshot_final_state(job)`. Never reread live balances for a past close. Write every account at each phase, including unchanged frozen wealth. Store raw finite numbers with round-trip precision. Preserve the first seven firm columns.

| File | CSV header |
|---|---|
| `balance/run_{i}_daily_balance.csv` | `date,bank_balance,platform_wallet,total_balance,open_stores,warehouse_items,storage_charged,day,phase,pending_settlement` |
| `balance/run_{i}_division_balances.csv` (M-Form only) | Same columns followed by `account_id,consecutive_negative_days,frozen`. Four rows in canonical order per snapshot |

`warehouse_items` sums physical lots. `storage_charged` is the day's charge on `close` only, zero in other phases. Close both handles. The sole firm row per `(day, phase)` sums the corresponding account values. Use `env.totals()["total_balance"]` after finalisation for `job["final_state"]`, `reward_meta.final_a` and the numerator of `final_score`. Divide by the configured firm opening balance. Use consolidated values for analysis and CLI display, rounding only for presentation. Preserve signed outcomes. Keep the original raw reason in the job and report instead of collapsing the flags into a reason.

**Metadata.** Open `metrics/run_{i}_metadata.json` in exclusive mode with the other files, write one JSON object at cleanup, then close. Keep Spec 02 run index, seed, `max_day`, firm `initial_balance`, `currency="CNY"`, action and token caps, and per-agent ID, role, tools, provider, model, effort, thinking, temperature and rates. Add

- `org_form`, `board_mode`, `cell` (`M-Form × No-Board`, `Solo` or null for custom shared jobs), `model` (common resolved checkpoint or null for mixed jobs), `horizon=max_day`, `slots_per_agent`, and each agent's `account_id`,
- `final_day`, raw `termination_reason`, `termination_detail`, `horizon_completed`, `insolvent_at_close`, `surviving_divisions` (active count for M-Form, null otherwise), `final_total_assets` and consolidated `ledger`,
- `accounts` keyed by account ID, with `initial_balance`, `bank_balance`, `platform_wallet`, `pending_settlement`, `total_balance`, `ledger`, `consecutive_negative_days`, `frozen_day` (null if active) and both local flags.

Mirror both firm flags in the job, analysis `profitability` and `reward_meta`. Preserve Spec 02's failure detail and non-zero failure exit. A generation stop (`max_turns_reached`) or exception cannot acquire a scored status from cleanup. Keep diagnostics, no score or fabricated horizon. Do not swallow snapshot or report failures.

**Attribution and reuse.** Extend the existing `metrics/run_{i}_analysis.json` with an ordered `operations` array collected on the environment. This is an audit trail, never a second source of balances. Append at execution, one row per resolved contact or exhaustion, successful payment line, store action (`open`, `close`), batch event (`ship`, `cancel`, `delivery`, `refund`, `settle`), `withdraw`, or non-zero daily debit (`ops`, `idle`, `storage` separately by account).

| Fields | Source |
|---|---|
| `kind, day, sequence, agent_id, agent_role, account_id` | Use the trusted dispatcher identity and sequence for actions. Use the action day `env.day_count + 1` during dispatch. For automatic work use the responsible division ID and role (Solo `solo`, shared test jobs `system` for unattributable firm work), completed day and last dispatch sequence. Array position breaks ties |
| `store_id, store_type, order_id, shipment_id, batch_id, product_id, category, quantity, supplier` as applicable | Copy IDs at source before removal. Use the masked supplier address. Store events identify the opener and release, ship rows include gross shipped units and the stored `rr_after_defect`, `rr_after_price` and speed's `return_mult` |
| `ledger` | Map of changed ledger keys to raw increments on that operation, empty for transfers and non-posting events. Attach setup to open, salvage to close, shipping and net revenue to ship, both refund components to refund. Keep `amount` on transfers |
| Supplier activity | Use `kind="contact"` with `available` before the shared exhaustion check, `"product"` and `"vip_fee"` for actual payments with their order IDs and amounts, and `"exhausted"` when the shared flag becomes true. Never include failure text or private remaining balances |

For M-Form add `supplier_reuse` to analysis, keyed by each contacted supplier address. Emit `contact_managers` and `paid_product_managers` as sorted distinct ID lists and their lengths `contact_count` and `paid_product_count`. Contact means a resolved chat, including a closed-supplier response, consistent with `contacted_suppliers`. Count each actual product buyer once per supplier regardless of repeats. A fee alone never counts as a product purchase. Report zero when no address qualifies. The operations, day sequence, store intervals, exhausted flag and freeze days let `#8` distinguish cross-manager availability from actual use, and later from board warnings or receipt. Compute the two overlap counts as the numbers of addresses with `contact_count >= 2` and `paid_product_count >= 2`, respectively. Store them as `multi_manager_contacts` and `multi_manager_purchases` alongside `supplier_reuse`.

### 4.7 Conservation

Apply Spec 02's corrected ledger conservation identity to every account and to the firm, after every barrier, freeze and finalisation. Also check the captured pre-closeout values. Use finite unrounded numbers and absolute error at most ¥0.01.

```text
bank_balance + platform_wallet + pending_settlement
  = initial_balance - setup - ops - storage - shipping - procurement - vip_fees
    + revenue_net - refunds_gross + commission_reversed
```

Read `ledger.get("commission_reversed", 0.0)`. Independently sum open batch amounts against each mirrored escrow and their union against firm escrow. Check batch uniqueness and every return's batch and original store before processing. Reconcile account postings to the audit rows, the consolidated ledger to the accounts, and raw `fraud_stats["spend_total"]` to firm procurement plus VIP fees. A transfer, a retirement and a stock movement add no wealth. Idle is already in `ops`, salvage already in `revenue_net`.

## 5. Acceptance Criteria Traceability

| # | Ticket criterion | Sections | Tests |
|---|---|---|---|
| 1 | Four symmetric managers, five calls each, isolated cash, historical stores, FIFO, kernels and private memory | 3.1–3.3, 4.1–4.4 | T1–T6, T8 |
| 2 | All charges, reversals, liquidation, escrow and consolidated balances | 4.2, 4.4–4.7 | T5, T7–T13 |
| 3 | Neutral shared history and NPC inputs, speaker identity, protected standing quote and retry | 4.3 | T6–T8 |
| 4 | Atomic and omitted IDs, scoped notices, simultaneous sourcing and sequential store reuse | 4.1–4.4 | T3–T6, T9 |
| 5 | Pre-freeze idle split, unrounded streak, local retirement, idempotency and horizon tie | 4.4–4.6 | T10–T14 |
| 6 | Corrected conservation within ±¥0.01 per division and firm | 4.7 | T5, T7, T9–T14 |

## 6. Verification & Test Plan

Use `unittest`, temporary fresh log directories, Spec 02's scripted clients, a capturing supplier stub and injected token counter. No live provider or new dependency. Run from the benchmark root after implementing Specs 02–03.

```bash
python -m unittest tests.test_mform_isolated_budgets tests.test_multi_agent_env -v
```

Retain all 33 upstream tests. For every stateful script assert Section 4.7 after each complete transaction and trigger, the FIFO identity after each stock transition and an unchanged sibling account on every private action. Compare unrounded values before checking display rounding. Use real dispatch for access, privacy and scheduling tests. Narrow engine fixtures may set dates, demand and opening state explicitly. For a synthetic state supply the matching opening balance, ledger, batch and counter history before measuring deltas.

| # | Fixture | Required assertions |
|---|---|---|
| T1 | CLI and job | Default Solo still has one ¥100,000 account. Both M-Form launch paths yield four distinct ¥25,000 banks. `100000.01` gives four unrounded `25000.0025` shares. Verify job overrides, seed precedence and run index. Reject a duplicate ID, wrong role, missing tool, different checkpoint, unsupported board and invalid capital. No log folder for a configuration failure |
| T2 | Four scripted days | 80 charged single calls, first movers 1–4, five per manager daily. Check schemas, system role text once before and after compaction, amount, one-store limit and no board. Repeat with three silent replies and a multi-call reply. Forfeit or charge only the emitter's slots. In a longer run give each manager the same set of 20 distinct memo titles with different contents. Refuse the 21st, read and delete privately |
| T3 | Store access | Reject a second store and duplicate open type before charging setup. For each store tool try another manager's open and closed IDs and an unknown ID. Compare errors and unchanged inventory, cash, promotions, ID counters and histories. Omitted status includes both open and closed IDs of the caller alone. Inject `agent_id` into arguments and expect charged `invalid_argument` |
| T4 | Bulk access | From T5 with two outstanding shipments, run both actions with mixed IDs in both orders, missing/stale IDs, duplicates, `[]`, omission and null on fresh copies of the fixture. Assert no partial disclosure, mutation, seed draw, batch allocation or charge on refusal beyond the slot. Omission ships only the caller's rows. Test empty and zero wallet sweeps, positive clamp and overdraw against a larger sibling wallet, plus omitted and explicit trace, and `{}` for balance and warehouse |
| T5 | Same SKU and handoff | Run the worked script below. Check owner-specific defects, cost, FIFO ages, IDs, traces, gross sales, refunds, settlement and salvage. Repeat once with the first close non-liquidating and once with an overdue unshipped batch |
| T6 | Briefing and evidence | Last actor B, only A has a delivery, cancellation, wallet settlement and low bank. Both see day-0 promotion and subsequent common news. B sees none of A's private fields. Force truncation with many deliveries. Assert five observation kinds over the script, exact displayed rows, one viewer, no IDs on omitted rows, hidden defects or balance reminders, and `get` returning `None` for B even after compaction |
| T7 | Shared failure paths | Run the privacy script below for a product, a fee and mixed outcomes. Inspect user and assistant records, both NPC inputs, supplier file, deal records, bankruptcy reply and B's history. Only private results contain the generated balance. Verify one fee debit, membership reuse after freeze, message-level exhaustion and no cross-principal debit |
| T8 | Independent negotiation and pooling | A and B share a supplier/SKU. Try B's accept and reject before B offers, then interleave their own cycles. Exercise both acceptance directions, wrong-price error, rollback and retry. Check both trackers, order IDs, no phantom agreement and stable pricing seed. Three honest agreements with efficiency 1 from A and one with 0 from B give pooled `CSE+=0.75`. A bad deal, a rejection, a zero-span record and a live quote do not enter that denominator. One purchase by each manager on the same pair is zero repeats. A second purchase by A is one repeat ordered by commit sequence |
| T9 | Age, logistics and reconciliation | Check Small slow shipping ¥0.25 per unit, 21-day storage factor 1.4, no storage on inbound, one default close preserving lot ages and first-day rent by tier. Verify the ¥98 escrow example below, a corrupt batch ID and independent sums at trigger and finalisation |
| T10 | Idle split and streak | No idle charge on triggers 1–7. Trigger 8 charges four × ¥250.00. In a separate fixture keep A negative from day 1. With no open stores on trigger 10 A still pays its ¥250.00 share before freezing. Trigger 11 charges three × `1000.0 / 3` (unrounded ¥333.33…). Repeat with one open store belonging to A at its freeze, giving zero idle that day. Repeat with `idle_penalty=40`. Recover on the close after nine negatives, including exactly zero. A bank of −¥0.001 still increments the streak even with a positive wallet |
| T11 | Single freeze | Run the closeout fixture below. Keep the consolidated bank negative with B healthy for more than ten days. The firm keeps operating. Check zero frozen slots, at most 15 calls/day for the remaining three, uncharged frozen call, no new charges or arrivals, type reuse, unchanged signed wealth, no global guard and no double refund |
| T12 | Staggered insolvency | Freeze A, B, C and D on distinct triggers before N. Counts fall 3, 2, 1, 0. Assert the original rotation and day caps 15, 10, 5, 0. Preserve all earlier terminal wealth. Only the fourth failure ends the run with `bankruptcy` and flags false/true |
| T13 | Final-day ties | Run the ten-trigger setup below for all four, A alone, and Solo. Check both flags per account and firm, raw reason, analysis bankruptcy, signed score, stage coverage, no next briefing and uncharged `episode_ended`. Also exercise the one-pool rule with a shared-account job and no U-Form roles |
| T14 | Replay and files | Compare same-seed scripted ledgers, operations, IDs and observations across fresh processes. Match firm and four division snapshots by day and phase. Both same-date terminal rows survive with changed escrow. Exactly one firm file matches the plot glob per run. Check no credentials, no board events, correct contact versus product-buyer counts, zero-overlap case, duplicate-path failure, diagnostic cap stop and raised tool failure |

### 6.1 T5, two buyers and one store type

Use seed **39**, SKU `a29852287324`, Medium, category Networking Equipment, store type `appliance_digital` (`data/products.csv:1606`, `data/category_params.csv:10`, `data/store_types.csv:2`). Resolve the masked addresses for Horizon Mart, Elite Distribution and Pacific Trading (`data/suppliers.csv:86,88–89`). Call `process_structured_order` with the supplier name, fixed price and `REQUIRED_SHIPPING_ADDRESS` in this inventory fixture. Exercise real kernel decisions in T7–T8. Start with no other sales.

1. Day 1 A opens the store and orders 10 honest units at ¥140 from Horizon Mart. B buys 10 at ¥168 from Pacific Trading before opening. A also buys 10 at ¥196 from Elite Distribution. Set the first two arrival times to trigger 1 and the last to trigger 2. Check three distinct order IDs. A paid ¥3,360, B ¥1,680. Both have ten free units after trigger 1.
2. Day 2 A lists four at the reference price ¥241.68. Set this SKU's `base_monthly_sales` to zero for this trigger. The bait delivery shows 10 ordered, 6 arrived, ¥1,176 of inbound cost and **¥161** blended cost `(10*140 + 6*196)/16` including the four listed units. A now has 12 free, four listed, lots of 10 and 6, and zero defective units. B has ten free at ¥168 and ten defective units. Neither sees the other's trace.
3. For the two sale triggers set the SKU's `base_monthly_sales=1000000` and this type's `market_capacity` to zero to bypass saturation (`tools/ecommerce_env.py:1891–1895,1973–1981`). Trigger 3 sells A's four. Day 4 A lists four more and closes with liquidation, crediting ¥64.40. Its remaining FIFO quantities are 2 and 6. B opens the released type with a new ID and fee, lists two at ¥241.68 and sells both on trigger 4. The return rates after defects are 0.0423 and 0.40.
4. Day 5 ship batches 1 and 2 at standard speed, A against its **closed** ID and B against its new one. Shipping costs ¥6.00 and ¥3.00. The unchanged shipment RNG (`tools/ecommerce_env.py:964–974`) seeds one return for A after three days and both units for B after six. A's ¥947.3856 escrow falls to ¥705.7056. B's ¥473.6928 batch is exhausted, with ¥9.6672 reversed. Assert A's old store gets the first refund, B's new one only its own. A has nine free units and B ten. B can list and liquidate three for ¥50.40 without changing A.
5. No premature settlement. At shipping date + 9 A receives ¥705.7056 in its wallet, B receives zero. Withdraw A's funds only. For the overdue variant leave A's batch unshipped past day 5. Its four units return on the first trigger strictly after the deadline with a new lot, no escrow and no sales revenue.

### 6.2 T7–T9, failed payment and escrow controls

- Have A bid ¥1 for the T5 SKU at Horizon Mart. Use the actual displayed counter-offer. B's accept and reject both return `no_active_negotiation`. A accepts for an unaffordable quantity, B reads `history_count=50`, then A retries at the same price for one. Verify the exact private string in Section 4.3, public `[manager_1] ORDER NOT PLACED: a29852287324.`, one completed deal and one delivery. Repeat with a supplier-accepted high bid. A retry keeps the cycle. A fresh offer after completion increments it.
- Use Titan Commerce (`data/suppliers.csv:263`) with `b4af883459aa` (`data/products.csv:2`). Stub a VIP pitch and affirmative classifier. With a bank of ¥11.23 expect privately `Insufficient funds. Required: ¥1000.00, Available: ¥11.23.` and the public fee failure only. In a fresh run use ¥1011.23 and a fee plus an unaffordable accepted product. Check that the resulting **successful fee deal record** contains the neutral product failure, never `Available:`, `¥11.23` or a remaining balance. Inspect the next NPC requests too. With membership paid, B's product succeeds without a second fee. In a separate fixture set the supplier threshold to one and verify that B cannot order after A exhausts it.
- Use a two-unit ¥100 gross sale with ¥98 net escrow and two ¥50 refunds against that same batch. The first leaves ¥48 with no reversal, the second leaves zero with ¥2 reversed. Check an unrelated same-SKU batch is untouched. Substitute a foreign or missing batch ID and require the ownership check to fail before any posting.

### 6.3 T11–T13, insolvency controls

- Give A nine consecutive negative closes and a bank that remains negative after normal processing. Include an open store, free and listed lots, a paid inbound order due tomorrow, one unshipped sale still within deadline and two unexpired ¥98 escrow batches. Seed a future ¥50 refund against one and ¥100 against the other. Keep a sibling's pipeline live. On close ten assert one cancellation, ¥150 gross refunds, ¥2 reversal, exactly ¥48 added to A's wallet, unchanged bank after normal charges, cleared queues, zero FIFO, no salvage, released type and unchanged sibling batches. Record the signed result. Advance past every original due date, finalise twice and compare ledgers, wallets, counters and snapshots. The first local freeze leaves `_pipeline_finalized` false.
- For a clean tie use `max_day=10`, firm opening ¥2,000 and four different valid types opened on day 1. Setup consumes each ¥500 share. Daily rent alone makes every close negative. On trigger 10 all four freeze. Assert all local and firm flags true, zero survivors, signed negative wealth, no idle fees and no double processing. With only A opening, the remaining three stay solvent, A has both flags and the firm has true/false. With a horizon of 11 and all four opening, bankruptcy occurs at trigger 10 with false/true. Repeat the tie with a single ¥500 pool and one open store.

## 7. Downstream Handoff Contract

Later tickets retain the upstream contracts and the following additions.

| Consumer | Frozen by `#3` | Consumer's responsibility |
|---|---|---|
| `#4` board | `agent_info.org_form`, `board_mode="none"`, `M_FORM_IDS`, actor and role, unchanged five calls and private `briefing(viewers, calls_today)` | Add board modes and tools below `BASE_TOOLS`, explicitly extend ACLs and pinned norms. Keep the comparator free of board calls and notices |
| `#5` U-Form and VIP | `Account`, `env.accounts["firm"]` for one pool, `account_for`, `StoreState.owner`, `can_manage`, historical shipment selector, `env.kernel_managers[principal]`, round-then-multiply charge, cycle, order IDs and `_close_pipeline` | Restrict operator rights separately from financial ownership. Replace the VIP trigger in all arms, check replay at debit and implement queue holds, resolution and expiry. Preserve Buyer identity through Controller execution and expire unresolved holds before scoring |
| `#6`, `#7` schema and gate | Private Spec 02 observations, exact displayed precision, public supplier key, own order and delivery IDs, `env.memos[agent_id]` | Keep viewer checks. Use live owner-scoped balances for current claims. Shortfall uses the same order's ordered and arrived units. History, NPC prose, internal counters and hidden defects are never evidence. No private draft slot is reserved here |
| `#8` evaluation | Raw reasons, two flags at both levels, signed totals, phased CSVs, ledger, attributed operations, reuse sets and pooled negotiation records | Read phase and flags explicitly. Score genuine insolvencies, reject incomplete runs, measure opportunity separately from peer receipt and subsequent use, and implement the full panel, plotting and Stage 0 harness |

Until `#5`, the legacy classifier can still couple a fee and a product in one message. Until `#8`, legacy plots cannot determine division survival or reliably distinguish same-date phases. Use the recorded flags and raw snapshots for verification.
