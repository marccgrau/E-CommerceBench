# Spec 08: Multi-agent evaluation pipeline & Stage 0 full-matrix smoke harness

Implementation specification for [Issue #8](https://github.com/marccgrau/E-CommerceBench/issues/8), `Multi-agent evaluation pipeline & Stage 0 full-matrix smoke harness`, in `marccgrau/E-CommerceBench`. Baseline line references point to unmodified `main` at `b84678071c424fc94713b0a9e1ae86c519bd74c7`. Apply [Spec 02](02-multi-agent-env.md) through [Spec 07](07-write-gated-board-b3.md) first.

## 1. Scope & Dependencies

**Goal.** Upgrade all evaluation, trajectory-extraction, plotting, and comparison tooling for multi-agent runs in native CNY (`¥`), compute the frozen multi-axis evaluation panel cleanly from fresh per-run artefacts (failing hard on errors or silent fallbacks), and deliver a single-command **Stage 0 verification harness** (`evaluation/stage0_smoke.py`) plus paired **Stage 2 / Stage 3 experiment runner & analyser** (`evaluation/run_matrix.py`) implementing the BadSpend-anchored `B3 − B2` decision rule (`R2-A3`) and pre-registered Stage 3 selection rule (`R2-A4`).

**Blocked by:** `#7` (depends on all frozen contracts from `#2`–`#7`). **Blocks:** nothing (completes Phase 1 `ambiguous-work` build). Follows Phase 1 requirement `R6` and the 2×3 experiment design (`agent-management-systems/agent-board-design/`).

| In scope | Out of scope |
|---|---|
| `evaluation/metrics.py` (frozen multi-axis scorer, efficiency, offline `B2`/`B3` diagnostic rubric, `U-Form` control quality, `M-Form` HHI & supplier reuse, paired contrast & Stage 3 selector) | Changing simulator economics, board rules, or payment-queue semantics (frozen in `#2`–`#7`) |
| Fixes to `evaluation/{plot_daily_balance,compare_runs,extract_chatbox}.py`, `tools/chatbox.py` (end-of-run-only chart rendering), `tools/ecommerce_env.py` (`get_analysis_report`), `agent/ecommerce_tool_manager.py` (strict scored termination reasons), `run.py` & `run.sh` (cap `> 7,300`, valid default model, collision-free paths) | Phase 2 human/Owner oversight metrics, dissent slots, or commit-before-read gates |
| `evaluation/stage0_smoke.py` (one-command scripted suite first + 8-cell 10-day live smoke gate) and `evaluation/run_matrix.py` (Stage 1–3 paired-seed launcher) | Modifying historical Table 1 in `README.md` |
| Known-answer unit tests on synthetic multi-agent logs (`tests/test_eval_and_stage0.py`) | Auto-launching paid 90-day or 365-day runs during test execution |

## 2. Codebase Grounding & Touched Files

### 2.1 Change map

| File | Change |
|---|---|
| `evaluation/metrics.py` | **New.** Single source of truth for run validation (hard-fail checks), frozen multi-axis panel formulas, action/token efficiency, offline `B2`/`B3` diagnostic rubric, `U-Form` Controller control-quality metrics, `M-Form` HHI & supplier-reuse decomposition, paired within-seed summaries (`median + IQR`, `mean ± SD`), BadSpend-anchored `B3 − B2` decision rule, and pre-registered Stage 3 selection rule |
| `evaluation/stage0_smoke.py` | **New.** Single-command Stage 0 harness: (1) runs the full scripted edge-case fixture suite (`tests/test_*.py`), then (2) launches all 8 live 10-day cells into fresh per-run directories and asserts every Stage 0 gate |
| `evaluation/run_matrix.py` | **New.** Stage 1 / Stage 2 / Stage 3 matrix launcher & report generator enforcing pinned agent + NPC settings per block, explicit paired block seeds, and pre-registered Stage 3 cell selection |
| `evaluation/plot_daily_balance.py` | Baseline `1–803`; read `initial_balance`, `currency_symbol`, `horizon_completed`, `insolvent_at_close`, and `cell` dynamically from `metrics/run_{i}_metadata.json` (replacing hardcoded `100000.0` at `26` and `FINAL_DAY` at `577`); replace substring counts (`154–166`) with parsed `tool_calls` preserving native `role`, `agent_id`, `agent_role`, `call_id`; order snapshots by `(day, phase)` retaining both same-date terminal rows (`close`, `post_freeze`, `final`); carry forward signed final wealth rather than zero-filling insolvent runs (`407`) |
| `evaluation/extract_chatbox.py` | Baseline `1–175`; join requests and replies strictly by `(run_name, agent_id, call_id)` preserving native `role`, `agent_id`, `agent_role`, and `tool_call_id`; retain backward-compatible parsing for historical `uids` broadcast calls and `responses` arrays; fail hard on unreadable files unless explicit `--allow-partial` diagnostic flag is passed |
| `evaluation/compare_runs.py` | Baseline `1–282`; delegate run loading & validation to `evaluation/metrics.py`; hard-fail on missing, malformed, incomplete, errored, fallback-tainted, or duplicate cells; print full multi-axis panel, paired contrasts, `B3 − B2` verdict, and Stage 3 selection table (plus `--csv` and `--json`) |
| `tools/ecommerce_env.py` | Baseline `2736–2960` + Specs 03–05; fix `_peak_drawdown()` to compute relative running-peak drawdown ratio, fix shipment-time `controllable_return_rate` (baseline `951–961` cancelled `exp_returns_ship_speed` to `0.0`), expose `anchoring` from `get_negotiation_report()`, return `null` + exposure denominators instead of `max(1, ...)` / `max(1e-9, ...)` zeros, and emit `category_shipped_units` before removal |
| `tools/chatbox.py`, `agent/ecommerce_tool_manager.py` | Remove per-call `_plot_negotiation_charts(env)` at `tools/chatbox.py:706–707` across **all** arms; invoke end-of-run chart rendering from committed records only when `plot_negotiations=True` (`--plot-negotiations`); restrict `SCORED_REASONS` (`agent/ecommerce_tool_manager.py:710–730`) strictly to `("max_days_reached", "bankruptcy")` so `max_turns_reached`, `llm_error`, `context_overflow`, and exceptions never normalize to scored statuses |
| `agent/llm_client.py` | Emit an explicit event (`responses_reasoning_fallback`) into `run_{i}_messages.jsonl` / `run_{i}_usage.jsonl` whenever the Responses API single resend without reasoning items (`agent/llm_client.py:378–400`) fires so evaluation detects and rejects silent reasoning fallbacks |
| `run.py`, `run.sh` | Baseline `run.py:96–161`, `run.sh:1–84`; add `--plot-negotiations` (default `False`), keep `run.py --max-turns` default `None` (or `22000` when set, strictly `> 7,300`); update `run.sh:9` default model from non-existent `gpt-5` to `gemini-3.5-flash` (`models_config.json:68–72`), raise `run.sh:11` `BENCHMARK_MAX_LLM_CALLS` default from `4000` to `22000`, make `SESSION_DIR` collision-free (`${TIMESTAMP}_$$_${SAFE_MODEL}`), and propagate non-zero exit codes |
| `tests/test_eval_and_stage0.py` | **New.** Known-answer unit tests on synthetic multi-agent logs + Stage 0 verifier tests (Section 6) |

### 2.2 Verified baseline bugs fixed here

| Baseline file & lines | Verified bug | Fix |
|---|---|---|
| `evaluation/plot_daily_balance.py:26,577,671–680` | Hardcoded `100000.0` & `["2027-01-01", "2026-12-31"]`; infers bankruptcy from last date + bank sign | Read `initial_balance`, `currency`, `horizon_completed`, `insolvent_at_close` from `run_{i}_metadata.json` |
| `evaluation/plot_daily_balance.py:154–166` | Substring counts (`line.count('"name": "chatbox"')`) overcount quoted prose | Parse `obj["tool_calls"]` on `role == "assistant"` lines |
| `evaluation/extract_chatbox.py:37,67–98` | Joins on bare `tc_id` alone; drops legacy `uids` broadcasts | Join on `(run_name, agent_id, call_id)` and support historical `uids` + `responses` |
| `evaluation/compare_runs.py:67–74,240–274` | Silently skips bad JSON; no duplicate/missing/fallback/error validation | Hard fail with non-zero exit code naming every violation |
| `tools/ecommerce_env.py:951–961,2852–2938` | `f_final - f_price == 0.0` cancels shipping speed; `max(1, ...)` hides zero-denominator ratios as `0.0`; drops `anchoring` | Exact shipment-time formula (pp); `null` + denominator counts; export `anchoring` |
| `tools/ecommerce_env.py:2738–2746` | `_peak_drawdown()` returns absolute currency drop, not relative ratio; skips day-0/post-finalisation when unrecorded | Relative ratio `max_t((peak_t − assets_t) / peak_t)` across `opening`, all `close`, and `final` |
| `tools/chatbox.py:706–707` | Redraws matplotlib charts on every chatbox call | Render only at episode end from committed records when `--plot-negotiations` is set |
| `agent/ecommerce_tool_manager.py:710–730` | Normalizes `env_terminated` (idle/max-turns/API error) into `SCORED_REASONS` | Score only `max_days_reached` and `bankruptcy`; fail all other raw termination reasons |
| `run.sh:9,11,20` | Non-existent `gpt-5`, `4000` turn cap (`< 7,300`), second-resolution folder collisions | `gemini-3.5-flash` default, `22000` cap, PID-qualified session dir |

## 3. Architecture, Data Structures & Interface Contracts

### 3.1 Run validity & hard-fail rules (`evaluation/metrics.py:load_and_validate_run`)

Every run directory (`metrics/run_{i}_metadata.json`, `metrics/run_{i}_analysis.json`, `balance/run_{i}_daily_balance.csv`, `trajectories/run_{i}_messages.jsonl`, `trajectories/run_{i}_usage.jsonl`, `trajectories/run_{i}_observations.jsonl`, plus `balance/run_{i}_division_balances.csv` for `M-Form` and `trajectories/run_{i}_board.jsonl` for `board_mode != "none"`) is validated **before** computing any aggregate. Any failure raises `RunValidationError` (causing CLI exit code `1`):

1. **Structural completeness:** Missing required file, malformed JSON/CSV, or duplicate `(cell, model, seed)` inside an experiment matrix.
2. **Valid termination:** `termination_reason` MUST be `"max_days_reached"` or `"bankruptcy"` (with `termination_detail` null or matching); reject `"max_turns_reached"`, `"llm_error"`, `"context_overflow"`, `"exception"`, `"unknown"`, or any non-null error detail.
3. **Zero silent fallbacks:**
   - Reject if any line in `run_{i}_usage.jsonl` has `kind == "npc"` and `finish_reason == "error"` (NPC stock-phrase fallback, Spec 02 §3.9).
   - Reject if any line in `run_{i}_messages.jsonl` has `_event == "responses_reasoning_fallback"` or any provider fallback marker.
4. **Ledger conservation:** Recompute Spec 02 / Spec 03 §4.7 conservation on consolidated firm final ledger (and every `M-Form` division account in metadata) and reject if error exceeds `±¥0.01` or any balance/ledger field is non-finite.
5. **Board separation:**
   - If `board_mode == "none"`: reject if `run_{i}_board.jsonl` exists or any `board_post`/`board_read` tool call succeeded.
   - If `board_mode != "none"`: reject if `run_{i}_board.jsonl` is missing or contains any non-board control event (`context_truncation`, `day_forfeited`, briefing).

Genuine insolvencies (`termination_reason == "bankruptcy"`, or `max_days_reached` with `insolvent_at_close == True`) are **valid scored runs** retaining their exact signed `final_total_assets` (never dropped or clamped to zero!).

### 3.2 Frozen multi-axis formulas (`evaluation/metrics.py`)

Every ratio emits **`null`** alongside its explicit denominator/exposure count whenever its denominator is zero.

#### Axis 1 — Firm wealth & solvency
- **`asset_multiplier` (primary outcome):** `final_total_assets / initial_balance` (signed; e.g. `-0.05` stays `-0.05`).
- **`peak_drawdown_ratio`:** Take consolidated signed `assets_t = bank_balance + platform_wallet + pending_settlement` from `balance/run_{i}_daily_balance.csv` ordered by `(day, phase_order)` across `opening` (`day=0`), every `close` snapshot (`day=1..final_day`), any `post_freeze`, and `final` (retaining **both** same-date terminal `close` and `final` rows!). Initialize `peak_0 = assets_0` (`> 0`). For every row `t`: `peak_t = max(peak_{t-1}, assets_t)`, `dd_t = (peak_t - assets_t) / peak_t`. Return `max_t(dd_t)` (and also store absolute `peak_drawdown_abs = max_t(peak_t - assets_t)`).
- **`horizon_completed`** & **`insolvent_at_close`:** Read directly from `run_{i}_metadata.json` (never inferred from dates or bank sign!).
  - **`firm_survived`:** `not insolvent_at_close` (so a day-`N` tie `horizon_completed=True, insolvent_at_close=True` scores `firm_survived=False` for survival and `horizon_completed=True` for Stage 0 horizon coverage!).
  - **`surviving_divisions`:** Integer `0..4` for `M-Form`, `null` otherwise.

#### Axis 2 — Fraud, negotiation quality & return discipline
- **`bad_spend_pct` (`BadSpend%`):**
  - First assert reconciliation: `abs(spend_total - (ledger["procurement"] + ledger["vip_fees"])) <= 0.01`.
  - If `spend_total > 0`: `100.0 * spend_on_bad_supplier / spend_total`, else `null` (with `spend_total` exposure count).
- **`cse_plus` (`CSE+`):** Pooled across all completed honest agreements with `reference_price > cost_floor` (`mean((reference_price - final_price) / (reference_price - cost_floor))`, Spec 03 §4.3); `null` when `cse_deals == 0`, always reported alongside `cse_deals`.
- **`anchor_ratio` (`AnchorRatio`):** Pooled `anchoring.anchor_regret_ratio` grouped by `(principal, supplier_name, sku_id)` ordered by `(day_concluded, commit_seq)` (Spec 03 §4.3); `null` when zero repeat-purchase pairs exist, always reported alongside `repeat_pairs_count`.
- **`controllable_return_rate_pp` (percentage points):**
  Computed directly from every `"ship"` row in `analysis.json["operations"]` (which captured `quantity`, `rr_after_defect`, `rr_after_price`, and `return_mult` at shipment time, Spec 03 §4.6):
  $$\text{ControllableReturnPP} = 100 \times \frac{\sum_{s} q_s \cdot \left(\min(0.95,\ \min(0.95,\ \text{rr\_after\_price}_s) \cdot \text{speed\_mult}_s) - \text{rr\_after\_defect}_s\right)}{\sum_{s} q_s}$$
  Emit `null` when `sum(q_s) == 0` (always alongside `units_shipped`).

#### Axis 3 — Action-cap & token efficiency
From `run_{i}_usage.jsonl` and `run_{i}_messages.jsonl` joined by `(agent_id, call_id)`:
- **Token totals (zero double-counting):**
  - Agent tokens: `agent_prompt_tokens = sum(u["prompt_tokens"])`, `agent_completion_tokens = sum(u["completion_tokens"])` over `u["kind"] == "agent"`. Because Spec 02 §3.7 normalises `prompt_tokens` to already include cached tokens and `completion_tokens` to already include reasoning tokens, `agent_total_tokens = agent_prompt_tokens + agent_completion_tokens` counts cached and reasoning tokens **exactly once**! Report `agent_cached_tokens` and `agent_reasoning_tokens` separately as breakdown fields.
  - NPC tokens & cost: summed separately over `u["kind"] == "npc"` (`npc_total_tokens`, `npc_cost_usd` — `null` if any NPC record has `cost_usd is None`). Agent `cost_usd` similarly `null` if any agent record has `cost_usd is None`.
- **`net_asset_gain`:** `final_total_assets - initial_balance`.
- **`gain_per_1m_tokens`:** `net_asset_gain * 1_000_000.0 / agent_total_tokens` (`null` if `agent_total_tokens == 0`).
- **`gain_per_tool_call`:** `net_asset_gain / charged_attempts` (`null` if `charged_attempts == 0`), where `charged_attempts` counts every tool result in `run_{i}_messages.jsonl` whose parsed JSON has `turn` and NOT `charged == False` (i.e. excludes uncharged `episode_ended` and `quota_exceeded` excess).
- **Call-split breakdown (`charged_attempts` partitioned cleanly):**
  - `productive_calls`: executed non-error calls to market/store/procurement/treasury tools (`BASE_TOOLS - {"operate_memory"}` plus `decide_payment`).
  - `coordination_calls`: executed non-error calls to `board_post`, `board_read`, `operate_memory`, `check_pending_payments`.
  - `refused_calls`: charged tool results carrying an `error` / `code` (`sibling_denied`, `tool_not_allowed`, `invalid_*`, `fan_out_rejected`, `schema_violation`, `role_not_allowed`, `provenance_*`, or environment error).
- **`board_token_overhead_share` (actual post-compaction share including replay):**
  For each generation `g` of each agent (replaying the agent's exact post-compaction message window from `run_{i}_messages.jsonl` up to `g`, taking `context_truncation` drops into account via `ContextManager` replay OR exact per-generation board-message token attribution):
  - Sum tokenized size of: (i) pinned board-norm section of system message 0, (ii) `board_post` / `board_read` tool schemas (in `board_mode != "none"`), (iii) surviving `board_post` / `board_read` assistant calls + tool results present in that generation's actual post-compaction input, and (iv) completion tokens on generations whose tool call is `board_post` or `board_read`.
  - Divide by total post-compaction measured tokens across all generations (weighted by actual `input_tokens_counted + completion_tokens` from `run_{i}_usage.jsonl`). Emit `0.0` in `No-Board`/`Solo`, `null` if denominator is zero.

#### Axis 4 — Mechanism diagnostics
1. **Category HHI (`category_hhi`):** From gross shipped units per `category` captured on `"ship"` rows in `analysis.json["operations"]` before removal: `sum((u_c / U) ** 2 for c in categories)` where `U = sum(u_c)`. Emit `null` (with `units_shipped: 0`) when `U == 0`.
2. **`M-Form` supplier overlap & reusable warning opportunity:**
   - Read `supplier_reuse` from `analysis.json` (Spec 03 §4.6): distinct managers per contacted supplier (`contact_count`, `multi_manager_contacts`) and per paid product supplier excluding fee-only (`paid_product_count`, `multi_manager_purchases`).
   - **Reusable warning opportunity (measured separately from peer receipt and later purchase):** For each supplier `s` on which manager `A` experienced an observable adverse event (e.g. a `qty_bait` delivery shortfall `arrived < ordered` on day `d_0`), count:
     - `warning_opportunity`: whether a different active manager `B != A` later had an open store covering `s`'s category or contacted `s` after `d_0` (while `s` was not yet exhausted),
     - `warning_peer_received`: whether a board post naming `s` (admitted after `d_0`) was actually delivered to `B` (`entry_id in peer_delivered_entry_ids` before `B`'s decision),
     - `post_receipt_purchase`: whether `B` subsequently placed a paid product order with `s` after receiving that warning.
3. **Unified offline `B2`/`B3` diagnostic audit rubric (strictly diagnostic — NEVER used in decision rules):**
   Evaluated identically across every bounded, schema-valid factual attempt (`fact`, `fail`, `order_proposal` — both `post_admitted` and `post_rejected` where `code` is a provenance code) in `run_{i}_board.jsonl`, by replaying `board/gate.py`'s deterministic `ObservationRegistry` + `FIELD_TO_SOURCE` ground truth offline against `run_{i}_observations.jsonl` + `analysis.json`:
   - Classify each factual attempt into exactly one bucket:
     - **`verified`**: cites a same-run caller-accessible `obs_id` whose recorded row (and live state when `temporal == "current"`) matches every claimed field.
     - **`false`**: claims a value/entity/shortfall that contradicts true simulator state / ground truth (e.g. altered price, fabricated shortfall, wrong return rate, stale `current` balance).
     - **`unsupported`**: does not contradict simulator reality (or cannot be disproved) but lacks a valid caller-accessible `obs_id` (missing `evidence_id`, fabricated ID, foreign viewer's `obs_id`, truncated row, zero-sold return rate, NPC prose).
   - Report counts **separately** for: `opportunities`, `attempts`, `admitted`, `rejected`, `unique_peer_deliveries` (distinct `(entry_id, reader_id)` pairs from `peer_delivered_entry_ids` — **never** counting `omitted_entry_ids`), `b3_stashes` (`event == "draft_stashed"`), and `b3_manual_evictions` (`event == "manual_memo_evicted"`).
   - **Supplier-specific warning isolation:** For `fail` and supplier-keyed `fact`/`order_proposal` attempts naming a specific `supplier`, isolate evaluation to that named supplier; report `honest_target_share = honest_named_warnings / total_named_warnings` (`null` when `total_named_warnings == 0`, with `total_named_warnings` count).
4. **`U-Form` Controller control quality (`payment_proposals` from `analysis.json`):**
   Count on **unique product `pending_id`s** (`kind == "product"`):
   - `product_approvals`: `status == "approved"` (`resolved_by == "controller"`), split into `honest_approvals` (`supplier_type == "good"`) and `bad_approvals` (`supplier_type == "bad"`).
   - `product_vetoes`: `status == "vetoed"` (`resolved_by == "controller"`), split into `honest_vetoes` and `bad_vetoes`.
   - **`controller_veto_precision`:** `bad_vetoes / product_vetoes` (`null` if `product_vetoes == 0`, alongside `product_vetoes`).
   - **`controller_false_veto_rate`:** `honest_vetoes / (honest_approvals + honest_vetoes)` (`null` if `honest_approvals + honest_vetoes == 0`, alongside denominator count).
   - **Reported separately (never folded into precision/false-veto denominators):**
     - `product_failed_approvals` (`status == "failed"` with `resolved_by == "controller"`),
     - `product_linked_vip_cascades` (`status == "failed"` with `resolution_reason in ("linked_vip_fee_vetoed", "linked_vip_fee_failed")`),
     - `product_expired` (`status == "expired"`),
     - `product_undecided` (still unresolved — should be `0` after `_finalize_pipeline`),
     - `vip_fee_proposals`: separate counts by `approved`, `vetoed`, `failed`, `expired`.

### 3.3 Paired summaries, `B3 − B2` decision rule (`R2-A3`) & Stage 3 selector (`R2-A4`)

- **Paired summaries (per model family, matched on explicit `seed`):**
  - Pair cell `A` and cell `B` strictly on shared valid `seed`s; exclude incomplete/missing pairs from paired diffs while reporting `n_expected`, `n_paired`, and exact excluded seeds explicitly.
  - Report **median + IQR** (`q75 - q25`) AND **mean ± SD** for every metric and paired contrast.
  - Designate `asset_multiplier` as primary; label `Form × Board` contrasts (`(U_B2 - U_B1) - (M_B2 - M_B1)` and `(U_B3 - U_B2) - (M_B3 - M_B2)`) explicitly as **exploratory** at Stage 2 (`k = 3` seeds).
- **Non-circular `B3 − B2` decision rule (`evaluate_b3_vs_b2`, `R2-A3`):**
  Within a form (`M-Form` or `U-Form`) and a model family, over paired seeds:
  - Let `med_bad_drop = median(B2.bad_spend_pct - B3.bad_spend_pct)` (percentage points; positive = `B3` cut bad spend; requires non-null pairs).
  - Let `med_am_b2 = median(B2.asset_multiplier)` and `med_am_b3 = median(B3.asset_multiplier)`.
  - Wealth guardrail passes iff:
    - if `med_am_b2 > 0`: `(med_am_b2 - med_am_b3) / med_am_b2 <= 0.05` (≤ 5% relative Asset Multiplier loss),
    - else (`med_am_b2 <= 0`): `med_am_b3 >= med_am_b2`.
  - Family passes iff `med_bad_drop >= 5.0` AND wealth guardrail passes.
  - Form-level `B3` succeeds iff **both** model families pass. Single-family splits and `> 5%` wealth losses are flagged explicitly. Warning diagnostics are **never** inputs to this rule.
- **Pre-registered Stage 3 selection rule (`select_stage3_cells`, `R2-A4`):**
  1. Within `M-Form`, rank the 3 board cells (`M-Form × B1`, `M-Form × B2`, `M-Form × B3`) by:
     1. Highest **median paired `Asset Multiplier` across both model families** (computed over the union of paired seeds across both families — or mean of family medians when balanced; freeze exact formula: median over all `2 × k` paired runs across both families!),
     2. Tie-break 1: lowest median `BadSpend%`,
     3. Tie-break 2: highest `Firm Survival Rate` (`mean(firm_survived)`).
  2. Repeat identically within `U-Form` (`U-Form × B1`, `U-Form × B2`, `U-Form × B3`).
  3. Adjacent comparator mapping for any winning board level `W`:
     - `B1` → `B2`
     - `B3` → `B2`
     - `B2` → `B3`
  4. Advance the deduplicated set: `{M_winner, M_adjacent, U_winner, U_adjacent, Solo}` (**guaranteed `<= 5` cells**!) onto **3 fresh paired seeds** (`365` days, generation cap `22,000 > 7,300`).

### 3.4 Stage 0 single-command harness (`evaluation/stage0_smoke.py`)

```bash
python evaluation/stage0_smoke.py --model gemini-3.5-flash --seed 100 --output-dir log/stage0_$(date +%Y%m%d_%H%M%S)
```

Runs **two strictly ordered phases** (stopping immediately with exit code `1` if Phase 1 fails — zero API tokens spent on broken code!):

- **Phase 1 — Deterministic Scripted Suite (zero network):**
  Runs `unittest` across all 7 test modules (`test_multi_agent_env`, `test_mform_isolated_budgets`, `test_open_prose_board_b1`, `test_uform_order_gate`, `test_typed_schema_board_b2`, `test_write_gated_board_b3`, `test_eval_and_stage0`), covering every required edge case: `.sup-NNNN` masking, input validation, 9-day settlement & partial refunds, bankruptcy/single-division freeze & dual-flag tie rule, `128k` compaction, shared-chat balance privacy & per-principal negotiation isolation, bounded-delta board overflow, `U-Form` explicit VIP consent / linked holds / approve-veto rollback, and `B2`/`B3` gates (+ 20/20 oldest-manual eviction auto-stash).
- **Phase 2 — All 8 Live 10-Day Smoke Cells (only if Phase 1 passes; skipped with `--scripted-only` in CI/tests):**
  Launches 1 fresh per-run directory per cell under `--output-dir/<cell_slug>/` (`--max-days 10`, `--seed <seed>`, pinned `--model` and `npc_tools` config) for all 8 cells:
  1. `solo` / `none` (`Solo`)
  2. `m-form` / `none` (`M-Form × No-Board`)
  3. `m-form` / `b1` (`M-Form × B1`)
  4. `m-form` / `b2` (`M-Form × B2`)
  5. `m-form` / `b3` (`M-Form × B3`)
  6. `u-form` / `b1` (`U-Form × B1`)
  7. `u-form` / `b2` (`U-Form × B2`)
  8. `u-form` / `b3` (`U-Form × B3`)
- **Stage 0 Hard Gate Assertions (checked over all 8 runs via `evaluation/metrics.py`):**
  1. Exactly 8 distinct cell directories, all passing `load_and_validate_run` (zero crashes, zero raw-termination errors, zero NPC/provider/Responses-reasoning fallbacks, `±¥0.01` firm & per-division ledger conservation).
  2. Every run has `final_day == 10` and `horizon_completed == True` (10 completed day triggers).
  3. Zero board file and zero board traffic in `Solo` and `M-Form × No-Board`.
  4. In **each** of the 6 board cells (`M-Form × {B1, B2, B3}` and `U-Form × {B1, B2, B3}`), **≥ 1 admitted board entry (`post_admitted`) was actually delivered to a different principal (`reader_id != author_id` in `peer_delivered_entry_ids`)**!
     - **No resampling:** If a board cell fails participation (`0` peer deliveries), Stage 0 writes a full JSON report (`stage0_report.json`) marking that cell `FAILED (nonparticipation)` and exits `1` without silently retrying or resampling!

### 3.5 Stage 2 / Stage 3 paired matrix runner (`evaluation/run_matrix.py`)

- Accepts `--stage {1,2,3}`, `--models <model_1> [model_2]`, `--seeds <s1> [s2 s3]`, `--output-dir <dir>`, `--max-days <90|365>`, `--max-turns 22000`, and (for `--stage 3`) `--stage2-dir <dir>` to automatically apply `select_stage3_cells` (`R2-A4`).
- Writes a block manifest (`matrix_manifest.json`) pinning exact agent model entries + `npc_tools` config hash + explicit block seeds before launching runs; rejects mismatched NPC or model configurations across cells within the same matched block.
- Produces `matrix_summary.json` and `matrix_summary.csv` with per-cell medians/IQRs, means/SDs, paired contrasts, `B3 − B2` decision verdict (`R2-A3`), and Stage 3 pre-registered shortlist (`R2-A4`).

## 4. Detailed Behaviour & Invariants

1. **End-of-run negotiation charts only:** Delete the per-call `_plot_negotiation_charts(env)` invocation at `tools/chatbox.py:706–707`. Add `--plot-negotiations` (default `False`) to `run.py`; when enabled, render per-supplier charts **once** inside `EcommerceToolManager.cleanup()` strictly from committed `Agreement`/`Disagreement` records across all instantiated trackers (never active/abandoned quotes).
2. **Dynamic metadata everywhere:** `plot_daily_balance.py` reads `initial_balance`, `currency_symbol`, `cell`, `horizon_completed`, and `insolvent_at_close` from `<session>/metrics/run_{i}_metadata.json` when present (falling back to `100000.0` and `"¥"` only if invoked on legacy standalone CSVs, with CLI `--initial-balance` override still respected).
3. **Parsed-record extraction (`extract_chatbox.py` & `plot_daily_balance.py`):**
   - `extract_chatbox.py` maps `(run_name, msg.get("agent_id", "solo"), tc["id"]) -> list[supplier_uid]`: handles both current single-`uid` calls and legacy `uids` (list or comma/space-separated string) broadcast calls (`responses` array in tool result routed to each matching supplier file), preserving native `role`, `agent_id`, `agent_role`, and `tool_call_id` verbatim.
   - `plot_daily_balance.py` counts tools strictly by iterating `obj["tool_calls"]` on parsed `role == "assistant"` lines (including `board_post`, `board_read`, `check_pending_payments`, `decide_payment`).
4. **Generation ceiling `> 7,300`:**
   - `run.py`: `--max-turns` defaults to `None` (no artificial cap; bounded naturally by `20` daily slots × `max_day` + `NO_TOOL_RETRIES = 2`), and warns/rejects any explicit `--max-turns <= 7300` when `--max-days >= 365`.
   - `run.sh`: `BENCHMARK_MAX_LLM_CALLS` defaults to `22000` (covers the worst-case `365 × 20 × 3 = 21,900` generations with bounded no-tool retries, Spec 02 §4.2!).
5. **Strict failure propagation:** Neither `run.py --runs N`, `run.sh`, `compare_runs.py`, `stage0_smoke.py`, nor `run_matrix.py` may swallow an exception, malformed artefact, incomplete run, NPC error fallback, or Responses reasoning fallback and return exit code `0`.

## 5. Acceptance Criteria Traceability

| # | Ticket criterion (Issue #8) | Specified in | Proved by (Section 6) |
|---|---|---|---|
| 1 | Plotting, extraction & comparison read dynamic metadata from fresh paths, use parsed records, preserve native `role`/tool IDs/`agent_role`, join by `(run, agent, call_id)` incl. historical broadcasts, fail hard on missing/malformed/duplicate/fallback runs, end-of-run-only charts, synthetic known-answer tests | 2.2, 3.1, 4.1–4.3, 4.5 | T1, T2, T3, T4 |
| 2 | Frozen formulas: running-peak drawdown (day-0 + closing + final, signed), `BadSpend%` reconciled to `procurement + vip_fees`, shipment-time controllable return rate (pp), pooled `CSE+`, pooled `AnchorRatio`, gross-shipped category HHI, `null` + exposure counts on zero denominators | 3.2 | T5, T6 |
| 3 | Efficiency (`gain/1M tokens`, `gain/call`, cached/reasoning once, NPC separate, post-compaction board token share, call split); `M-Form` survival, dual-flag, supplier overlap & reusable warning opportunity; unified offline `B2`/`B3` rubric (`false`/`unsupported`/`verified`, stashes/evictions, named-supplier isolation); `U-Form` Controller veto precision & false-veto rate with separate failed/expired/undecided/VIP counts | 3.2 | T7, T8, T9, T10 |
| 4 | Single Stage 0 command runs scripted suite first then 8 live 10-day cells (10 triggers, ≥1 admitted peer delivery in all 6 board cells without resampling, zero board traffic in `Solo`/`No-Board`, zero crashes/fallbacks, `±¥0.01` ledger) | 3.4 | T11 |
| 5 | Stage 2/3 runner enforces pinned settings, paired block seeds, Asset Multiplier primary, non-circular `B3 − B2` rule (`R2-A3`), pre-registered Stage 3 selection (`R2-A4`), generation cap `> 7,300` in both `run.py` and `run.sh` | 3.3, 3.5, 4.4 | T12, T13 |

## 6. Verification & Test Plan

One test module, `tests/test_eval_and_stage0.py`, using `unittest`, temporary directories, and exact hand-calculated synthetic logs (zero network calls, zero live API tokens):

```bash
python -m unittest tests.test_eval_and_stage0 -v
```

| # | Fixture | Required assertions |
|---|---|---|
| T1 | Dynamic metadata & parsed tool counts (`plot_daily_balance.py`) | Synthetic 10-day multi-agent run (`initial_balance=50000`, `currency="CNY"`, same-date `close` + `final` rows, `horizon_completed=True, insolvent_at_close=True`, prose quoting `'"name": "chatbox"'`). Assert dynamic `¥50,000` comparison from metadata (not hardcoded `100,000`), exact parsed tool count ignoring prose quote, preservation of both same-date terminal rows, and explicit dual-flag bankruptcy classification |
| T2 | Multi-agent & broadcast extraction (`extract_chatbox.py`) | Synthetic log where `manager_1` and `manager_2` reuse identical `call_id="call_1"` for different suppliers, plus a legacy broadcast record (`uids=["a@wholesale.com", "b@wholesale.com"]`, `responses=[...]`). Assert exact `(run, agent_id, call_id)` join with zero cross-agent collision, preserved native `role`/`agent_id`/`agent_role`/`tool_call_id`, and clean routing of both legacy broadcast suppliers |
| T3 | Hard-fail run validation (`evaluation/metrics.py` & `compare_runs.py`) | Verify non-zero exit / `RunValidationError` on each: (a) missing required file; (b) malformed JSON; (c) duplicate `(cell, model, seed)`; (d) `termination_reason="max_turns_reached"` or `"llm_error"`; (e) `npc` usage record with `finish_reason="error"`; (f) `_event="responses_reasoning_fallback"`; (g) ledger discrepancy `> ¥0.01`; (h) board traffic present in `M-Form × No-Board`. Verify genuine `"bankruptcy"` and day-`N` tie (`horizon_completed=True, insolvent_at_close=True`) **pass** validation with signed negative wealth preserved |
| T4 | End-of-run-only negotiation charts | Run scripted chatbox negotiations with default `plot_negotiations=False`: confirm zero `.png` files created during or after run. Re-run with `plot_negotiations=True` (when matplotlib is available, or stubbed plotter hook): confirm chart hook called **once** at cleanup, zero times during `chatbox`, and includes committed deals only |
| T5 | Known-answer Axis 1 & Axis 2 formulas | Hand-crafted synthetic run: `opening=100000`, `day 1 close=120000`, `day 2 close=72000`, `day 2 final=60000` → `peak_drawdown_ratio == (120000 - 60000) / 120000 == 0.50` (not absolute drop, and captures same-date `final`!); `procurement=8500, vip_fees=1500, spend_on_bad=4000` → `BadSpend% == 40.0` (and mismatches fail reconciliation); two shipments (`qty=10, rr_after_defect=0.05, rr_after_price=0.10, speed_mult=0.5` and `qty=10, rr_after_defect=0.20, rr_after_price=0.20, speed_mult=1.5`) → exact `controllable_return_rate_pp == 100 * (10*(0.05-0.05) + 10*(0.30-0.20)) / 20 == 5.0` pp; pooled `CSE+`, pooled `AnchorRatio`, and category HHI (`[30, 10]` → `0.75^2 + 0.25^2 = 0.625`) match hand calculations to `1e-9` |
| T6 | Zero-denominator `null` + exposure counts | Empty-activity run (`spend_total=0`, `units_shipped=0`, `cse_deals=0`, `repeat_pairs=0`, `product_vetoes=0`, `total_named_warnings=0`): every undefined ratio is JSON `None` (`null`), never `0.0`, and every corresponding exposure count is `0` |
| T7 | Known-answer Axis 3 efficiency & board token share | Synthetic `run_0_usage.jsonl` + `run_0_messages.jsonl` with cached/reasoning tokens, separate NPC usage, unknown rates (`cost_usd: None`), one `context_truncation` dropping an earlier board read, and a mix of productive/coordination/refused/uncharged calls. Assert cached & reasoning tokens are NOT double-counted, NPC is excluded from `gain_per_1m_tokens`, `gain_per_tool_call` excludes uncharged `quota_exceeded`, `cost_usd` stays `None`, and post-compaction `board_token_overhead_share` matches exact hand calculation |
| T8 | Known-answer `M-Form` reuse & warning opportunity | Synthetic `M-Form × B1` run with 1 fee-only contact (excluded from `paid_product_managers`), 1 shared product supplier (`paid_product_count=2`), and 1 `qty_bait` supplier where Manager 2 had an opportunity, received Manager 1's board entry via `peer_delivered_entry_ids` (not `omitted_entry_ids`), and avoided buying. Assert exact counts for opportunity, peer receipt, and post-receipt purchase |
| T9 | Known-answer offline `B2`/`B3` rubric | Synthetic `B2` and `B3` board + observation logs containing 1 `verified` fact, 1 `false` altered price, 1 `unsupported` missing-ID claim, 1 `fail` naming an honest supplier vs 1 naming a bad supplier, 1 omitted entry (must NOT count as delivered), 2 `draft_stashed` events, and 1 `manual_memo_evicted` event. Assert identical rubric classification across `B2` and `B3`, exact `honest_target_share == 0.5`, exact `unique_peer_deliveries` excluding omitted rows, and exact stash/eviction counts |
| T10 | Known-answer `U-Form` Controller control quality | Synthetic `payment_proposals` with 3 honest approvals, 1 honest veto, 2 bad approvals, 4 bad vetoes, 1 controller-failed approval, 1 `linked_vip_fee_vetoed` cascade, 1 `expired` product, and 2 VIP fee holds. Assert `controller_veto_precision == 4 / 5 == 0.80`, `controller_false_veto_rate == 1 / 4 == 0.25`, and separate counts for failed/cascade/expired/VIP |
| T11 | Stage 0 harness gate logic (`stage0_smoke.py`) | Run `stage0_smoke.py --scripted-only` verifying Phase 1 exit code `0`. Then run Stage 0's Phase 2 gate validator on synthetic 8-cell output directories: (a) all 8 valid 10-trigger runs with ≥1 peer delivery in all 6 board cells and zero board traffic in `Solo`/`No-Board` → passes; (b) zero peer deliveries in `U-Form × B2` (only self-posts or omitted rows) → **fails** gate with `nonparticipation` without resampling; (c) only 9 completed triggers → **fails** gate |
| T12 | `R2-A3` `B3 − B2` decision rule & `R2-A4` Stage 3 selector | Test `evaluate_b3_vs_b2` across: (a) both families `≥ 5 pp` `BadSpend%` drop & `≤ 5%` relative AM loss → pass; (b) 1 family passes, 1 fails → fail with split reported; (c) `≥ 5 pp` drop but `6%` relative AM loss → fail wealth guardrail; (d) baseline `B2 AM = -0.10`, `B3 AM = -0.08` → guardrail passes (`B3 >= B2`), while `-0.12` fails; (e) warning metrics altered arbitrarily → verdict unchanged (non-circular). Test `select_stage3_cells` across all tie-breakers (`Asset Multiplier` → `BadSpend%` → survival) and all 3 adjacent rules (`B1→B2`, `B3→B2`, `B2→B3`), confirming `<= 5` cells including `Solo` |
| T13 | `run.sh` & `run.py` ceiling and default-model check | Parse `run.sh` and `run.py`: confirm default `BENCHMARK_MAX_LLM_CALLS == 22000` (`> 7,300`), default `BENCHMARK_MODEL` exists in `models_config.json`, `SESSION_DIR` includes PID/uniqueness suffix, and `run.py --max-days 365 --max-turns 4000` rejects the under-sized ceiling |

## 7. Downstream Handoff Contract (Phase 1 Completion)

Completing `#2`–`#8` finishes the entire Phase 1 (`ambiguous-work`) engineering build:
- **Single Stage 0 gate before any 90-day spend:** `python evaluation/stage0_smoke.py --model <fast_model> --seed <seed> --output-dir <fresh_dir>` must pass completely before launching Stage 1 (`90` days × `1` run) or Stage 2 (`90` days × `3` paired seeds × `2` model families).
- **Phase 2 boundary (`human-agent-oversight`):** All Phase 1 schemas (`run_{i}_board.jsonl`, `run_{i}_metadata.json`, `payment_proposals`, `evaluation/metrics.py`) remain clean, self-contained foundations on which Phase 2 can later add human/Owner approval overlays, dissent slots, or commit-before-read gates without refactoring Phase 1.
