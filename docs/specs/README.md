# E-Commerce Bench Phase 1 Implementation Specifications

Sequential, code-grounded implementation specifications for GitHub Issues [`#2`–`#8`](https://github.com/marccgrau/E-CommerceBench/issues) on `marccgrau/E-CommerceBench` (baseline `main` @ `b84678071c424fc94713b0a9e1ae86c519bd74c7`), implementing the Phase 1 (`ambiguous-work`) 2×3 factorial design (from `agent-management-systems/agent-board-design/ecommerce-bench-requirements.md` and `agent-management-systems/agent-board-design/ambiguous-work/experiment-design.md`) in the benchmark's native **CNY (`¥`)** currency and marketplace. *(Issue [`#1`](https://github.com/marccgrau/E-CommerceBench/issues/1) — USD/US locale conversion — was cancelled as unnecessary complexity; its non-currency integrity fixes are folded into `#2`.)*

## Dependency DAG & Specification Index

Execute strictly in dependency order (`#2 → #3 → #4 → #5 → #6 → #7 → #8 → #17 → #23 → #24`):

| # | GitHub Issue | Spec | Blocked by | Key frozen modules & contracts |
|---|---|---|---|---|
| 2 | [#2](https://github.com/marccgrau/E-CommerceBench/issues/2) | [02-multi-agent-env.md](02-multi-agent-env.md) | None | `agent/coordinator.py`, `tools/validation.py`, `agent/observations.py` (`obs_000001`), fail-closed `128k` `ContextManager`, pure `build_request`/`send`, per-agent configs & `SupplierLLM`, block seeds, tool ACLs, `BASE_TOOLS`, masked `suppliers.csv` (SHA-256 verified), `idle_penalty=1000.0`, ledger conservation (`tests/test_multi_agent_env.py`) |
| 3 | [#3](https://github.com/marccgrau/E-CommerceBench/issues/3) | [03-mform-isolated-budgets.md](03-mform-isolated-budgets.md) | `#2` | `Account`, `M_FORM_IDS`, `account_for` vs `can_manage`, per-principal `kernel_managers`, shared-chat balance privacy, idle split, single-division freeze, dual-flag tie rule (`horizon_completed` & `insolvent_at_close`), `balance/run_{i}_division_balances.csv`, `operations` & `supplier_reuse` (`tests/test_mform_isolated_budgets.py`) |
| 4 | [#4](https://github.com/marccgrau/E-CommerceBench/issues/4) | [04-open-prose-board-b1.md](04-open-prose-board-b1.md) | `#3` | `board/store.py` (`BoardStore`, `BoardEntry`, `BOARD_READ_ENVELOPE_CHARS = 32_768`), `tools/board_post.py`, `tools/board_read.py`, `BOARD_TOOLS`, two-phase cursor commit, `trajectories/run_{i}_board.jsonl`, `M-Form × B1` (`tests/test_open_prose_board_b1.py`) |
| 5 | [#5](https://github.com/marccgrau/E-CommerceBench/issues/5) | [05-uform-order-gate.md](05-uform-order-gate.md) | `#4` | `tools/payment_queue.py` (`PaymentQueue`, `PendingPayment`, linked VIP holds, terminal expiry), `tools/check_pending_payments.py`, `tools/decide_payment.py`, `UFORM_PAYMENT_TOOLS`, structured `chatbox(..., pay_vip_fee=True)` across all arms, `U_FORM_ROSTER`, `U_FORM_ROLE_TOOLS`, `pending_terms` & `receipt` observations (`tests/test_uform_order_gate.py`) |
| 6 | [#6](https://github.com/marccgrau/E-CommerceBench/issues/6) | [06-typed-schema-board-b2.md](06-typed-schema-board-b2.md) | `#5` | `board/schema.py` (closed 5-type schema: `fact`, `fail`, Operator-only `restock_request`, `order_proposal`, enum-only `decision`; frozen `FIELD_TO_SOURCE` contract shared verbatim with `B3`), `M-Form × B2`, `U-Form × B2` (`tests/test_typed_schema_board_b2.py`) |
| 7 | [#7](https://github.com/marccgrau/E-CommerceBench/issues/7) | [07-write-gated-board-b3.md](07-write-gated-board-b3.md) | `#6` | `board/gate.py` (`verify_b3_provenance`, `stash_rejected_draft`), protected `"latest_rejected_draft"` private-memory slot with 20/20 oldest-manual eviction & title-collision protection, `M-Form × B3`, `U-Form × B3` (`tests/test_write_gated_board_b3.py`) |
| 8 | [#8](https://github.com/marccgrau/E-CommerceBench/issues/8) | [08-eval-and-stage0-smoke.md](08-eval-and-stage0-smoke.md) | `#7` | `evaluation/metrics.py` (frozen multi-axis formulas, offline `B2`/`B3` diagnostic rubric, `R2-A3` `B3 − B2` decision rule, `R2-A4` Stage 3 selector), `evaluation/stage0_smoke.py`, `evaluation/run_matrix.py`, upgraded `plot_daily_balance.py` / `compare_runs.py` / `extract_chatbox.py`, `run.sh` `22000` cap (`tests/test_eval_and_stage0.py`) |
| 17 | [#17](https://github.com/marccgrau/E-CommerceBench/issues/17) | [17-finish-day.md](17-finish-day.md) | `#8` | `tools/finish_day.py`: ends only the caller's day, uncharged, in every role; `finished_days`; runs with and without it cannot be compared (`tests/test_multi_agent_env.py`, `tests/test_eval_and_stage0.py`) |
| 23 | [#23](https://github.com/marccgrau/E-CommerceBench/issues/23) | [23-flat-team.md](23-flat-team.md) | `#17` | `--org-form flat`: four equal agents share one account, warehouse and up to four stores, open board only; `BOARD_CELLS`; `stage0_smoke.py --cells` (`tests/test_flat_team.py`) |
| 24 | [#24](https://github.com/marccgrau/E-CommerceBench/issues/24) | [24-head-office.md](24-head-office.md) | `#23` | Today's `m-form` becomes `holding`; the new `m-form` adds a head office with `move_cash` and `move_slot`, open board only (`tests/test_head_office.py`) |

Specs 03 to 08 and 17 were written before `#24`. What they call M-Form is called Holding from `#24` on.

## Execution Gate

Run the full deterministic scripted suite before spending any live API tokens, then run Stage 0 across all live 10-day cells (`--cells flat_b1` runs only the named ones):

```bash
python evaluation/stage0_smoke.py --model gemini-3.5-flash --seed 100 --output-dir log/stage0_smoke
```
