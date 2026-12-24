# Spec 23: Flat team (`flat`)

Implementation specification for [Issue #23](https://github.com/marccgrau/E-CommerceBench/issues/23), `Flat team: four equal agents with one shared business`, in `marccgrau/E-CommerceBench`. Line references point to `main` at `40be6d7`.

## 1. Scope & Dependencies

**Goal.** Add an organisation without structure: four equal agents share one bank account, one warehouse and up to four stores. Nobody has a role or a boss. They can only agree on the open board.

**Why.** The next experiment keeps the open board (`B1`) fixed and changes only the organisation. The flat team is its missing middle:

| Comparison | Question |
|---|---|
| Flat vs Solo | Do several agents help at all? |
| U-Form vs Flat | Do fixed roles and payment approval help? |

**Blocked by:** nothing. **Blocks:** `#24`, which changes the same lines.

| In scope | Out of scope |
|---|---|
| `--org-form flat --board-mode b1` | `flat` without a board, or with `b2` or `b3` |
| Its name, validation and contrasts in the evaluation | A new launcher for the structure comparison (Section 7) |
| `--cells` for Stage 0, so that one new cell can be tested alone | Any change to what the existing eight cells do |

## 2. Touched Files

| File | Change |
|---|---|
| `tools/ecommerce_env.py:23, 208, 377, 635` | `FLAT_IDS`, the form name, shared control of stores, the store limit message (Section 3.1) |
| `agent/prompts.py` | `FLAT_PROMPT`, `FLAT_ROLE`, `FLAT_BOARD` (Section 3.2) |
| `agent/ecommerce_agent.py:32, 104–140, 251–256` | Roster, prompt and the board check. The boolean `m_form` no longer covers all forms |
| `agent/ecommerce_tool_manager.py:251` | `"flat": FLAT_BOARD` in `board_tokens` |
| `run.py:127` | The help text of `--board-mode` |
| `evaluation/metrics.py:25, 631, 713` | The new cell, `BOARD_CELLS` and one contrast (Section 3.3) |
| `evaluation/run_matrix.py:62, 66, 93` | `BOARD_CELLS` instead of `CELLS` |
| `evaluation/stage0_smoke.py` | `--cells`, and the new test module in `SUITE` (Section 3.3) |
| `README.md:447–560`, `docs/specs/README.md` | Describe the flat team and `--cells` |
| `tests/test_flat_team.py` | **New.** Section 6 |

## 3. Interfaces

### 3.1 The firm

```python
FLAT_IDS = ("agent_1", "agent_2", "agent_3", "agent_4")  # every one has the role "generalist"
```

Most of the simulator already does the right thing, because every form except M-Form uses the single account `firm`. Two lines change:

```python
    def can_manage(self, store):
        return self.org_form in ("solo", "flat") or store.owner == self.actor
```

```python
        # open_store: an agent that may hold every store of the firm gets the firm's own message
        if self.store_limit < self.max_stores and mine >= self.store_limit:
```

`store.owner` still records who opened a store. It gives no rights here.

Every agent gets `BASE_TOOLS | BOARD_TOOLS` (20 tools) and five calls a day.

### 3.2 Prompt text

`FLAT_PROMPT` fills `_BUSINESS` like `U_FORM_PROMPT`, with two differences: `payment` is `_AUTOMATIC_PAYMENT`, and `stores` is `The firm can open up to 4 online stores, each a different store type (e.g. Beauty, Fashion, Appliance & Digital)`.

```text
FLAT_ROLE
You are {agent_id}, one of four equal members of this firm (agent_1 to agent_4). There are no fixed roles and there is no boss. Each of you can open, run and close any of the firm's stores, buy from suppliers and use the firm's money. Agree on the board who does what. You have five calls per day. Unused calls expire. Your 20 memos are private.
The firm shares one ¥{opening:,.2f} bank account and one warehouse; {unpaid_limit} consecutive negative closing bank days end the run for the whole firm.
{board}

FLAT_BOARD["b1"], followed by the unchanged _B1_NORMS
You share an open-prose team board (`board_post`, `board_read`). Supplier conversations, VIP membership and supplier availability are also shared, but you can act only on your own quotes.
```

`flat` with any other board mode raises `Flat requires board_mode='b1'.` before a log folder is created.

### 3.3 Evaluation

- `CELLS` gets `("flat", "b1"): "Flat × B1"`.
- `BOARD_CELLS` lists the eight cells of the board experiment: Solo and every cell whose form is in `FORMS`. Stages 1 to 3 of `run_matrix.py` use it, so their plan and the count of expected runs stay as they are.
- `_contrasts` gets `("u-form", "b1")` minus `("flat", "b1")`. The contrast with Solo follows from the existing loop.
- `stage0_smoke.py --cells flat_b1` runs and judges only the named cells. Names are the folder names (`{form}_{mode}`), and an unknown name is an error. Without the option, Stage 0 covers every entry of `CELLS`. The report lists the cells it covered.

## 4. Behaviour & Invariants

1. **Everything of the firm is common.** Any agent can stock, price, ship from, close or reopen any store. A bulk `ship_orders` ships for all stores.
2. **The firm has at most four open stores**, no matter who opened them, and one of each type.
3. **Quotes stay personal.** A negotiation belongs to the agent that started it, as in M-Form. Two agents can therefore buy the same product twice. That is a real cost of having no structure, so the simulator does not prevent it.
4. **Payments are immediate**, as in Solo. There is no payment queue.
5. **Same information for all.** Each agent gets its own briefing with the same content: news, yesterday's totals of the firm, deliveries and the balance reminder.
6. **One fate.** Ten consecutive negative closes end the run for everyone. `surviving_divisions` is `null`, and there is no division file.
7. **The existing eight cells keep their prompts, tools and rules.**

## 5. Acceptance Criteria Traceability

| # | Criterion (Issue #23) | Specified in | Proved by |
|---|---|---|---|
| 1 | Four equal agents, 20 tools, five calls each, one account | 3.1, 3.2 | T1 |
| 2 | Any agent can run any store, with at most four open | 3.1, 4.1, 4.2 | T2, T3 |
| 3 | Shared money, stock and briefing, personal quotes, joint bankruptcy | 4.3 to 4.6 | T4, T5, T6 |
| 4 | Only with the open board | 3.2 | T7 |
| 5 | Validated, scored and compared; the board experiment keeps its eight cells; `--cells` | 3.3 | T8, T9 |
| 6 | Runs can be stopped and resumed | – | T10 |

## 6. Test Plan

No test needs the network. T1 to T7 go into `tests/test_flat_team.py`, on the existing fixtures.

| # | Test |
|---|---|
| T1 | A one-day run through `run.main`. The metadata shows `Flat × B1`, five slots per agent and the account `firm` for all four. Each system prompt names its agent once and has no text about divisions, roles or a controller |
| T2 | `agent_1` opens a store. `agent_2` stocks and prices it, `agent_3` ships all orders, `agent_4` closes it. The ledger balances after every step |
| T3 | Four stores opened by two agents. The fifth is refused with `Maximum 4 stores allowed.`, for every agent |
| T4 | A purchase by `agent_1` lowers the balance that `agent_2` sees, and its delivery is in the next briefing of all four |
| T5 | `agent_2` cannot accept a quote that `agent_1` negotiated. Both can buy the same product, which is charged twice |
| T6 | Ten negative closes end the run for all agents with `bankruptcy` |
| T7 | `none`, `b2` and `b3` raise an error, and no folder is created |
| T8 | `test_eval_and_stage0.py`: a scripted flat run is valid and scored. Flat minus Solo and U-Form minus Flat appear once both cells exist. `run_matrix.py` still plans eight cells per seed |
| T9 | `test_eval_and_stage0.py`: `--cells flat_b1` launches one run, passes without the other cells and refuses an unknown name |
| T10 | `test_checkpoint.py`: add `("flat", "b1"): FLAT_IDS` to `ROSTERS` |

Existing tests that loop over `CELLS` and expect eight entries switch to `BOARD_CELLS` or cover the new cell.

## 7. Handoff

- **One known difference from Solo.** Solo's prompt, which comes from the original benchmark, contains two pieces of advice that no team prompt has: avoid churn, and spread over up to four stores. The flat team follows the other teams. Mention this when reporting Flat vs Solo.
- **The idle fee is known in every setup.** The original prompt does not mention the ¥1,000 fee for a day without an open store. Solo, Flat and U-Form read about it under Costs, Holding and M-Form in their role text.
- No live run is part of this ticket. A 10-day test of this cell alone costs roughly $0.10 with `gpt-6-luna` and needs the owner's yes.
- `run_matrix.py` does not launch the structure comparison. Its runs are started one by one with `run.py` and compared with `compare_runs.py`, which takes any set of run folders.
