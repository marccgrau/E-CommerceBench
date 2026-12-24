# Spec 24: M-Form with a head office (`m-form`)

Implementation specification for [Issue #24](https://github.com/marccgrau/E-CommerceBench/issues/24), `M-Form with a head office that moves cash and store slots`, in `marccgrau/E-CommerceBench`. Line references point to `main` at `40be6d7`. Apply [Spec 23](23-flat-team.md) first.

## 1. Scope & Dependencies

**Goal.** Add a fifth agent, the head office, to the four divisions. It sees how every division is doing and can move cash and store slots between them. It does not run stores.

**Why.** A head office that allocates resources and monitors divisions is what defines an M-Form. Today's `m-form` has none, so it is a holding. It is renamed, and the name M-Form goes to the new form. In the 365-day run of today's M-Form with the open board (seed 20260122), one division grew from ¥25,000 to ¥101,900 while the other three fell from ¥75,000 to ¥45,000 together, and nobody could step in.

| Comparison | Question |
|---|---|
| M-Form vs Holding | What does a head office add? |
| M-Form vs U-Form | Divisions or functions? |

**Blocked by:** `#23`.

| In scope | Out of scope |
|---|---|
| Rename today's `m-form` to `holding` everywhere users see it | Renaming the constants `M_FORM_*`, the test files or Specs 03 to 08 |
| `--org-form m-form --board-mode b1` with five agents | The new M-Form without a board, or with `b2` or `b3` |
| `move_cash` and `move_slot` | The head office closing stores, buying, pricing, or reviving a division |
| Diagnostics of what the head office did | Loans, interest or budgets with rules (an exploratory idea in `#26`) |

## 2. Touched Files

| File | Change |
|---|---|
| `tools/ecommerce_env.py:23, 80, 208–214, 370–382, 412–445, 633–640, 1836, 2633–2645, 2759, 2811–2817, 3100` | Form names, the head office's empty account, slots, the two moves, idle fee, insolvency (Sections 3.1 to 3.4) |
| `tools/move_cash.py`, `tools/move_slot.py`, `tools/__init__.py:28` | **New** tools, registered below `BASE_TOOLS` as `HEAD_OFFICE_TOOLS` |
| `agent/prompts.py:78–165` | Role texts (Section 3.6) |
| `agent/ecommerce_agent.py:32, 104–200, 251–256` | Roster of five, form names, board check |
| `agent/ecommerce_tool_manager.py:117, 251, 299–345, 556` | Briefings (Section 3.5), division file, `surviving_divisions` |
| `agent/observations.py:94`, `run.py:127` | A briefing without `deliveries`, the help text of `--board-mode` |
| `evaluation/metrics.py:25–33, 128, 156, 373, 631, 713–721` | Names, old runs, ledger, diagnostics, contrasts (Section 3.7) |
| `README.md:447–560`, `docs/specs/README.md` | New names, the head office, and which old name means what |
| `tests/test_head_office.py` | **New.** Section 6. Add it to `SUITE` in `evaluation/stage0_smoke.py:39` |

## 3. Interfaces

### 3.1 Names

Commit the rename on its own, before the feature.

| | Before | After |
|---|---|---|
| Four divisions, no head office | `m-form`, `M-Form × …` | `holding`, `Holding × …` |
| Four divisions and a head office | – | `m-form`, `M-Form × B1` |

```python
HEAD_OFFICE = "head_office"
DIVISIONAL = ("holding", "m-form")  # each manager has an account of its own
```

A property `env.divisional` replaces the checks for `"m-form"`. `M_FORM_IDS` still lists the four managers of either form.

**Old runs.** In their files, `m-form` means the holding. `load_and_validate_run` relabels them, so that they are never taken for the new form:

```python
        if run.meta["org_form"] == "m-form" and HEAD_OFFICE not in run.meta["accounts"]:
            # Written before the head office existed. What was called M-Form then is a holding.
            run.meta.update(org_form="holding", cell=run.meta["cell"].replace("M-Form", "Holding"))
```

### 3.2 Agents and accounts

| Agent | Role | Tools | Opens with |
|---|---|---|---|
| `head_office` | `head_office` | `move_cash`, `move_slot`, `board_post`, `board_read`, `operate_memory`, `finish_day` | Nothing |
| `manager_1` to `manager_4` | `store_manager` | `BASE_TOOLS \| BOARD_TOOLS` (20) | ¥25,000 and one slot each |

The order above is the canonical one. The firm keeps 20 calls a day, so each of the five agents has four. The first mover still rotates daily.

The divisions start exactly as in the holding. Anything that differs later comes from the head office, or from having four calls instead of five.

The head office holds no cash and no slots. It has an `Account` only because every agent needs one, and that account stays empty. `Account` gets `slots`, which is 1 for every manager in both forms and 0 for the head office. `store_limit` returns `self.account.slots` in the divisional forms.

### 3.3 The two tools

Both take `from_account` and `to_account`, each one of the four managers' IDs. `move_cash` also takes `amount` (¥).

```python
    def move_cash(self, source, target, amount):
        a, b = self.accounts[source], self.accounts[target]
        if error := self._move_error(a, b):
            return {"success": False, "error": error}
        if amount <= 0:
            return {"success": False, "error": "The amount must be more than 0."}
        moved = min(amount, a.bank_balance)
        if amount - moved > 0.005 or moved <= 0:  # what is shown is rounded, as in withdraw
            return {"success": False, "error": f"{source} has ¥{a.bank_balance:.2f} in its bank."}
        for account, sign, entry in ((a, -1, "transfer_out"), (b, 1, "transfer_in")):
            account.bank_balance += sign * moved
            account._ledger[entry] = account._ledger.get(entry, 0.0) + moved
            self.record_operation(
                "transfer", account=account, by_caller=True, ledger={entry: moved}
            )
```

- `_move_error` refuses equal accounts for both tools. For `move_cash` it refuses a division that has shut down on either side. For `move_slot` it refuses one only as receiver, so the slot of a failed division can be used again.
- `move_slot` moves exactly one slot. It is refused if the giver has none. It records one operation of kind `slot` per side, with `change` −1 or 1.
- Both take effect at once, cost one call and return the new bank balances or slots of both sides.
- Only the bank can be moved, not the wallet or the escrow.
- `record_operation` gets `by_caller=False`. When it is true, the entry keeps the given account but names the calling agent and the current action day.

**Slots and open stores.** Moving a slot never closes a store. A division with more open stores than slots keeps them until its manager closes one, and it cannot open another. Such a store still counts toward the firm's limit of four open stores. If all four are open, the receiver has to wait until one closes. If another division has no store open, the receiver can open one at once, and that division has to wait. The result of `move_slot` says when the giver has more open stores than slots. The head office decides on resources, and the managers decide on operations.

In the M-Form, `open_store` explains the refusal: `Your division has {slots} store slots and {open} open stores.` The note in `market_search` names the number of slots as well. The holding keeps both of its texts.

### 3.4 End of day

- **Idle fee:** split among the active divisions. The head office pays none of it.
- **Shutdown:** a division freezes after ten negative closes, as today. Money from the head office can prevent that, because the count restarts after a close that is not negative.
- **End of the run:** `insolvent_at_close` is true when all four divisions are frozen, and the head office does not matter for it.

### 3.5 Briefings

The head office gets `day`, `of_days`, `date`, `calls_today`, the public `news` (`env.news_feed`, not the news of single divisions) and, like every agent with a board, `board` with `unread_posts` and `total_posts`, plus:

```json
"divisions": {
  "manager_1": {
    "bank_balance": 18706.61, "platform_wallet": 0.0, "pending_settlement": 420.0,
    "stock_at_cost": 1250.0, "on_order_at_cost": 600.0, "result_to_date": -873.39,
    "result_last_30_days": -310.2,
    "store_slots": 1, "open_stores": ["beauty"], "negative_days": 0
  },
  "manager_4": {"shut_down_on_day": 212, "store_slots": 1}
}
```

- `result_to_date` is the division's total minus its opening cash minus what the head office moved in, net. Moves therefore never look like profit or loss. `result_last_30_days` is its change over the last 30 closes, or since the opening. Both come from `balance_history`.
- Goods count as cost once they are paid. `stock_at_cost` (units in the warehouse and on the shelves × average purchase price) and `on_order_at_cost` (paid, not yet arrived) show how much of a loss is goods. `on_order_at_cost` is what was paid, so it does not reveal a short delivery before it arrives.
- There is no `yesterday`, `deliveries` or `balance_reminder`.

A manager's briefing is the one of the holding, plus `store_slots` and `head_office_moves`: yesterday's moves on its own account, such as `[{"cash": -5000.0}, {"slots": 1}]`. The list is read from `operations`, so it needs no new state.

### 3.6 Prompt text

Holding managers keep their text. New texts:

```text
Managers of the M-Form
You are {agent_id}, one of four Store Managers. Run your division from sourcing through shipping and returns. You can have as many stores open as your division has store slots, and you start with one. Only one store of each type can be open across the firm. Closing a store frees its type. You still handle its outstanding orders.
Your division starts with ¥{division_balance:,.2f}. Its wallet, inventory and 20 memos are only yours. The firm also has a head office (head_office), which can move cash into and out of your bank and can move store slots. START OF DAY shows your slots and what it moved yesterday. If you have more open stores than slots, close one. You have four calls per day. Unused calls expire.
{board}
[idle fee and shutdown as in the holding]

Head office
You are head_office, the head office of a firm with four divisions. Each division is run by one Store Manager (manager_1 to manager_4). You decide where the firm's cash and store slots go. The managers run the stores, and you cannot open, close, stock or price a store or talk to suppliers.
`move_cash` moves money from the bank of one division to that of another. `move_slot` moves one of the firm's four store slots from one division to another. You hold no money and no slots yourself. A division keeps its open stores until its manager closes them.
START OF DAY shows how every division is doing. Goods count as a cost in its result as soon as they are paid: `stock_at_cost` is what it has in stock, `on_order_at_cost` is paid but has not arrived yet. A division needs cash for goods, shipping and running costs. Starting on day 8, if the firm has no open stores, active divisions split one ¥{idle_penalty} daily fee. If a division's bank balance is negative at {unpaid_limit} closes in a row, it shuts down for good and its stock is lost. The run ends if all four shut down. The account figures in the business description are those of a division.
You have four calls per day. Unused calls expire. Your 20 memos are private.
{board}
```

- The board text of the managers is that of the holding. The head office gets "You share an open-prose team board with the four managers." and the same norms.
- In `_B1_NORMS`, `your 5 calls per day` becomes `your daily calls`, because it is no longer five for everyone.
- `m-form` with a board mode other than `b1` raises an error before a log folder is created.

### 3.7 Evaluation

- `CELLS`: the four old M-Form cells become `Holding × …`, and `("m-form", "b1"): "M-Form × B1"` is new. `FORMS` becomes `("holding", "u-form")`, so the board experiment still has its eight cells.
- `_unbalanced`: `transfer_in` is income. For the firm, `transfer_in` equals `transfer_out`, which `_books` checks to the cent.
- `surviving_divisions` counts divisions only, so it stays between 0 and 4.
- New for M-Form runs: `cash_moves`, `cash_moved` (¥) and `slot_moves`. Without them, a head office that never acted looks like one that did not help.
- `_contrasts` gets M-Form minus Holding and U-Form minus M-Form, all with `b1`.

## 4. Behaviour & Invariants

1. **Money is only moved.** A move leaves the firm's total unchanged, and each account's ledger still adds up to its balance.
2. **There are always four slots**, held by the four divisions together.
3. **Only the head office can move anything.** The managers do not have the tools, and a call gets `tool_not_allowed`.
4. **Managers keep their autonomy.** The head office cannot see quotes, prices or memos, and it cannot trigger an operation.
5. **Moves are visible.** The giver and the receiver see them in their next briefing. The head office can explain them on the board but does not have to.
6. **The holding behaves exactly as today's `m-form`**, apart from its name and the changed words in `_B1_NORMS`, which Flat and U-Form share.

## 5. Acceptance Criteria Traceability

| # | Criterion (Issue #24) | Specified in | Proved by |
|---|---|---|---|
| 1 | `holding` replaces the old name, and old runs load as Holding | 3.1 | T1, T2 |
| 2 | Five agents, four calls each, divisions start as in the holding | 3.2, 3.6 | T3 |
| 3 | `move_cash` and its refusals, books balanced to the cent | 3.3, 4.1 | T4, T5 |
| 4 | `move_slot`, four slots in total, no store is closed | 3.3, 4.2 | T6, T7 |
| 5 | Daily report for the head office, notice for the managers | 3.5 | T8 |
| 6 | Idle fee, shutdown and end of the run ignore the head office | 3.4 | T9 |
| 7 | Validated, scored, compared and resumable | 3.7 | T10, T11 |

## 6. Test Plan

No test needs the network. T3 to T9 go into `tests/test_head_office.py`.

| # | Test |
|---|---|
| T1 | After the rename commit, the full suite passes with only names changed in the tests |
| T2 | `test_eval_and_stage0.py`: an old log with `m-form` and four accounts loads as `Holding × B1`. A new five-account log stays `M-Form × B1` |
| T3 | A one-day run through `run.main`: five agents in order, four slots each, 20 turns, the right tools per role, ¥0 + 4 × ¥25,000. `none`, `b2` and `b3` raise an error |
| T4 | Cash goes from one division to a second and on to a third. Balances, ledgers and operations match, and the firm's total does not change. Taking the exact displayed balance works |
| T5 | Refused without any change: same account, 0, more than the bank holds, a negative bank, a shut-down division, the head office on either side, and a call by a manager |
| T6 | `manager_1` has an open store and loses its slot. The store stays open and keeps selling. `manager_2`, now with two slots, can open its second store only after `manager_1` has closed. `manager_1` cannot reopen |
| T7 | A division without a slot cannot open a store. The slot of a shut-down division can be moved away but not back. The slots always add up to four |
| T8 | The report matches hand-computed values before and after a move, and `result_to_date` does not change through the move. Both managers see it the next day, once |
| T9 | The idle fee is split by four. Money from another division resets the negative days. With four frozen divisions, the run ends as `bankruptcy` |
| T10 | A scripted M-Form run is valid. `cash_moves`, `cash_moved` and `slot_moves` match the script. Both new contrasts appear. `run_matrix.py` still plans eight cells |
| T11 | `test_checkpoint.py`: `holding` instead of `m-form`, plus `("m-form", "b1")` with a move before the stop |

## 7. Handoff

- **The head office first had a reserve of its own.** In the first two 90-day runs with `gpt-6-luna` (seed 20260122) it moved most of the firm's cash there and left it unused, up to ¥92,126. The reserve and the option to keep a slot were removed on 2026-12-24, after these results were known. Say so when reporting the M-Form.
- **Do not update the server's code folder while a run there is open.** A run cannot be resumed after the code has changed.
- Runs of the holding from before this change stay readable. For the structure comparison, all five structures are run again under one version of the code.
- The planned comparison is Solo, Flat, Holding, M-Form and U-Form with the open board, 90 days and five seeds. With `gpt-6-luna` that is about $25. Like the 10-day test of the new cell (roughly $0.10), it needs the owner's yes.
