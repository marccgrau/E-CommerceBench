# Spec 17: Finish the day early (`finish_day`)

Implementation specification for [Issue #17](https://github.com/marccgrau/E-CommerceBench/issues/17), `Let an agent finish its own day early (finish_day)`, in `marccgrau/E-CommerceBench`. Line references point to `main` at `f1a0666`, where Specs 02 to 08 are implemented.

## 1. Scope & Dependencies

**Goal.** Give every agent one free tool that ends its own day. An agent with nothing useful left to do then costs one short reply instead of up to 19 filler calls.

**Why.** An agent can now stop early only by staying silent for three replies. In the live 10-day Solo run, 57 of 255 replies had no tool call, and the day was never forfeited. From day 3 on, the agent wrote each day that its work was done. The reminder sent it back to work, and it made 63 more calls, 48 of them memory notes or balance, store and warehouse checks.

**Blocked by:** `#8` (merged). **Blocks:** the next live Stage 0 run.

| In scope | Out of scope |
|---|---|
| `finish_day` for every role in all eight cells | More than one action per reply |
| Prompt and reminder text that mention it | Changing `DAILY_ACTION_CAP = 20` or the turn order |
| `finished_days` per run, and an error when runs with and without the tool are compared | Skipping several days, ending the day for others, or waking an agent that has finished |

## 2. Touched Files

| File | Change |
|---|---|
| `tools/finish_day.py` | **New.** The tool (Section 3.1) |
| `tools/__init__.py` | Import it after `TraceReturnSources`, above `BASE_TOOLS` (line 21), so that Solo and M-Form get it |
| `tools/ecommerce_env.py:30` | Add `"finish_day"` to `_TEAM_TOOLS`, so that every U-Form role gets it |
| `agent/ecommerce_tool_manager.py:382` | Drop the caller's slots after a successful call (Section 3.2) |
| `agent/coordinator.py:9` | One sentence in `NUDGE` (Section 3.3) |
| `agent/prompts.py:60–61` | Clock and call rules (Section 3.3) |
| `evaluation/metrics.py:217, 300, 329` | `finished_days` and the comparison guard (Section 3.4) |
| `README.md:458–460, 577`, `docs/model_providers.md:113` | Say that an agent can finish early, and that there are 18 base tools |
| `tests/` | Section 6 |

The loop in `run_episode` does not change. It already skips an agent whose `slots_left` is 0.

This spec replaces three statements in earlier specs, whose files stay as they are: the clock line of the prompt in Spec 02, the count of 17 base tools in Specs 02 and 03, and the rule in Spec 02 §4.2 that silence is the only way to give up calls.

## 3. Interfaces

### 3.1 The tool

```python
from .base_ecommerce_tool import EcommerceBaseTool, register_tool


@register_tool("finish_day")
class FinishDay(EcommerceBaseTool):
    """The dispatcher drops the caller's slots. Nothing in the environment changes."""

    @staticmethod
    def invoke(env, **kwargs):
        return {"day_finished": True, "charged": False}

    @staticmethod
    def get_info():
        return {
            "type": "function",
            "function": {
                "name": "finish_day",
                "description": (
                    "End your own day now. This is free: it uses no call. Your unused calls "
                    "expire. Other agents can keep working, and you act again after the next "
                    "START OF DAY message. Anything they post or request until then waits for you."
                ),
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        }
```

Tool counts after the change:

| Role | Before | After |
|---|---|---|
| Solo, M-Form without a board | 17 | 18 |
| M-Form with a board | 19 | 20 |
| Store Operator | 14 | 15 |
| Procurement Buyer | 7 | 8 |
| Treasury & Risk Controller | 8 | 9 |

### 3.2 Dispatch

In `EcommerceToolManager.dispatch`, directly after `tool.invoke`:

```python
            if name == "finish_day":
                agent.slots_left = 0
```

The result is `{"turn": {..., "slots_left": 0}, "day_finished": true, "charged": false, "current_time": ...}`. There is no new log event, because the tool result in `run_{i}_messages.jsonl` already records the agent, day and round.

### 3.3 Prompt text

In `agent/prompts.py`, replace the clock line and add a line after the one about `calls_today`:

```text
- The clock stands still while you work. The day ends once every agent has used up its calls or finished. No agent can end the day for another.
- Each day you have calls_today calls. [unchanged]
- You do not have to use every call. When nothing useful is left to do, call `finish_day`. It is free and ends only your own day. Unused calls expire.
```

In `NUDGE`, add after the first two sentences: `If you are done for today, call finish_day.`

All cells share this text, so the change does not favour one organisation.

### 3.4 Evaluation

- `_efficiency` returns `finished_days`: the number of `finish_day` results that were not refused. It counts agent-days, so a team can reach four per day.
- `score_run` adds `"finish_day": "finish_day" in first["allowed_tools"]` to `settings`. The existing check in `evaluation/metrics.py` then reports `runs disagree on settings` when runs from before and after this change are mixed. This is needed because one such run exists: the live Solo cell of 2026-12-22.

## 4. Behaviour & Invariants

1. **Only the caller stops.** Other agents keep their calls, order and rounds. Unused calls expire and never pass to anyone else.
2. **Free, but not an extra action.** A successful call is not charged. `_efficiency` therefore leaves it out of `charged_attempts`, the call split and `gain_per_tool_call`.
3. **The checks in `dispatch` keep their order.** As a second call in a reply, `finish_day` is refused with `sibling_denied` and costs a slot. Calls after a successful `finish_day` get the uncharged `quota_exceeded`. Arguments give `invalid_argument`, which costs a slot.
4. **Final for the day.** A finished agent gets no turn until the next briefing. Board posts wait for its next `board_read`.
5. **U-Form.** If the Controller finishes before the Buyer proposes, the hold waits until the next day. On the last day it expires like any other open hold (Spec 05 §4.3). The agents decide how to handle this, and the system does not step in.
6. **Silence is unchanged.** Three replies without a call still log `day_forfeited`, which stays separate from `finished_days`.
7. **`wait_for_next_day` stays forbidden**, because it moved the clock for everyone (Spec 02).
8. **Custom job files** that list `allowed_tools` must name `finish_day` to offer it. Files that omit the list get it automatically.

## 5. Acceptance Criteria Traceability

| # | Criterion (Issue #17) | Specified in | Proved by |
|---|---|---|---|
| 1 | No arguments, every role, ends only the caller's day, changes nothing else | 3.1, 3.2, 4.1 | T1, T2, T4, T5 |
| 2 | Not charged, and follows the one-action rule | 3.2, 4.2, 4.3 | T1, T3, T6 |
| 3 | Prompt and reminder mention it, and silence still forfeits | 3.3, 4.6 | T8 |
| 4 | `finished_days`, and an error for mixed runs | 3.4 | T5, T6, T7 |
| 5 | Offline tests, full suite passes | 6 | All |

## 6. Test Plan

Extend the existing test files. No test needs the network.

| # | File | Test |
|---|---|---|
| T1 | `test_multi_agent_env.py` | Two agents, two days. A makes one call and then finishes, B uses all ten. A needs 4 replies and B 20. The order is `abab` + 8 × `b`, then `baba` + 8 × `b`. Both finishes show `charged: false` and `slots_left: 0`, and there is no `day_forfeited` |
| T2 | `test_multi_agent_env.py` | `finish_day` leaves the balance, clock, day count and `env.rng` unchanged |
| T3 | `test_multi_agent_env.py` | Reply 1 is `[check_balance, finish_day]`: the second call is `sibling_denied` and charged. Reply 2 is `[finish_day, open_store]`: the day ends, and `open_store` is an uncharged `quota_exceeded` |
| T4 | `test_multi_agent_env.py` | Add `"finish_day": {}` to the arguments in `test_all_schemas`, which also covers null and unknown fields |
| T5 | `test_eval_and_stage0.py` | Solo, M-Form × B1 and U-Form × B1 for three days, where every agent only finishes. Each agent needs three replies. The run is valid, with `finished_days` = 3 × agents and `charged_attempts` = 0 |
| T6 | `test_eval_and_stage0.py` | In `test_tokens_and_calls`, add one successful and one refused, uncharged `finish_day`. `finished_days` is 1 and all other values stay the same |
| T7 | `test_eval_and_stage0.py` | Two runs that differ only in whether `allowed_tools` has `finish_day` fail with `runs disagree on settings` |
| T8 | `test_multi_agent_env.py` | The system message and `NUDGE` contain `finish_day`. `test_silence_and_usage` still passes unchanged |

Three existing checks need new values: the tool counts in `test_mform_isolated_budgets.py:297` (18) and `test_open_prose_board_b1.py:63, 94` (20), and `allowed_tools` in the metadata of the synthetic `Log` in `test_eval_and_stage0.py`.

## 7. Handoff

- Results from before and after this change are not comparable. The live Solo cell of 2026-12-22 must be run again before it can stand beside the other seven cells.
- No live run is part of this ticket. How often agents finish early, and how much that saves, is only known after the next one.
- `charged_attempts` can now differ between cells. Report it with `finished_days` when comparing organisations, because a cell can gain by acting less as well as by acting better.
