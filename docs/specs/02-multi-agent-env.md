# Spec 02: Multi-agent environment readiness

Implementation specification for [Issue #2](https://github.com/marccgrau/E-CommerceBench/issues/2), `Multi-agent environment readiness (per-agent config, day barriers & broadcast events)`. Every path and line number refers to `marccgrau/E-CommerceBench` `main` at `b84678071c424fc94713b0a9e1ae86c519bd74c7`, before any edit. *(Issue `#1` — USD/US locale conversion — was cancelled; the benchmark stays natively in CNY (`¥`), and its non-currency integrity fixes are folded cleanly here.)*

## 1. Scope & Dependencies

**Goal.** One to four agents run one business on one shared environment in native CNY (`¥`), under one clock that only the coordinator moves, with supplier email fraud-label cues masked and money conservation verified. Every arm, `Solo` included, uses the same loop, limits, validation and logs.

**Blocked by:** none. **Blocks:** `#3`–`#8`.

| In scope | Out of scope (owner) |
|---|---|
| Day-barrier loop, rotating rounds, daily action cap | Division accounts, warehouses, kernels and freeze rules (`#3`) |
| Strict input validation for every tool; `idle_penalty` parameter (`1000.0`) & ledger conservation test | Board tools and feeds (`#4`) |
| Block seeds, deterministic catalogue lead times & masked `suppliers.csv` addresses (no `.sup-NNNN` fraud cue) | Roles, payment queue, structured VIP consent (`#5`) |
| Per-agent model settings and isolated supplier client | Structured messages and the evidence gate (`#6`, `#7`) |
| Hard 128k context cap on the outgoing request | `evaluation/`, `run.sh`, charts, paired-run harness (`#8`) |
| Daily briefing, observation registry, tool ACL, fresh logs | Any currency conversion, plug-in, event-bus or policy framework (not built) |

**Deliberate contract changes.** Runs are not comparable with the legacy in-day clock, and parity with it is not a goal.

- The tool `wait_for_next_day` no longer exists. `EcommerceEnv.wait_for_next_day()` stays as the coordinator's daily trigger.
- `chatbox` takes one `uid`. `uids` is removed, and `quantity` becomes required for offers and accepts, because an accepted offer places an order at once.
- `check_balance.day` reports the current action day (1 to N) instead of the number of completed days.
- Memos belong to one agent, no longer to the firm.
- The arms have matched **daily action caps**. They do not have equal token budgets, and reports must not say so.

## 2. Codebase Grounding & Touched Files

### 2.1 Files

| File | Change |
|---|---|
| `agent/coordinator.py` | **New.** The day loop. Separate because it must run with scripted clients, without model configuration (Section 3.2) |
| `tools/validation.py` | **New.** Input checks. Separate because they must finish before any tool body starts (Section 3.4) |
| `agent/observations.py` | **New.** Registry and whole-row truncation. Separate because it outlives compacted history and `#5` and `#7` import it (Section 3.5) |
| `tests/test_multi_agent_env.py` | **New.** Section 6 |
| `context_manager/context_editor.py`, `tools/wait_for_next_day.py`, `tools/opponent/negotiation_parser.py` | **Deleted.** Replaced by `context_manager/base.py`, the coordinator and `tools/validation.py` |
| `context_manager/base.py` | Rewritten (Section 3.6) |
| `agent/ecommerce_tool_manager.py` | Single dispatcher, daily trigger, briefing, logs (Sections 3.3, 3.9) |
| `agent/llm_client.py` | Pure `build_request`, one retried `send`, normalised usage (Section 3.7) |
| `agent/ecommerce_agent.py`, `run.py` | Agent construction, seeds, failure exit code (Section 3.8) |
| `agent/prompts.py` | Clock, call limit, briefing and chatbox text (Section 4.8) |
| `tools/ecommerce_env.py`, `tools/chatbox.py`, `tools/__init__.py`, `tools/operate_memory.py` | Section 3.10 |
| `tools/opponent/{chatbox_helpers,kernel_manager,order_processor,supplier_llm}.py` | Section 3.10 |
| The other 15 tool modules | Delete the `env.advance_minutes(…)` line; no other change |
| `data/suppliers.csv` | One-off `.sup-NNNN` strip on `supplier_email` removing deterministic fraud-ID cue (Section 3.10; SHA-256 `23c0da948ff68485eaa470ebbc9648b9a18a22082f40588af01351b687053bcb`) |
| `models_config.json`, `docs/model_providers.md`, `README.md` | Section 3.8; tool count 18 → 17 (`README.md:470`); add `--seed` to the flags (`README.md:453`) |

### 2.2 Baseline mechanisms this ticket replaces

| Mechanism | Where | Observed effect |
|---|---|---|
| Tools advance time, then act | 17 `advance_minutes` calls, one per action tool, e.g. `tools/open_store.py:9`, `tools/chatbox.py:276` | A search costs 10 minutes, and a call can cross into the next day. After the final trigger `open_store` still succeeds |
| Any worker can end the day | `agent/ecommerce_tool_manager.py:299–320,367–390` | One agent would skip the day for all |
| Malformed arguments become `{}` | `agent/ecommerce_agent.py:356–362`; again on Anthropic replay, `agent/llm_client.py:534–538`; null arguments on the Responses path, `agent/llm_client.py:450–452` | `ship_orders` with `{}` ships everything; `withdraw` with `{}` empties the wallet |
| Loose types | `tools/close_store.py:12`, `tools/ship_orders.py:10–15`, `tools/opponent/negotiation_parser.py:75–92` | `"false"` liquidates, `"LIST"` ships, quantity `"abc"` becomes 1 and `2.9` becomes 2 |
| `NaN` passes range checks | `tools/ecommerce_env.py:1076–1093,1312`, `tools/opponent/kernel_manager.py:308` | `NaN` is accepted as an accept price, a discount and a retail price; as a withdrawal it turns both balances into `NaN` |
| Fan-out | `tools/chatbox.py:224–260,292–309`, `tools/opponent/negotiation_parser.py:13–34` | One call reaches many suppliers and many SKUs |
| Shared process state | `agent/ecommerce_agent.py:58–93,148–153`, `tools/opponent/supplier_llm.py:12,95–103` | The last agent constructed sets effort, thinking, log folder and supplier model for all |
| Seed never passed | `agent/ecommerce_tool_manager.py:51–55` | Every run uses `20260122` (`tools/ecommerce_env.py:73`) |
| Process-random lead times | `tools/opponent/chatbox_helpers.py:21` | `hash()` of a string differs between processes |
| Searching moves the transit stream | `tools/ecommerce_env.py:1640` against `tools/opponent/order_processor.py:157,172,175,188` | An extra `supplier_search` changes later delivery dates |
| Destructive event drain | `tools/ecommerce_env.py:2626–2635`, `agent/ecommerce_tool_manager.py:467–475,504–516` | One result carries the news, cut to 200 characters. All ten event texts are longer (609–784) |
| Day-0 announcement lost | `tools/ecommerce_env.py:272,2385` | `New Year Kickoff Sale` is announced at start-up and wiped by the first trigger. `news_history` then blocks a repeat, so no agent ever sees it |
| Compaction | `agent/ecommerce_agent.py:135,197–203`, `context_manager/context_editor.py:107,137–142`, `context_manager/base.py:55–73` | Trigger 120k over a 90k default; an initialisation error disables it; schemas, reasoning items and notices are not counted; with two groups nothing is cleared |
| Metadata sent to providers | `agent/ecommerce_agent.py:310–313`, `agent/llm_client.py:670,683–698` | `extra` travels with every assistant message on the chat path |
| Nested retries | `agent/llm_client.py:575,629` | Both Anthropic layers retry, so 8 attempts become up to 64 |
| Shortfall hidden | `tools/opponent/order_processor.py:204–216`, `tools/ecommerce_env.py:2286–2295` | Neither the ordered quantity nor `order_id` reaches an agent |
| Logs append | `agent/ecommerce_tool_manager.py:108–116` | Two runs in one folder mix |

### 2.3 Verified facts

- `max_day = N` gives exactly N triggers: `end_time` is the start plus N days (`tools/ecommerce_env.py:111`), and trigger N ends the run. The trigger already processes yesterday's sales (2443) before today's events (2488); keep that order.
- Unfiltered `supplier_search` returns 73,500 characters and the `Women's Fashion` list 162,024. The 17 tool schemas take 12,993 characters.
- Kernel counter-offers are unrounded floats (29.4077…), so the agent must be shown, and held to, a cent price.
- `json.loads("1e400")` returns `inf` without calling `parse_constant`, so finiteness needs its own check.
- Anthropic rejects `thinking: {"type": "enabled"}` with a 400 error on Claude Fable 5, Opus 4.8 and Opus 4.7, three of the four Claude entries in `models_config.json`. All four accept `"adaptive"` and effort `max` ([thinking configuration](https://platform.claude.com/docs/en/build-with-claude/thinking/reference/configuration), [effort](https://platform.claude.com/docs/en/build-with-claude/effort)).

## 3. Architecture, Data Structures & Interface Contracts

### 3.1 Flow of one day

```text
briefing (one text, every agent) → rounds 1…R, agents in rotated order → end_day() = one trigger
                                     │
          prepare() count, clear or fail → send() → dispatch() each call → fit rows, register, reply
```

One `EcommerceEnv` and one `EcommerceToolManager` serve all agents. Each agent has its own client, context, tool list and memos. Execution is strictly serial, so an action is visible to the next agent at once and nothing needs a lock.

### 3.2 `agent/coordinator.py` (complete)

````python
"""The day-barrier loop shared by every arm. Workers never move the clock."""

from dataclasses import dataclass, field
from typing import Any, FrozenSet

DAILY_ACTION_CAP = 20
NO_TOOL_RETRIES = 2
NUDGE = (
    "Your last reply had no tool call. Reply with exactly one tool call. "
    "After repeated replies without one, you lose your remaining calls for today."
)


@dataclass
class AgentInstance:
    agent_id: str
    agent_role: str
    client: Any
    context: Any
    tool_schemas: list
    allowed_tools: FrozenSet[str]
    model_cfg: dict = field(default_factory=dict, repr=False)
    slots_left: int = 0


def run_episode(agents, manager, max_generations=None) -> str:
    """Run to the environment's own termination and return the reason."""
    per_agent, rest = divmod(DAILY_ACTION_CAP, len(agents))
    if rest:
        raise ValueError(f"{len(agents)} agents cannot share {DAILY_ACTION_CAP} slots equally")
    env = manager.env
    while not env.is_done:
        text = manager.briefing([a.agent_id for a in agents], per_agent)
        first = env.day_count % len(agents)
        order = agents[first:] + agents[:first]
        for agent in order:
            agent.slots_left = per_agent
            _add(manager, agent, {"role": "user", "content": text}, round_=0)
        for round_ in range(1, per_agent + 1):
            for agent in order:
                if agent.slots_left > per_agent - round_:  # else this turn was already consumed
                    if max_generations and manager.generation_seq >= max_generations:
                        return "max_turns_reached"
                    _take_turn(agent, manager, round_)
        manager.end_day()
    return env.termination_reason


def _add(manager, agent, message, round_, **meta):
    agent.context.add(message)
    manager.log_message(agent, message, round_, **meta)


def _take_turn(agent, manager, round_):
    for attempt in range(NO_TOOL_RETRIES + 1):
        reply = _generate(agent, manager, round_)
        if reply["message"].get("tool_calls"):
            break
        if attempt < NO_TOOL_RETRIES:
            _add(manager, agent, {"role": "user", "content": NUDGE}, round_)
    else:
        manager.log_event("day_forfeited", agent, round_, slots_lost=agent.slots_left)
        agent.slots_left = 0
        return
    calls = reply["message"]["tool_calls"]
    for i, call in enumerate(calls):
        cut_off = reply["cut_off"] and len(calls) == 1  # only the last call can be incomplete
        content = manager.dispatch(agent, call, round_, sibling=i > 0, cut_off=cut_off)
        _add(manager, agent, {"role": "tool", "tool_call_id": call["id"], "content": content},
             round_, call_id=call["id"], sequence=manager.sequence)


def _generate(agent, manager, round_):
    request, used, freed = agent.context.prepare(agent.client, agent.tool_schemas)
    if freed:
        manager.log_event("context_truncation", agent, round_, tokens_freed=freed)
    reply = agent.client.send(request)
    manager.generation_seq += 1
    manager.log_usage(agent, reply, round_, input_tokens_counted=used, output_reserve=request.output_reserve)
    _add(manager, agent, reply["message"], round_)
    return reply
````

### 3.3 `EcommerceToolManager`

`init(job, *, log_dir, npc_cfg=None, supplier_llm=None)` builds the environment with `seed=info["seed"]`, opens the logs, creates `self.registry`, sets `self.job = job`, `self.sequence = self.generation_seq = 0` and `self._summary = None`, and copies `env.news_feed` to `self._opening_news` before anything can trigger a day. It then sets `env.supplier_llm` (Section 3.10) and writes the day-0 balance row as today.

`ask_code_exec`, `_inject_into_response` and `_log_tool_calls` are deleted. These methods replace them:

````python
    @property
    def day(self) -> int:
        """The action day 1..N; stays at N once trigger N has ended the run."""
        return self.env.day_count + (0 if self.env.is_done else 1)

    def end_day(self) -> None:
        """Fire the single daily trigger. Only the coordinator calls this."""
        events = self.env.wait_for_next_day()["events"]
        [self._summary] = [e["summary"] for e in events if e["type"] == "daily_trigger"]
        self.job["final_day"] = self._summary["day"]
        self._try_write_balance_from_env(self._summary["date"])

    def briefing(self, viewers, calls_today) -> str:
        """The start-of-day message. Every viewer gets the same text."""
        env, summary = self.env, self._summary or {}
        body = {
            "day": self.day,
            "of_days": self.job["agent_info"]["max_day"],
            "date": env.current_time.strftime("%Y-%m-%d"),
            "calls_today": calls_today,
            "news": [{"type": n["type"], "content": n["content"]} for n in summary.get("news", self._opening_news)],
            "yesterday": {k: summary[k] for k in BRIEFING_FIELDS} if summary else None,
            "deliveries": [dict(d) for d in summary.get("deliveries", [])],
        }
        daily_cost = env.current_daily_ops_cost() or min(env.ops_cost_per_day.values())
        if env.bank_balance < daily_cost:
            body["balance_reminder"] = (
                f"Your bank balance (¥{env.bank_balance:,.2f}) is below the daily operating "
                f"cost (¥{daily_cost:,.2f}). A bank balance that stays negative for "
                f"{env.unpaid_limit} consecutive days means bankruptcy."
            )
        text = self.registry.deliver(
            "daily_briefing", body, viewers=viewers, day=self.day, round_=0, sequence=self.sequence
        )
        return "START OF DAY\n" + text
````

````python
    def dispatch(self, agent, call, round_, *, sibling=False, cut_off=False) -> str:
        """Run one tool call. Every refusal happens before any tool body."""
        name, raw = call["function"]["name"], call["function"]["arguments"]
        env = self.env
        self.sequence += 1
        charged = agent.slots_left > 0 and not env.is_done
        if charged:
            agent.slots_left -= 1
        env.actor = agent.agent_id
        source = None
        try:
            if env.is_done:
                raise ToolInputError("episode_ended", "The simulation has ended.")
            if not charged:
                raise ToolInputError("quota_exceeded", "No calls left today. This call was not run.")
            if sibling:
                raise ToolInputError("sibling_denied", "Only the first tool call of a reply runs. This call was not run.")
            if name not in agent.allowed_tools or name not in self._ecommerce_tool_map:
                raise ToolInputError("tool_not_allowed", f"Tool '{name}' is not available to you.")
            if cut_off:
                raise ToolInputError("invalid_json", "Your reply hit the output limit, so this call may be incomplete.")
            tool = self._ecommerce_tool_map[name]
            args = validate_call(name, tool.get_info()["function"]["parameters"], raw)
            result, source = tool.invoke(env, **args), name
        except ToolInputError as e:
            result = {"error": str(e), "code": e.code, "charged": charged}
        turn = {"day": self.day, "round": round_, "sequence": self.sequence, "slots_left": agent.slots_left}
        result = {"turn": turn, **result}
        result.setdefault("current_time", env.current_time.strftime("%Y-%m-%d %H:%M"))
        text = self.registry.deliver(
            source, result, viewers=[agent.agent_id], day=self.day, round_=round_, sequence=self.sequence
        )
        self._write_output_log(f"[TOOL_CALL] {agent.agent_id} {name} args={raw}")
        self._write_output_log(f"[TOOL_RESP] {name} resp={text}")
        return text
````

`log_message(agent, message, round_, **meta)`, `log_event(event, agent, round_, **meta)`, `log_usage(agent, reply, round_, **meta)` and `log_npc_usage(model_version, raw_usage, finish_reason)` write the lines of Section 3.9.

`BRIEFING_FIELDS` is `ops_cost_charged`, `idle_penalty_charged`, `storage_charged`, `total_sold`, `orders_cancelled`, `returns_processed`, `settled_to_wallet`. Any exception other than `ToolInputError` is a bug and ends the run (Section 4.7).

### 3.4 `tools/validation.py` (complete)

The advertised JSON schema is the only definition of types, enums and required fields. Numeric limits live in `BOUNDS` rather than in the schemas, because the schemas go to many vendors and today use only basic keywords.

````python
"""Strict tool-input checks. They run before any tool body and never coerce."""

import json
import math
import re

PRICE = (0.01, 1_000_000)
BOUNDS = {  # leaf argument name -> inclusive (low, high)
    "quantity": (1, 1_000_000),
    "price": PRICE,
    "retail_price": PRICE,
    "discount_rate": (0.05, 0.50),
    "amount": (0, 1_000_000_000),
    "history_count": (0, 50),
}
TYPES = {
    "string": lambda v: type(v) is str,
    "boolean": lambda v: type(v) is bool,
    "integer": lambda v: type(v) is int,
    "number": lambda v: type(v) is int or (type(v) is float and math.isfinite(v)),
    "array": lambda v: type(v) is list,
    "object": lambda v: type(v) is dict,
}
FENCE = re.compile(r"```negotiate", re.I)
BLOCK = re.compile(r"```negotiate\s*([\s\S]*?)```", re.I)
_LINE = {"sku_id": {"type": "string"}}
_PRICED = {**_LINE, "price": {"type": "number"}, "quantity": {"type": "integer"},
           "shipping_address": {"type": "string"}}
LINE_SCHEMAS = {
    "offer": {"type": "object", "properties": _PRICED, "required": ["sku_id", "price", "quantity"]},
    "accept": {"type": "object", "properties": _PRICED, "required": ["sku_id", "price", "quantity"]},
    "reject": {"type": "object", "properties": _LINE, "required": ["sku_id"]},
}


class ToolInputError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _constant(token):
    raise ValueError(f"{token} is not a JSON number")


DECODER = json.JSONDecoder(parse_constant=_constant)


def check(schema, value, path):
    """Raise ToolInputError unless value satisfies the advertised schema."""
    def bad(why):
        raise ToolInputError("invalid_argument", f"{path}: {why}")

    kind = schema["type"]
    if not TYPES[kind](value):
        bad(f"expected {kind}, got {json.dumps(value)[:80]}")
    if "enum" in schema and value not in schema["enum"]:
        bad(f"must be one of {schema['enum']}")
    low, high = BOUNDS.get(path.rsplit(".", 1)[-1], (None, None))
    if low is not None and not low <= value <= high:
        bad(f"must be between {low} and {high}")
    if kind == "array":
        for i, item in enumerate(value):
            check(schema["items"], item, f"{path}[{i}]")
    if kind == "object":
        props, required = schema["properties"], schema.get("required", [])
        for key in value:
            if key not in props:
                bad(f"unknown field '{key}'")
        for key in required:
            if key not in value:
                bad(f"missing required field '{key}'")
            if value[key] == "":
                bad(f"'{key}' must not be empty")
        for key, item in value.items():
            check(props[key], item, f"{path}.{key}")


def parse_negotiation(content):
    """Return (line or None, prose). At most one block holding one JSON object."""
    fences, blocks = len(FENCE.findall(content)), BLOCK.findall(content)
    if not fences:
        return None, content
    if fences > 1:
        raise ToolInputError("fan_out_rejected", "Send one negotiate block per call.")
    if not blocks:
        raise ToolInputError("invalid_negotiation", "The negotiate block is not closed.")
    body = blocks[0].strip()
    try:
        line, end = DECODER.raw_decode(body)
    except (ValueError, RecursionError) as e:
        raise ToolInputError("invalid_negotiation", f"The negotiate block is not valid JSON: {e}")
    if type(line) is list or body[end:].strip():
        raise ToolInputError("fan_out_rejected", "A negotiate block holds exactly one JSON object.")
    if type(line) is not dict or line.get("action") not in ("offer", "accept", "reject"):
        raise ToolInputError("invalid_negotiation", "action must be 'offer', 'accept' or 'reject'.")
    action = line.pop("action")
    try:
        check(LINE_SCHEMAS[action], line, "negotiate")
        if action != "reject" and round(line["price"], 2) != line["price"]:
            raise ToolInputError("", "negotiate.price: at most two decimals")
    except ToolInputError as e:
        raise ToolInputError("invalid_negotiation", str(e))
    line["sku_id"] = line["sku_id"].strip().lower()
    return {"action": action, **line}, BLOCK.sub("", content).strip()


def validate_call(name, parameters, raw):
    """Parse and check one call. Returns the arguments or raises ToolInputError."""
    try:
        args = json.loads(raw, parse_constant=_constant)
    except (TypeError, ValueError, RecursionError) as e:
        raise ToolInputError("invalid_json", f"Arguments are not valid JSON ({e}). Send one JSON object; use {{}} for none.")
    if type(args) is not dict:
        raise ToolInputError("invalid_json", "Arguments must be one JSON object.")
    if name == "chatbox":
        uid = args.get("uid")
        if "uids" in args or type(uid) is list or (type(uid) is str and re.search(r"[,;\s]", uid.strip())):
            raise ToolInputError("fan_out_rejected", "chatbox takes exactly one recipient in 'uid'.")
    check(parameters, args, name)
    if name == "chatbox":
        parse_negotiation(args["content"])
    return args
````

Every registered tool, with the rules that apply on top of "one JSON object, no unknown fields, no nulls, exact types, no coercion":

| Tool | Required | Optional | Further rules |
|---|---|---|---|
| `open_store` | `store_type`, `store_name` | | |
| `close_store` | `store_id` | `liquidate` | Boolean only; `"false"` and `0` are rejected |
| `check_store_status` | | `store_id` | |
| `list_products`, `market_search` | | `store_type`, `category` | |
| `publish_to_store` | `store_id`, `plan[]` of `product_id`, `quantity`, `retail_price` | | `quantity` 1–1,000,000; `retail_price` 0.01–1,000,000 |
| `set_prices` | `store_id`, `prices[]` of `product_id`, `price` | | `price` 0.01–1,000,000 |
| `return_to_warehouse` | `store_id`, `items[]` of `product_id`, `quantity` | | `quantity` 1–1,000,000 |
| `join_promotion` | `store_id`, `event_name`, `discount_rate` | | 0.05–0.50 |
| `check_balance`, `check_warehouse` | | | Arguments must be `{}` |
| `withdraw` | | `amount` | 0 or more. Omitted or 0 still empties the wallet; negatives, which do so today, are rejected |
| `chatbox` | `uid`, `content` | `history_count` | One recipient; at most one negotiation line; `history_count` 0–50 |
| `operate_memory` | `action` | `title`, `content` | Enum `add`, `get`, `update`, `delete`, `list` |
| `supplier_search` | | `product_name`, `category`, `store_type` | |
| `ship_orders` | | `action`, `shipment_ids[]`, `speed` | Enums `ship`, `list` and `fast`, `standard`, `slow`; IDs are integers. An omitted list still ships everything, so `null` must not pass |
| `trace_return_sources` | | `product_id` | |
| `wait_for_next_day` | | | Not registered: `tool_not_allowed` |

Required strings must not be empty. An empty optional string still means "no filter". An empty enum value is rejected. An unknown store, product or supplier passes these checks and gets the usual error from the environment.

### 3.5 `agent/observations.py` (complete)

````python
"""Run-scoped record of every structured row an agent was actually shown."""

import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

MAX_RESULT_CHARS = 65_536
PLACEHOLDER = "obs_000000"
PINNED = ("turn", "truncated", "negotiation_responses", "orders_placed", "failed_orders")

# Whitelist of evidence fields and their units. A row holds these keys and no others.
ROW_FIELDS = {
    "quote": {"supplier": None, "sku_id": None, "decision": None, "price": "CNY", "cycle": "count"},
    "balance": {"bank_balance": "CNY", "platform_wallet": "CNY", "pending_settlement": "CNY",
                "unshipped_sales_value": "CNY", "total": "CNY"},
    "warehouse": {"product_id": None, "category": None, "size": None, "quantity": "units",
                  "purchase_price": "CNY"},
    "return_trace": {"product_id": None, "total_units_delivered": "units", "units_sold": "units",
                     "units_returned": "units", "realized_return_rate": "ratio",
                     "natural_baseline_return_rate": "ratio", "supplier_sources": None},
    "delivery": {"order_id": None, "supplier": None, "product_id": None,
                 "ordered_quantity": "units", "arrived_quantity": "units"},
}

# source -> ((kind, function returning the result's row dicts), ...)
ROW_SOURCES = {
    "chatbox": (("quote", lambda r: [x for x in r.get("negotiation_responses", []) if x["price"] is not None]),),
    "check_balance": (("balance", lambda r: [r]),),
    "check_warehouse": (("warehouse", lambda r: list(r["items"].values())),),
    "trace_return_sources": (("return_trace", lambda r: r.get("products", [])),),
    "daily_briefing": (("delivery", lambda r: r["deliveries"]),),
}


@dataclass(frozen=True)
class Observation:
    obs_id: str
    kind: str
    day: int
    round: int
    sequence: int
    source: str
    viewers: List[str]
    row: Dict[str, Any]


def dumps(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def fit(result, limit=MAX_RESULT_CHARS):
    """Drop whole trailing rows from the largest collection, then cut the longest text."""
    notes = {}
    while (excess := len(dumps(result)) - limit) > 0:
        tables = [k for k, v in result.items() if isinstance(v, (list, dict)) and v and k not in PINNED]
        if tables:
            key = max(tables, key=lambda k: len(dumps(result[k])))
            rows, removed = result[key], 0
            note = notes.setdefault(key, {"field": key, "shown": 0, "total": len(rows)})
            while rows and removed < excess + 100:
                removed += len(dumps(rows.pop() if isinstance(rows, list) else rows.popitem())) + 2
            note["shown"] = len(rows)
        else:
            key = max((k for k, v in result.items() if isinstance(v, str)), key=lambda k: len(result[k]))
            total = len(result[key])
            result[key] = result[key][: max(0, total - excess - 200)]
            notes[key] = {"field": key, "shown": len(result[key]), "total": total}
        result["truncated"] = list(notes.values())
    return result


class ObservationRegistry:
    def __init__(self, fp=None):
        self._fp = fp
        self._records: Dict[str, Observation] = {}

    def deliver(self, source, result, *, viewers, day, round_, sequence) -> str:
        """Fit, stamp IDs on the surviving rows, record them, and return the exact text to send."""
        sources = ROW_SOURCES.get(source, ())
        for _, rows in sources:
            for row in rows(result):
                row["obs_id"] = PLACEHOLDER
        fit(result)
        for kind, rows in sources:
            for row in rows(result):
                row["obs_id"] = f"obs_{len(self._records) + 1:06d}"
                obs = Observation(row["obs_id"], kind, day, round_, sequence, source, sorted(viewers),
                                  json.loads(dumps({f: row[f] for f in ROW_FIELDS[kind]})))
                self._records[obs.obs_id] = obs
                if self._fp:
                    self._fp.write(dumps(asdict(obs)) + "\n")
        return dumps(result)

    def get(self, obs_id, agent_id) -> Optional[Observation]:
        """The record, or None if it does not exist or this agent never saw it."""
        obs = self._records.get(obs_id)
        return obs if obs and agent_id in obs.viewers else None
````

- **IDs** are `obs_` plus a six-digit run-wide counter in delivery order. They contain no provider ID, `supplier_id` or row number, and equal scripts give equal IDs.
- **`ROW_FIELDS` is a whitelist.** The registry copies only these keys, so `defective`, `pending_deliveries` and supplier type cannot leak into it. A missing key raises.
- **`supplier`** is always the masked public address (`^[a-z0-9]+@wholesale\.com$`, with `.sup-NNNN` stripped in `data/suppliers.csv`), in quotes, deliveries and return sources alike.
- **As-of time** is `day`, `round`, `sequence`. Briefing rows have round 0 and the sequence of the last result before them.
- **Precision.** A stored row is the JSON that was sent, so a value equals what the agent read.
- **Balances.** Only `check_balance` creates a `balance` record. Single bank figures in other results are not evidence.

One line of `run_0_observations.jsonl`, and the result that agent `a` received with it:

```json
{"obs_id": "obs_000002", "kind": "quote", "day": 1, "round": 2, "sequence": 3, "source": "chatbox", "viewers": ["a"], "row": {"supplier": "metrowholesale@wholesale.com", "sku_id": "b4af883459aa", "decision": "Offer", "price": 229.41, "cycle": 0}}
{"turn": {"day": 1, "round": 2, "sequence": 3, "slots_left": 8}, "message": "message_sent", "negotiation_responses": [{"supplier": "metrowholesale@wholesale.com", "sku_id": "b4af883459aa", "cycle": 0, "decision": "Offer", "price": 229.41, "round": 2, "obs_id": "obs_000002"}], "supplier_reply": "Thank you for your message.", "current_time": "2026-01-01 08:00"}
```

### 3.6 `context_manager/base.py` (complete)

````python
"""One agent's conversation, kept under a hard token cap on the outgoing request."""

import functools
import json
import os
from pathlib import Path

DEFAULT_TOKENIZER = Path(__file__).parent / "tokenizer"
CLEAR_AT_LEAST = 60_000  # hysteresis, so a full context is not trimmed on every turn
CLEARED_NOTICE = (
    "<system_warning>Your oldest turns were removed to stay within the context limit. "
    "Facts you saved with operate_memory are still available.</system_warning>"
)


class ContextOverflow(RuntimeError):
    """The request does not fit even after every eligible group was cleared."""


def load_token_counter(path=None):
    """Any failure propagates: a run never starts without a working counter."""
    from transformers import AutoTokenizer

    path = path or os.getenv("TOKENIZER_PATH") or str(DEFAULT_TOKENIZER)
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    return lambda text: len(tokenizer.encode(text))


class ContextManager:
    def __init__(self, messages, count_tokens, max_tokens=128_000):
        self.messages = [dict(m) for m in messages]
        self.max_tokens = max_tokens
        self._count = functools.lru_cache(maxsize=2048)(count_tokens)

    def add(self, message):
        last = self.messages[-1]
        if message["role"] == last["role"] == "user":
            last["content"] += "\n\n" + message["content"]
        else:
            self.messages.append(dict(message))

    def request_tokens(self, body):
        """Sum over the provider-shaped body, part by part so unchanged parts stay cached."""
        parts = []
        for value in body.values():
            parts += value if isinstance(value, list) else [value]
        return sum(self._count(json.dumps(p, ensure_ascii=False, sort_keys=True)) for p in parts)

    def _drop_oldest_group(self, keep):
        """A group is an assistant message plus everything up to the next one."""
        starts = [i for i, m in enumerate(self.messages) if m["role"] == "assistant"]
        if len(starts) <= keep:
            return False
        del self.messages[starts[0] : starts[1]]
        return True

    def prepare(self, client, tool_schemas):
        """Return (request, input_tokens, tokens_freed) or raise ContextOverflow."""
        def build():
            request = client.build_request(self.messages, tool_schemas)
            return request, self.request_tokens(request.body)

        request, used = build()
        budget = self.max_tokens - request.output_reserve
        if used <= budget:
            return request, used, 0
        before = used
        self.messages[-1]["content"] += "\n\n" + CLEARED_NOTICE
        request, used = build()
        for keep, target in ((2, budget - CLEAR_AT_LEAST), (1, budget)):
            while used > target and self._drop_oldest_group(keep):
                request, used = build()
            if used <= budget:
                return request, used, before - used
        raise ContextOverflow(f"{used} input tokens exceed {budget} ({self.max_tokens} - {request.output_reserve} reserved)")
````

### 3.7 `MultiProviderClient`

`generate_with_tools`, `_generate_gpt_responses`, `_generate_anthropic` and `_to_anthropic` become two public methods:

- `build_request(messages, tool_schemas) -> Request(body, output_reserve)` is pure. `body` is exactly the keyword arguments or JSON that will be sent. It raises `ValueError` unless the first message, and only the first, has role `system`.
- `send(request) -> dict` is the only method with `@retry_with_exponential_backoff`. It returns `{"message", "usage", "model_version", "finish_reason", "cut_off"}`. `message` holds `role`, `content` and, when present, `tool_calls`, `reasoning_content` and `reasoning_items`. `cut_off` is true for the finish reasons `length`, `max_tokens` and `max_output_tokens`.

| | `chat` | `responses` | `anthropic` |
|---|---|---|---|
| Chosen when | otherwise | `api_style == "responses"` | `provider == "anthropic"` |
| System text | first message | `instructions` | `system` block with `cache_control` |
| History | Only `role`, `content`, `tool_calls`, `tool_call_id`, `reasoning_content`. A call's `extra_content` stays (Gemini signature) | `message`, stored `reasoning_items`, `function_call`, `function_call_output` | `text`, `tool_use`, `tool_result`; adjacent user content merges into one turn |
| Effort | `extra_body.reasoning_effort` | `reasoning.effort`, default `high` | `extra_body.output_config.effort` |
| Thinking | `extra_body` from the entry | `reasoning_roundtrip: true` adds `store: false` and encrypted items | `thinking` from the entry |
| `output_reserve` | `max_tokens` | `max_output_tokens` | `max_tokens`; with thinking, `max(max_tokens, EFFORT_BUDGET[effort] + 4096)`, i.e. 36,864 at `max` |

- `EFFORT_BUDGET` gains `"xhigh": 32768`. Sampling temperature is sent only if the entry sets it, and never with thinking.
- **Replay of malformed arguments.** The stored message and the log keep the raw text. In the outgoing copy only, arguments that are not a JSON object are sent as `{}`, because some vendors refuse the whole request otherwise (`agent/llm_client.py:86`). This never affects execution.
- Null or missing arguments stay `""` and fail validation. Keep today's handling of nameless Responses calls (`agent/llm_client.py:446–449,473–477`) and the single resend without reasoning items (378–400).

`normalise_usage(api, raw)` returns five fields. `prompt_tokens` includes cached tokens, `completion_tokens` includes reasoning, and a field the provider does not report is `null`.

| Field | `chat` | `responses` | `anthropic` |
|---|---|---|---|
| `prompt_tokens` | `prompt_tokens` | `input_tokens` | `input_tokens` + cache read + cache write |
| `completion_tokens` | `completion_tokens` | `output_tokens` | `output_tokens` |
| `reasoning_tokens` | `completion_tokens_details.reasoning_tokens` | `output_tokens_details.reasoning_tokens` | `output_tokens_details.thinking_tokens` |
| `cached_tokens` | `prompt_tokens_details.cached_tokens` | `input_tokens_details.cached_tokens` | `cache_read_input_tokens` |
| `cache_write_tokens` | `cache_creation_input_tokens` | `null` | `cache_creation_input_tokens` |

`cost_usd(usage, rates)` uses an optional `rates` object in a model entry or in `npc_tools`: `{"version", "input", "output", "cached_input"?, "cache_write"?}`, in USD per million tokens. A missing cache rate falls back to `input`. Without rates or token counts the cost is `null`. This ticket ships no rates.

### 3.8 Job, agents, seeds and configuration

A job is one JSON object. Keys in a job file override the command line, key by key within `agent_info`; only `--seed` beats the job. `tool_schemas` in old job files is ignored.

```json
{
  "agent_info": {"seed": 7, "max_day": 28, "initial_balance": 100000.0, "daily_fee": 80.0, "max_turn": null},
  "messages": [{"role": "system", "content": "…"}],
  "agents": [
    {"agent_id": "a1", "agent_role": "manager", "model": "claude-opus-4-8",
     "overrides": {"effort": "high", "api_key": "${AGENT_A_KEY}"},
     "instructions": "Role and norms…", "allowed_tools": ["check_balance", "chatbox"]}
  ]
}
```

| Agent key | Default |
|---|---|
| `agent_id`, `agent_role` | Required, IDs unique. Without `agents` the run is `Solo`: one agent with both set to `solo` |
| `model` | `--model` |
| `overrides` | None. Merged over the registry entry before `providers.resolve` |
| `instructions` | None. Appended once to the system message under `## Your Role` |
| `allowed_tools` | `BASE_TOOLS`, the 17 tools of this ticket. An unknown name raises. `AgentInstance.tool_schemas` is `ECOMMERCE_TOOL_SCHEMAS` filtered by this set, in registry order |

- **Configuration.** `resolve_model_config(model, overrides=None)` and the new `resolve_npc_config()` return fresh dictionaries. `setup_model_env` is deleted. Reading a key from the environment is fine; nothing writes to it.
- **Model entries** may set `effort`, `thinking`, `temperature`, `reasoning_roundtrip`, `extra_body` and `rates`. In the four Claude entries, `"thinking_env": "CLAUDE_THINKING"` becomes `"thinking": {"type": "adaptive"}` (`models_config.json:21,47,53,59,65`; `docs/model_providers.md:61–64,80–81`).
- **Removed switches:** `MODEL_EFFORT`, `CLAUDE_THINKING`, `LLM_CLIENT_TEMPERATURE`, `GPT_REASONING_ROUNDTRIP`, `CLAUDE_PROMPT_CACHE`, `ECOMMERCE_BENCH_LOG_DIR`, `MODEL_ID`, `NPC_MODEL`, `GPT_API_KEY`, `GPT_BASE_URL` and `ECBENCH_CONTEXT_*`. Each one would override all agents at once. `TOKENIZER_PATH` stays, because one tokenizer serves all agents by design.
- **Seed.** The base is `--seed`, else `agent_info.seed`, else `20260122`. Run `i` uses base + `i`. Arms with the same base therefore share blocks.
- **`run.py`.** Add `--seed`. `--max-turns` defaults to no limit, since slots and retries already bound the run, and it counts replies of all agents. Without `--log-dir`, use `log/{YYYYMMDD_HHMMSS}_{model}`, with the model name cleaned as in `run.sh`, once per process. With several runs, log each failure and exit with code 1 if any failed.
- **`EcommerceBenchAgent.run(job=None, *, clients=None, supplier_llm=None, count_tokens=None)`.** The keyword arguments replace network parts in tests. It loads the tokenizer and resolves every configuration before it creates a log folder.

### 3.9 Log files

All files sit in the session folder, prefixed `run_{i}`, and are opened with mode `"x"`: an existing file stops the run. Existing names and folders stay, because `evaluation/` reads them.

| File | One line per |
|---|---|
| `trajectories/run_{i}_messages.jsonl` | Message per agent, or `_event` |
| `trajectories/run_{i}_usage.jsonl` | **New.** Model reply, agent or supplier |
| `trajectories/run_{i}_observations.jsonl` | **New.** Observation |
| `metrics/run_{i}_metadata.json` | **New.** Whole file: run index, seed, `max_day`, `initial_balance`, `currency` (`"CNY"`), action cap, token cap, and per agent ID, role, tools, provider, model, effort, thinking, temperature, rates. Never a key or URL |
| `trajectories/run_{i}_output.log`, `balance/run_{i}_daily_balance.csv`, `metrics/…`, `chatbox/run_{i}/` | As today |

**Messages.** The native keys (`role`, `content`, `tool_calls`, `tool_call_id`, `reasoning_content`) stay at the top level, with `agent_id`, `agent_role`, `day`, `round`, `generation_seq` and `model` beside them. Tool lines add `call_id` and `sequence`. `reasoning_items` are replaced by `_reasoning_items_n`. Lines with `_event` have no `role`; the events are `context_truncation` (`tokens_freed`) and `day_forfeited` (`slots_lost`).

**Usage.** One record per successful reply, with or without a tool call. Tokens appear nowhere else. Values are illustrative:

```json
{"kind": "agent", "agent_id": "a1", "agent_role": "manager", "day": 1, "round": 2, "generation_seq": 5, "model": "claude-opus-4-8", "call_ids": ["toolu_01"], "model_version": "claude-opus-4-8", "finish_reason": "tool_use", "prompt_tokens": 9120, "completion_tokens": 410, "reasoning_tokens": 300, "cached_tokens": 8000, "cache_write_tokens": 0, "latency_s": 6.2, "input_tokens_counted": 9054, "output_reserve": 36864, "rates_version": null, "cost_usd": null}
```

Supplier replies use `"kind": "npc"`, with the calling `agent_id`, `day`, `round`, the `sequence` of the chatbox call, and the same token and cost fields. After six failed attempts one record with `finish_reason: "error"` and null tokens is written.

### 3.10 Environment and tools

| Site | Change |
|---|---|
| `tools/ecommerce_env.py:61–75,255–259,2406–2424` | Append `idle_penalty: float = 1000.0` to `EcommerceEnv.__init__` (`self.idle_penalty`); replace hardcoded `1000.0` and `¥1000` notice at `2406–2424` with `idle_charged = self.idle_penalty` and `f"¥{idle_charged:.2f}"`. Update the ledger comment at `255–259` to list `vip_fees` and `commission_reversed` |
| `tools/ecommerce_env.py:150–154,2587,2592` | Delete `pending_events`; `wait_for_next_day()` already returns its events |
| `:2569–2571,2597–2605,2608–2612,2623–2635` | Delete the evening rollover, `advance_minutes`, `next_turn` and `drain_events` |
| `:173` | `self.memos = {}` becomes agent ID → title → text. Add `self.actor = "solo"` and `self.supplier_llm = None` |
| `:1058` | `self.day_count + 1` |
| `:1108` | Add `"product_id": pid` to each item |
| `:1163,1204,1212` | Return rate is `None` when nothing was sold; sort with `or 0.0` |
| `:1172` | `self.suppliers.get(sup, sup)` |
| `:1640` | `random.Random(f"search\|{self.seed}\|{product_name}\|{category}\|{store_type}").shuffle(results)` |
| `:2286–2295` | Row: `order_id`, `supplier` (address), `product_id`, `product_title`, `ordered_quantity`, `arrived_quantity` |
| `:2474–2486` | Replace the delivery news item with `summary["deliveries"] = deliveries` |
| `tools/opponent/order_processor.py:208` | Also store `"ordered_quantity": item["quantity"]` |
| `tools/opponent/chatbox_helpers.py:21` | `random.Random(f"catalog\|{env.seed}\|{supplier_name}")` |
| `tools/opponent/kernel_manager.py:230,419,425` | Store and return `round(price, 2)`. The 0.005 tolerance stays. Add `cycle(supplier_name, sku_id)`, which returns `_order_cycle.get(key, 0)` |
| `tools/opponent/supplier_llm.py:12,95–126,250` | Class `SupplierLLM(cfg, log_usage)`, callable with `messages`, holding its own `OpenAI` client; the six attempts and 60 s pauses stay. Call `env.supplier_llm(messages)` |
| `tools/operate_memory.py:15` | `env.memos.setdefault(env.actor, {})`; 20 memos per agent |
| `tools/__init__.py` | Drop the `wait_for_next_day` import. After the 17 imports set `BASE_TOOLS = frozenset(TOOL_REGISTRY)`; later tickets import their tools below that line |
| `data/suppliers.csv` | Strip `.sup-\d{4}` from `supplier_email` (preserving CRLF and UTF-8 without BOM; all 576 masked addresses are unique and match `^[a-z0-9]+@wholesale\.com$`; expected SHA-256 `23c0da948ff68485eaa470ebbc9648b9a18a22082f40588af01351b687053bcb`). `supplier_id`, `supplier_type` and `fraud_type` remain private for scoring only |

`tools/chatbox.py`:

- Delete `_normalize_uids` (224–260) and the broadcast path (292–309). `invoke(env, uid, content, history_count=0)` calls `_chat_single_supplier` with `uid.strip()`.
- Line 394 uses `parse_negotiation`; `negotiation_actions` is a list with zero or one line. Line 500 passes `env.supplier_llm`.
- Each negotiation response adds `supplier` (address) and `cycle`. Each `orders_placed` entry adds `order_id` from `result["order_details"][0]`.
- The result order is: `message`, `negotiation_responses`, order receipts, `supplier_reply`, `conversation_history`. History is listed newest first, so truncation drops the oldest.

## 4. Detailed Behaviour & Invariants

### 4.1 Clock

`current_time` is 08:00 throughout an action day. With `max_day = N`:

| Step | `day_count` | Content |
|---|---|---|
| Briefing 1 | 0 | Day-0 snapshot (`New Year Kickoff Sale`), no `yesterday` |
| Action day `d` (1…N) | `d − 1` | `turn.day = d` |
| Trigger `d` | becomes `d` | Costs, sales of day `d`, cancellations, returns, settlements, deliveries, then events of day `d + 1` |
| Briefing `d + 1` | `d` | Only if the run goes on |
| Trigger N | N | Ends the run and finalises the pipeline. No briefing follows |

- **One trigger per day.** `end_day()` has one caller, and its one-element unpacking raises if the environment fired zero or two triggers.
- **After the end** every call returns `episode_ended`, uncharged, before any tool body. Bankruptcy ends the run the same way at an earlier trigger. The precedence of horizon over bankruptcy (`tools/ecommerce_env.py:2645–2655`) is `#3`'s to change.

### 4.2 Rounds, slots and silence

- Each agent gets `20 / n` slots per day, for `n` in 1, 2, 4 (or any divisor of 20). There are as many rounds as slots: 20 for `Solo`, 5 for four agents. The first mover rotates daily, starting with the first agent listed.
- An agent acts in round `r` only if it has used fewer than `r` slots. Unused slots expire at the barrier and never pass to another agent.
- **Several calls in one reply.** With `k` calls and `L` slots left, the first call is considered, the next `min(k, L) − 1` are charged as `sibling_denied`, and the rest are uncharged `quota_exceeded`. The charged siblings use up later rounds. Example: 4 calls in round 1 of 10 leave 6 slots, and the agent acts again in round 5.
- **No tool call.** The agent is reminded twice. A third reply without a call forfeits its remaining slots for that day only. The episode continues, which replaces the termination after three silent replies (`agent/ecommerce_agent.py:321–347`).
- **Bound.** A turn needs at most 3 replies, so a year needs at most 21,900, and 7,300 if every reply has one call. Briefings and triggers use no slot.

### 4.3 Order of checks and error codes

An error result is `{"turn": {…}, "error": "<sentence>", "code": "<code>", "charged": true|false, "current_time": "…"}`. The first matching row applies:

| `code` | Condition | Charged |
|---|---|---|
| `episode_ended` | Run is over | No |
| `quota_exceeded` | No slot left | No |
| `sibling_denied` | Not the first call of the reply | Yes |
| `tool_not_allowed` | Name not in this agent's `allowed_tools`, or unknown | Yes |
| `invalid_json` | Reply cut off by the output limit, or arguments not one JSON object | Yes |
| `fan_out_rejected` | Several recipients, blocks or lines | Yes |
| `invalid_argument` | Schema or bounds | Yes |
| `invalid_negotiation` | The negotiation line is malformed | Yes |

- The cut-off rule matters on the Anthropic path, where a reply that hits `max_tokens` can end in an incomplete tool call ([stop reasons](https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons)). It applies only when the reply has a single call, because only the last call can be incomplete.
- Errors from the environment itself (closed store, empty wallet) keep their present shape and are charged like any executed call.
- Identity always comes from the coordinator through `env.actor`. No tool argument can set it.

### 4.4 Chatbox

All checks finish before `contacted_suppliers`, the chat history, the kernel or the supplier model is touched. An array, two objects in one block (JSON lines included) or a second block is `fan_out_rejected`; so are `uids`, a list, or a `uid` with a comma, semicolon or inner space. An unclosed block is `invalid_negotiation`; today it is silently read as prose. Offers and accepts need `sku_id`, a `price` with at most two decimals, and an integer `quantity`. Text without a block remains an ordinary message.

### 4.5 Determinism

Given the same seed, actions and model replies, a run gives the same ledger, observations and message log. The scratch copy produced identical logs under three values of `PYTHONHASHSEED`. Random streams are separate: `env.rng` now serves order transit only; catalogue and search order have their own string-seeded generators; kernels, daily demand and returns are already keyed by content. Kernel parameters do not depend on the seed, as today, so blocks differ in demand, returns, transit and listings, not in supplier pricing. Two agents or two orders in a different sequence still shift later transit draws, which is why the scheduler is serial.

### 4.6 Context cap

Before every send, retries of `send` aside:

```text
tokens(body) + output_reserve ≤ 128,000
```

- `body` is the provider-shaped request with schemas, replayed reasoning, briefings and notices. With default settings this leaves 111,616 input tokens, or 91,136 for a Claude agent at effort `max`.
- **Over the limit:** add the notice; drop the oldest groups until the request is 60,000 tokens below the limit, keeping two groups; if it is still over the limit, keep one; if that fails, raise `ContextOverflow`. The run then ends as failed. No request over the limit is ever sent.
- **A group** is an assistant message and everything up to the next one, so reminders and briefings can be cleared too, and no tool result loses its call. The system message and the first user message always stay.
- **One system message.** Prompt, role and norms are in message 0. Notices and briefings are user content or are appended to the last message. Consecutive user messages merge.
- **Bounded notices.** The clearing notice and the reminder are constants of 154 and 144 characters. A briefing or tool result has at most 65,536. The running token gauge is dropped.
- **Fail closed.** A missing tokenizer stops the run before a log folder exists.

### 4.7 Delivery, truncation and failure

- **Briefing.** One text, rendered once and sent to every agent, so no reader can drain it. News is never cut to 200 characters. Shape: `day`, `of_days`, `date`, `calls_today`, `news[]`, `yesterday`, `deliveries[]`, optional `balance_reminder`.
- **Truncation** applies to tool results and briefings above 65,536 characters. It drops whole trailing rows of the largest collection and adds `"truncated": [{"field", "shown", "total"}]`. The envelope, negotiation responses and order receipts are never cut. Only if no rows are left is the longest text shortened. The result is always valid JSON.
- **Order.** IDs are placed as same-width placeholders, then the result is cut, then the surviving rows are registered. A dropped row never gets an ID.
- **Failure.** Provider errors after all retries, `ContextOverflow` and tool bugs end the run. `run` records `"<ExceptionType>: <message>"` as `termination_detail`, writes the final reports, closes the logs and raises again.

### 4.8 Prompt text

`{…}` fields are filled as today. `CONTEXT_WINDOW_PROMPT` (`agent/prompts.py:8–10`) becomes:

```text
Your context window is limited to {max_token_capacity} tokens, including the tool list and your reply. When it is full, your oldest turns are removed, at least {context_clear_at_least} tokens at a time where possible, and a <system_warning> tells you so. This message, your first day's briefing and your most recent turns are kept. Removed turns cannot be recovered, so save anything important with the memory tool.
```

In `USER_PROMPT`:

| Line | New text |
|---|---|
| 50 | Each chatbox call goes to ONE supplier and may contain at most ONE \`\`\`negotiate block, holding one action for one SKU; any text outside the block is sent as a conversational message. Every field shown below is required except shipping_address. |
| 51–52 | Offer example `"price": 180.00`; accept example adds `"price": 200.00` (realistic CNY values for `b4af883459aa`, reference price ¥318.62) and appends `("price" is required and must equal the supplier's last offer)` after the accept block (`kernel_manager.py:279–292` already rejects accepts without `"price"`) |
| 59 | - The clock stands still while you work. The day ends once every agent has used or given up its calls for the day. No tool skips ahead.<br>- You have a fixed number of tool calls per day (calls_today in the briefing; slots_left in every result). Reply with exactly one tool call at a time: if a reply has several, only the first runs and the others still use up calls. Rejected calls also use one. |
| 61 | - Each day opens with a START OF DAY message: a JSON object with the date, calls_today, the news in full, yesterday's totals, the deliveries that arrived and, if your bank balance is low, a balance_reminder.<br>- An obs_id marks a row as a permanent record of what you were shown. |

The default first user message, `You are running an e-commerce business.`, is dropped; the first briefing takes its place. In `tools/chatbox.py:800–865`, the description says ONE supplier, ONE block, ONE JSON object and ONE SKU, states that arrays and further blocks are rejected before the supplier sees them, and lists `quantity` as required. The broadcasting section (820–826) and `uids` (838–848) are removed, and `required` is `["uid", "content"]`.

## 5. Acceptance Criteria Traceability

| # | Criterion (short) | Sections | Tests |
|---|---|---|---|
| 1 | Frozen clock, one trigger per day, day-0 snapshot, post-horizon block, envelope | 3.2, 3.3, 4.1 | T1–T4, T9 |
| 2 | Serial rotating rounds, multi-call charging, cap before mutation, bounded silence, no fan-out | 3.2–3.4, 4.2–4.4 | T5–T9, T12, T13 |
| 3 | Malformed JSON, enums, booleans, non-finite and non-integral values rejected with a charged error | 3.4, 4.3 | T10–T13 |
| 4 | Seeds through CLI and job file, separate lead times, isolated clients, no environment writes | 3.7, 3.8, 4.5 | T14–T16, T21, T22 |
| 5 | 128k on the outgoing request, fail closed, one system message | 3.6, 3.7, 4.6 | T23, T25–T28 |
| 6 | Fan-out of events, registry, whole rows, ACL | 3.3, 3.5, 4.7 | T1, T9, T17–T20 |
| 7 | One usage record per reply, native roles and IDs, null when unknown | 3.7, 3.9 | T24, T29–T31 |
| 8 | Masked supplier addresses (no `.sup-NNNN` leak), `idle_penalty`, and Solo / two-agent corrected ledger conservation within `±¥0.01` | 3.10, 4.1 | T32, T33 |

Criterion 1 asks that `wait_for_next_day` be rejected before its special dispatch branch. The branch is deleted, and the name fails the ACL check like any other tool the agent lacks.

## 6. Verification & Test Plan

One file, `tests/test_multi_agent_env.py`, using `unittest` and no new dependency. Clients are scripted, the supplier model is a stub, and the token counter is `len(text) // 4`, so neither the network nor `transformers` is needed. It takes about 15 seconds:

```bash
python -m unittest tests.test_multi_agent_env -v
```

| # | Test | Assertions |
|---|---|---|
| T1 | Solo, 3 days | 60 results, sequences 1–60, slots 19 to 0 each day, 3 briefings; the first alone has the New Year announcement; ends with `max_days_reached` and `day_count == 3`; `check_balance.day == turn.day` |
| T2 | Tools do not move time | Six different tools leave `current_time` and `day_count` unchanged |
| T3 | Trigger order | Trigger 1 processes sales for 1 January, then events for 2 January |
| T4 | After the horizon | `open_store` returns uncharged `episode_ended`; bank and stores unchanged |
| T5 | Two agents | Order a, b on day 1 and b, a on day 2; 40 results; three agents raise |
| T6 | Four calls at once | One runs, three are `sibling_denied`; next turn in round 5 |
| T7 | 23 calls at once | 1 run, 19 charged siblings, 3 uncharged `quota_exceeded`; 23 results |
| T8 | Silent agent | 3 replies per day, `day_forfeited` with 10 slots, the other agent unaffected |
| T9 | ACL | `wait_for_next_day` and a tool outside the list give `tool_not_allowed`; the client is sent only allowed schemas |
| T10 | Every tool | Valid arguments pass for all 17. `""`, null, `{`, `[]`, `null` and `NaN` are `invalid_json`; unknown fields and null values fail |
| T11 | Bad values | `"false"`, `LIST`, `"NaN"`, `1e400`, 10⁴⁰⁰, −5, 1.0 and `true` as quantity, price 0, 0.6 discount |
| T12 | Chatbox | Array, JSON lines, two blocks and all four multi-recipient forms are `fan_out_rejected`; eleven malformed lines and an unclosed block are `invalid_negotiation` |
| T13 | No side effects | After rejected calls: no contacted supplier, history or kernel; each call charged |
| T14 | Seeds | Same seed, same catalogue; another seed differs; searching leaves `env.rng` untouched; precedence of `--seed` over the job |
| T15 | Command line | Default, job-file seed, `--seed 5 --runs 2` gives 5 and 6; a failing run exits with 1 |
| T16 | Replay | Two runs of one script give equal ledgers and observations |
| T17 | Registry | All five kinds occur; the IDs in the messages equal the records, with exactly the right viewers; rows have only whitelisted keys; no `defective` or supplier ID; `get` returns `None` to a non-viewer |
| T18 | Short delivery | A `qty_bait` order of 10 shows ordered 10, arrived 6 and its `order_id` |
| T19 | Truncation | At most 65,536 characters, valid JSON, marker equal to the rows shown, only those registered; receipts survive a long reply and history |
| T20 | Memory | Each agent lists only its own memo |
| T21 | Two configurations | Different keys, effort, thinking, temperature and reserve; `os.environ` unchanged |
| T22 | Shared environment | An Anthropic and a chat client, with faked transport, play two days together; each request carries only its own settings |
| T23 | Wire shapes | No internal keys on the wire; Responses item order; Anthropic roles alternate; a second system message raises |
| T24 | Usage and cost | Anthropic cache tokens counted once; missing fields and rates give `null` |
| T25 | Compaction | Nothing cleared below the limit; above it at least 60,000 tokens go, with one notice; every call keeps its result; the next request clears nothing |
| T26 | Last resort | The second group is dropped when needed; then `ContextOverflow`, also for an oversized system message |
| T27 | Missing tokenizer | The run raises and creates no folder |
| T28 | Role text | Appears once, in the system message, in every request |
| T29 | Usage log | As many records as replies, silent ones included; no usage on messages; no metadata in requests |
| T30 | Fresh logs | A second run in the same folder raises `FileExistsError` |
| T31 | Broken tool | The run raises |
| T32 | Ledger & partial refunds | See below |
| T33 | Supplier masking & `idle_penalty` | 576 unique masked supplier addresses matching `^[a-z0-9]+@wholesale\.com$` (152 fraudulent; SHA-256 verified); chatting with every supplier via search address resolves uniquely to that supplier with zero `sup-NNNN`/`sup_NNNN` in prompts, replies, history, logs or filenames. With `idle_penalty=40.0`, days 1–9 charge `40 × max(0, day − 7)` and notice reads `¥40.00 charged` |

**T32 script.** Run 45 days once as `Solo` and once with a second agent that only calls `check_balance`. The trader opens a `beauty` store, then offers ¥280.00 for 300 units of `b4af883459aa` to the first honest supplier of its category (`Metro Wholesale`), which accepts. When a briefing reports the delivery, it checks the warehouse and lists all units at ¥315.00. Otherwise it cycles through `ship_orders` (`slow`), `check_balance` and `trace_return_sources`. After every trigger and after finalisation, assert finiteness, independent escrow sum `sum(b["amount"] for b in env.escrow_batches) == env.pending_settlement`, and corrected ledger conservation within `±¥0.01`:

```text
bank + wallet + pending_settlement
  == initial - setup - ops - storage - shipping - procurement - vip_fees
     + revenue_net - refunds_gross + ledger.get("commission_reversed", 0.0)
```

Also verify partial-refund arithmetic (¥100 sale → ¥98 net escrow; first ¥50 refund leaves ¥48 and ¥0 reversal; second ¥50 refund empties the batch and reverses ¥2) and idempotent double finalisation. At the end of the 45-day run every ledger entry except VIP fees must be positive, and escrow zero.

**Manual checks before merging**

- Run three days with one model per API style (`chat`, `responses`, `anthropic`). Compare `input_tokens_counted` with `prompt_tokens`, and read one full transcript. **No provider call has been tested.**
- Load the shipped tokenizer. The scratch machine had no `transformers`, `anthropic` or `matplotlib`.

## 7. Downstream Handoff Contract

Later tickets may rely on these names and must not redefine them.

| Consumer | Provided by `#2` | The consumer's responsibility |
|---|---|---|
| `#3` divisions | `env.actor`; `briefing(viewers, calls_today)`; `agents[]` in the job; `end_day()` | Scope accounts, kernels, chat errors and observations by owner. Call `briefing` once per division with its own totals. A frozen agent keeps its place in the rotation with `slots_left = 0`, so nobody inherits its slots |
| `#4` board | Tool registration below `BASE_TOOLS`; `allowed_tools`; `turn.sequence`; automatic charging of every call | Take the author from `env.actor`. Keep read cursors outside the context. List board tools explicitly per agent |
| `#5` payment queue | `order_id` in `orders_placed`; `cycle`; `ROW_FIELDS`, `ROW_SOURCES`, `PINNED` | Add the kinds `pending_terms` and `receipt` to the first two tables, and any new receipt field to `PINNED`. Replace the VIP trigger (`tools/chatbox.py:475–511`) |
| `#6` message schema | `validate_call`, `BOUNDS`, `ToolInputError(code, message)` | Advertise a schema with the supported keywords: `type`, `enum`, `properties`, `required`, `items` |
| `#7` evidence gate | `registry.get(obs_id, agent_id)`; units in `ROW_FIELDS`; `day`, `round`, `sequence` | Compare a claim with `row[field]` as displayed. Check that the sender saw it; a lookup never adds a viewer. Shortfall is `ordered_quantity − arrived_quantity` for one `order_id`. A null return rate cannot support a claim |
| `#8` evaluation | Metadata, usage and observation files; `termination_detail`; non-zero exit on failure | Order by `(day, sequence)`. Reject runs with `npc` records of `finish_reason: "error"`. Report cost only where it is not null |

**Known gaps**

- **`run.sh` (`#8`)** passes `--max-turns 4000`, which stops a full-cap run after 200 days. Until `#8` lands, set `BENCHMARK_MAX_LLM_CALLS=22000`. Its default model, `gpt-5`, is not in `models_config.json` and fails at start.
- **Token counts are estimates.** One tokenizer measures all vendors, which keeps clearing reproducible. The usage log holds the provider's own count beside it.
- **Long lists.** Five categories exceed the result limit; `Women's Fashion` shows 294 of 733 products. The baseline cuts the same lists, but in mid-JSON. There is no pagination.
- **Claude reasoning is not replayed**, as in the baseline. Anthropic documents that dropping all thinking blocks loses that reasoning ([thinking with tool use](https://platform.claude.com/docs/en/build-with-claude/thinking/reference/tool-use)). Replaying them would also conflict with clearing old turns on models that run a [prefix check](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks).
- **Supplier outage.** After six failed attempts the supplier still answers with a stock phrase (`tools/opponent/supplier_llm.py:249–258`), now visible in the usage log.
- **Prices in supplier prose** are not observations. Only kernel responses are.
