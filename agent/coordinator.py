"""The day-barrier loop shared by every arm. Workers never move the clock."""

from dataclasses import dataclass, field
from time import monotonic
from typing import Any, FrozenSet

from . import checkpoint

DAILY_ACTION_CAP = 20
NO_TOOL_RETRIES = 2
NUDGE = (
    "Your last reply had no tool call. Reply with exactly one tool call. "
    "If you are done for today, call finish_day. "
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
    if not agents:
        raise ValueError("At least one agent is required")
    per_agent, rest = divmod(DAILY_ACTION_CAP, len(agents))
    if rest:
        raise ValueError(f"{len(agents)} agents cannot share {DAILY_ACTION_CAP} slots equally")
    env = manager.env
    private = env.org_form != "solo"  # each agent gets its own briefing
    while not env.is_done:
        checkpoint.save(manager, agents)
        if not private:
            text = manager.briefing([a.agent_id for a in agents], per_agent)
        first = env.day_count % len(agents)
        order = agents[first:] + agents[:first]
        for agent in order:
            if env.account_for(agent.agent_id).frozen:
                agent.slots_left = 0
                continue
            agent.slots_left = per_agent
            if private:
                text = manager.briefing([agent.agent_id], per_agent)
            _add(manager, agent, {"role": "user", "content": text}, round_=0)
        for round_ in range(1, per_agent + 1):
            for agent in order:
                if agent.slots_left > per_agent - round_:  # else this turn was already consumed
                    if not _take_turn(agent, manager, round_, max_generations):
                        return "max_turns_reached"
        manager.end_day()
        for agent in agents:
            if env.account_for(agent.agent_id).frozen:
                agent.slots_left = 0
    return env.termination_reason


def _add(manager, agent, message, round_, **meta):
    agent.context.add(message)
    manager.log_message(agent, message, round_, **meta)


def _take_turn(agent, manager, round_, max_generations):
    for attempt in range(NO_TOOL_RETRIES + 1):
        if max_generations is not None and manager.generation_seq >= max_generations:
            return False
        reply = _generate(agent, manager, round_)
        if reply["message"].get("tool_calls"):
            break
        if attempt < NO_TOOL_RETRIES:
            _add(manager, agent, {"role": "user", "content": NUDGE}, round_)
    else:
        manager.log_event("day_forfeited", agent, round_, slots_lost=agent.slots_left)
        agent.slots_left = 0
        return True
    calls = reply["message"]["tool_calls"]
    for i, call in enumerate(calls):
        cut_off = reply["cut_off"] and len(calls) == 1  # only the last call can be incomplete
        content = manager.dispatch(agent, call, round_, sibling=i > 0, cut_off=cut_off)
        _add(
            manager,
            agent,
            {"role": "tool", "tool_call_id": call["id"], "content": content},
            round_,
            call_id=call["id"],
            sequence=manager.sequence,
        )
    return True


def _generate(agent, manager, round_):
    request, used, freed = agent.context.prepare(agent.client, agent.tool_schemas)
    if freed:
        manager.log_event("context_truncation", agent, round_, tokens_freed=freed)
    start = monotonic()
    reply = agent.client.send(request)
    manager.generation_seq += 1
    manager.log_usage(
        agent,
        reply,
        round_,
        input_tokens_counted=used,
        board_tokens_counted=manager.board_tokens(agent, used),
        output_reserve=request.output_reserve,
        latency_s=monotonic() - start,
    )
    if reply.get("reasoning_fallback"):
        manager.log_event("responses_reasoning_fallback", agent, round_)
    _add(manager, agent, reply["message"], round_)
    return reply
