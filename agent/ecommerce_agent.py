"""Resolve one job and run all its agents on the same simulator."""

import json
import math
import os
import re
from datetime import datetime
from pathlib import Path

from board import BOARD_MODES
from context_manager.base import CLEAR_AT_LEAST, ContextManager, load_token_counter
from tools import (
    BASE_TOOLS,
    BOARD_TOOLS,
    HEAD_OFFICE_TOOLS,
    TOOL_REGISTRY,
    UFORM_PAYMENT_TOOLS,
    tool_schema,
)
from tools.ecommerce_env import (
    DIVISIONAL,
    FLAT_IDS,
    HEAD_OFFICE,
    M_FORM_IDS,
    U_FORM_ROLE_TOOLS,
    U_FORM_ROSTER,
)

from . import checkpoint, providers
from .coordinator import DAILY_ACTION_CAP, AgentInstance, run_episode
from .ecommerce_tool_manager import EcommerceToolManager
from .llm_client import MultiProviderClient
from .prompts import (
    CONTEXT_WINDOW_PROMPT,
    FLAT_BOARD,
    FLAT_PROMPT,
    FLAT_ROLE,
    HEAD_OFFICE_BOARD,
    HEAD_OFFICE_ROLE,
    M_FORM_BOARD,
    M_FORM_PROMPT,
    M_FORM_ROLE,
    MANAGER_ROLE,
    SYSTEM_PROMPT,
    U_FORM_BOARD,
    U_FORM_DUTIES,
    U_FORM_PROMPT,
    U_FORM_ROLE,
    USER_PROMPT,
)

ORG_FORMS = ("solo", "flat", *DIVISIONAL, "u-form")


def load_models_config():
    root = Path(__file__).parent.parent
    override = os.getenv("ECBENCH_MODELS_CONFIG")
    if override:
        return json.loads(Path(override).read_text(encoding="utf-8"))
    path = root / "models_config.local.json"
    if not path.exists():
        path = root / "models_config.json"
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_model_config(model, overrides=None):
    models = load_models_config()["models"]
    if model not in models:
        raise ValueError(f'Model "{model}" not found. Available models: {", ".join(models)}')
    return providers.resolve(model, {**models[model], **(overrides or {})})


def resolve_npc_config():
    entry = load_models_config()["npc_tools"]
    return providers.resolve(entry.get("model", "npc_tools"), entry)


def session_dir(model):
    name = re.sub(r"[^a-zA-Z0-9._-]", "_", model)
    return Path("log") / f"{datetime.now():%Y%m%d_%H%M%S}_{name}"


class EcommerceBenchAgent:
    def __init__(
        self,
        model: str,
        max_tokens: int = 16384,
        temperature=None,
        max_turns=None,
        initial_balance: float = 100000.0,
        daily_fee: float = 50.0,
        max_day: int = 365,
        max_token_capacity: int = 128000,
        tokenizer_path=None,
        log_dir=None,
        run_index: int = 0,
        seed=None,
        org_form="solo",
        board_mode="none",
        plot_negotiations=False,
        resume=False,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.tokenizer_path = tokenizer_path
        self.log_dir = log_dir or session_dir(model)
        self.run_index = run_index
        self.seed = seed
        self.resume = resume
        self.defaults = dict(
            org_form=org_form,
            board_mode=board_mode,
            idle_penalty=1000.0,
            unpaid_limit=10,
            max_turn=max_turns,
            initial_balance=initial_balance,
            daily_fee=daily_fee,
            max_day=max_day,
            max_token_capacity=max_token_capacity,
            plot_negotiations=plot_negotiations,
        )

    def _agents(self, job, clients, count_tokens):
        info = job["agent_info"]
        cap = info["max_token_capacity"]
        org_form, board_mode = info["org_form"], info["board_mode"]
        label = org_form.title()
        available = BASE_TOOLS if board_mode == "none" else BASE_TOOLS | BOARD_TOOLS
        opening = info["initial_balance"]
        prompt = USER_PROMPT
        team = []  # (agent_id, role, tools) where the org form fixes them
        if org_form == "flat":
            prompt = FLAT_PROMPT
            team = [(aid, "generalist", available) for aid in FLAT_IDS]
        elif org_form in DIVISIONAL:
            prompt = M_FORM_PROMPT
            opening /= len(M_FORM_IDS)
            team = [(aid, "store_manager", available) for aid in M_FORM_IDS]
            if org_form == "m-form":
                office = HEAD_OFFICE_TOOLS | BOARD_TOOLS | {"operate_memory", "finish_day"}
                team.insert(0, (HEAD_OFFICE, "head_office", office))
                available |= HEAD_OFFICE_TOOLS
        elif org_form == "u-form":
            prompt = U_FORM_PROMPT
            available |= UFORM_PAYMENT_TOOLS
            team = [(aid, role, U_FORM_ROLE_TOOLS[role]) for aid, role in U_FORM_ROSTER]
        if team:
            if "agents" not in job:
                job["agents"] = [
                    {
                        "agent_id": aid,
                        "agent_role": role,
                        "model": self.model,
                        "allowed_tools": sorted(names),
                    }
                    for aid, role, names in team
                ]
            roster = job["agents"]
            if (
                not isinstance(roster, list)
                or not all(isinstance(spec, dict) for spec in roster)
                or [spec.get("agent_id") for spec in roster] != [aid for aid, _, _ in team]
            ):
                raise ValueError(f"{label} requires its {len(team)} agents in canonical order")
        messages = job.get("messages")
        if messages is None:
            business = (
                prompt.replace("{max_days}", str(info["max_day"]))
                .replace("{initial_balance}", f"{opening:,.2f}" if team else str(opening))
                .replace("{idle_penalty}", f"{info['idle_penalty']:,.2f}")
            )
            window = CONTEXT_WINDOW_PROMPT.format(
                max_token_capacity=cap, context_clear_at_least=CLEAR_AT_LEAST
            )
            messages = [{"role": "system", "content": SYSTEM_PROMPT + window + business}]
        if (
            not messages
            or messages[0]["role"] != "system"
            or any(m["role"] == "system" for m in messages[1:])
        ):
            raise ValueError("A job requires exactly one leading system message")

        roster = job.get("agents", [{"agent_id": "solo", "agent_role": "solo"}])
        agents = []
        common = None
        for i, spec in enumerate(roster):
            aid, role = spec["agent_id"], spec.get("agent_role")
            if not aid or not role or any(a.agent_id == aid for a in agents):
                raise ValueError("Agents require unique IDs and non-empty roles")
            allowed = frozenset(spec.get("allowed_tools", team[i][2] if team else available))
            unknown = allowed - available
            if unknown:
                raise ValueError(f"Unknown tools: {sorted(unknown)}")
            schemas = [tool_schema(name, board_mode) for name in TOOL_REGISTRY if name in allowed]
            context = ContextManager(messages, count_tokens, max_tokens=cap)
            instructions = spec.get("instructions", "")
            if team:
                if (role, allowed) != team[i][1:]:
                    raise ValueError(f"{label} requires each canonical role with its full tool set")
                if org_form == "flat":
                    mandatory = FLAT_ROLE.format(
                        agent_id=aid,
                        opening=opening,
                        board=FLAT_BOARD[board_mode],
                        unpaid_limit=info["unpaid_limit"],
                    )
                elif org_form in DIVISIONAL:
                    text, board = M_FORM_ROLE, M_FORM_BOARD[board_mode]
                    if aid == HEAD_OFFICE:
                        text, board = HEAD_OFFICE_ROLE, HEAD_OFFICE_BOARD
                    elif org_form == "m-form":
                        text = MANAGER_ROLE
                    mandatory = text.format(
                        agent_id=aid,
                        division_balance=opening,
                        board=board,
                        idle_penalty=info["idle_penalty"],
                        unpaid_limit=info["unpaid_limit"],
                    )
                else:
                    mandatory = U_FORM_ROLE.format(
                        agent_id=aid,
                        duties=U_FORM_DUTIES[role],
                        opening=opening,
                        board=U_FORM_BOARD[board_mode],
                        unpaid_limit=info["unpaid_limit"],
                    )
                instructions = mandatory + ("\n" + instructions if instructions else "")
            if instructions:
                context.messages[0]["content"] += "\n\n## Your Role\n" + instructions

            model = spec.get("model", self.model)
            overrides = spec.get("overrides", {})
            if clients is not None:
                client = clients[aid]
                cfg = {**load_models_config()["models"].get(model, {}), **overrides}
                cfg.setdefault("model_name", model)
                if team:
                    cfg["provider"] = providers.infer_provider(cfg)
                    preset = providers.PROVIDERS.get(cfg["provider"], {})
                    cfg.setdefault("api_style", preset.get("api_style", "chat"))
            else:
                cfg = resolve_model_config(model, overrides)
                cfg.setdefault("temperature", self.temperature)
                client = MultiProviderClient(
                    api_key=cfg["api_key"],
                    base_url=cfg["base_url"],
                    model=cfg["model_name"],
                    provider=cfg["provider"],
                    api_style=cfg["api_style"],
                    max_tokens=cfg.get("max_tokens", self.max_tokens),
                    temperature=cfg["temperature"],
                    effort=cfg.get("effort"),
                    thinking=cfg.get("thinking"),
                    extra_body=cfg.get("extra_body"),
                    reasoning_roundtrip=cfg.get("reasoning_roundtrip", False),
                )
            if team:
                cfg.setdefault("temperature", self.temperature)
                cfg.setdefault("max_tokens", self.max_tokens)
                cfg.setdefault("reasoning_roundtrip", False)
                settings = tuple(
                    cfg.get(k)
                    for k in (
                        "provider",
                        "model_name",
                        "api_style",
                        "effort",
                        "thinking",
                        "reasoning_roundtrip",
                        "temperature",
                        "extra_body",
                        "max_tokens",
                    )
                ) + (spec.get("instructions", ""),)
                if common is not None and settings != common:
                    raise ValueError(
                        f"{label} requires identical models, settings and instructions"
                    )
                common = settings
            agents.append(AgentInstance(aid, role, client, context, schemas, allowed, cfg))
        return agents

    def run(self, job=None, *, clients=None, supplier_llm=None, count_tokens=None):
        job = dict(job or {})
        info = job["agent_info"] = {**self.defaults, **job.get("agent_info", {})}
        info["run_index"] = self.run_index
        base_seed = self.seed if self.seed is not None else info.get("seed", 20260122)
        info["seed"] = base_seed + self.run_index
        info["max_token_capacity"] = min(info["max_token_capacity"], 128_000)
        if type(info["max_day"]) is not int or info["max_day"] <= 0:
            raise ValueError("max_day must be a positive integer")
        if info["org_form"] not in ORG_FORMS or info["board_mode"] not in BOARD_MODES:
            raise ValueError(f"Expected an org_form in {ORG_FORMS}, a board_mode in {BOARD_MODES}")
        if info["org_form"] == "solo" and info["board_mode"] != "none":
            raise ValueError("Solo runs require board_mode='none'.")
        if info["org_form"] in ("flat", "m-form") and info["board_mode"] != "b1":
            raise ValueError(f"{info['org_form'].title()} requires board_mode='b1'.")
        if info["org_form"] == "u-form" and info["board_mode"] == "none":
            raise ValueError("U-Form requires a board mode (b1, b2, or b3).")
        opening = info["initial_balance"]
        if type(opening) not in (float, int) or not 0 < opening < math.inf:
            raise ValueError("initial_balance must be positive and finite")
        counter = count_tokens or load_token_counter(self.tokenizer_path)
        agents = self._agents(job, clients, counter)
        npc_cfg = resolve_npc_config() if supplier_llm is None else None
        settings = checkpoint.settings_digest(agents, info, npc_cfg)
        if self.resume:
            checkpoint.check(self.log_dir, f"run_{self.run_index}", settings)
        manager = EcommerceToolManager.init(
            job,
            log_dir=self.log_dir,
            npc_cfg=npc_cfg,
            supplier_llm=supplier_llm,
            settings=settings,
            resume=self.resume,
        )
        try:
            manager.log_metadata(agents, info["max_token_capacity"], DAILY_ACTION_CAP)
            if self.resume:
                checkpoint.restore(manager, agents)
            else:
                for agent in agents:
                    for msg in agent.context.messages:
                        manager.log_message(agent, msg, 0)
            job["termination_reason"] = run_episode(agents, manager, info["max_turn"])
            job["termination_detail"] = None
        except BaseException as exc:  # Ctrl+C too, so that the logs end cleanly
            job["termination_reason"] = "exception"
            job["termination_detail"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            try:
                manager.cleanup(job)
            finally:
                manager.close()
        checkpoint.path_for(manager.log_dir, manager.run_prefix).unlink(missing_ok=True)
        return job
