"""Save a run at the start of each day, so that a stopped run can continue from there.

Each checkpoint replaces the last one, and a finished run deletes it. It is a pickle, so
resume only runs from your own machine.
"""

import hashlib
import json
import os
import pickle
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows, where nothing stops you from resuming a run that is still going
    fcntl = None

ROOT = Path(__file__).resolve().parent.parent
STATE = (
    "env",
    "registry",
    "sequence",
    "generation_seq",
    "resumed_days",
    "_summary",
    "_balance_cursor",
)


def _code_digest():
    digest = hashlib.sha256()
    for folder, pattern in (
        ("agent", "*.py"),
        ("board", "*.py"),
        ("context_manager", "*.py"),
        ("tools", "*.py"),
        ("data", "*.csv"),
    ):
        for path in sorted((ROOT / folder).rglob(pattern)):
            digest.update(path.read_bytes())
    return digest.hexdigest()


CODE = _code_digest()  # taken at import, because files may be edited while a run is going


def settings_digest(agents, info, npc_cfg):
    """Everything that defines the run except the API keys, which may change."""

    def public(cfg):
        return {k: v for k, v in (cfg or {}).items() if k != "api_key"}

    team = [
        [
            a.agent_id,
            a.agent_role,
            a.context.messages,
            a.tool_schemas,
            public(a.model_cfg),
            getattr(a.client, "max_tokens", None),
        ]
        for a in agents
    ]
    settings = json.dumps([info, public(npc_cfg), team], sort_keys=True, default=str)
    return hashlib.sha256(settings.encode()).hexdigest()


def _live(manager):
    """What belongs to one process and is replaced by the new one's when a run is resumed."""
    board = manager.env.board
    parts = {
        "supplier_llm": manager.env.supplier_llm,
        "observations_log": manager.registry._fp,
        "board_log": board and board._audit_fp,
    }
    return {name: part for name, part in parts.items() if part is not None}


class _Pickler(pickle.Pickler):
    def __init__(self, fp, live):
        super().__init__(fp, pickle.HIGHEST_PROTOCOL)
        self.names = {id(part): name for name, part in live.items()}

    def persistent_id(self, obj):
        return self.names.get(id(obj))


class _Unpickler(pickle.Unpickler):
    def __init__(self, fp, live):
        super().__init__(fp)
        self.live = live

    def persistent_load(self, name):
        return self.live[name]


def lock(fp):
    """Held until the file is closed, so two processes never write to the same run."""
    if fcntl:
        try:
            fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Cannot resume: this run is still going") from None


def path_for(log_dir, run_prefix):
    return Path(log_dir) / f"{run_prefix}_checkpoint.pkl"


def _log_files(log_dir, run_prefix):
    files = [*log_dir.glob(f"*/{run_prefix}_*"), *log_dir.glob(f"chatbox/{run_prefix}/*")]
    return {p.relative_to(log_dir).as_posix(): p for p in files if p.is_file()}


def save(manager, agents):
    state = {name: getattr(manager, name) for name in STATE}
    state["messages"] = {a.agent_id: a.context.messages for a in agents}
    files = _log_files(manager.log_dir, manager.run_prefix)
    head = {
        "code": CODE,
        "settings": manager.settings,
        "sizes": {name: path.stat().st_size for name, path in files.items()},
    }
    path = path_for(manager.log_dir, manager.run_prefix)
    new = path.with_suffix(".tmp")
    with new.open("wb") as fp:
        pickle.dump(head, fp)
        _Pickler(fp, _live(manager)).dump(state)
    os.replace(new, path)  # a crash while saving leaves the last checkpoint intact


def check(log_dir, run_prefix, settings):
    """Raise unless the run can be resumed. Runs before any of its files is touched."""
    path = path_for(log_dir, run_prefix)
    if not path.exists():
        raise ValueError(f"Nothing to resume: {path} does not exist")
    with path.open("rb") as fp:
        head = pickle.load(fp)
    if head["settings"] != settings:
        raise ValueError("Cannot resume: the settings or model configuration have changed")
    if head["code"] != CODE:
        raise ValueError("Cannot resume: the simulator code or data has changed")
    for name, size in head["sizes"].items():
        log = Path(log_dir) / name
        if not log.exists() or log.stat().st_size < size:
            raise ValueError(f"Cannot resume: {name} is missing or incomplete")


def restore(manager, agents):
    """Put a freshly built run back to its last checkpoint and drop what was logged after it."""
    chatbox_dir = manager.env.chatbox_log_dir
    with path_for(manager.log_dir, manager.run_prefix).open("rb") as fp:
        sizes = pickle.load(fp)["sizes"]
        state = _Unpickler(fp, _live(manager)).load()
    messages = state.pop("messages")
    for name, value in state.items():
        setattr(manager, name, value)
    manager.env.chatbox_log_dir = chatbox_dir
    manager.resumed_days.append(manager.day)
    for agent in agents:
        agent.context.messages = messages[agent.agent_id]
    for name, path in _log_files(manager.log_dir, manager.run_prefix).items():
        if name in sizes:
            os.truncate(path, sizes[name])
        else:
            path.unlink()  # a supplier first contacted after the checkpoint
