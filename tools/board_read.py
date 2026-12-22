from typing import Any, Dict

from .base_ecommerce_tool import EcommerceBaseTool, register_tool


@register_tool("board_read")
class BoardRead(EcommerceBaseTool):
    @staticmethod
    def invoke(env, mode: str = "delta", **window) -> Dict[str, Any]:
        reader = {"agent_id": env.actor, "agent_role": env.actor_role}
        if mode == "history":
            # Models that fill in every field send "" or 0 when they mean "not given".
            window = {k: v for k, v in window.items() if v}
            result, pending = env.board.prepare_history_read(**reader, **window)
        else:  # delta has no window, so one that is sent anyway is ignored
            result, pending = env.board.prepare_delta_read(**reader)
        env.board.pending = pending  # the dispatcher commits it once delivery succeeds
        return result

    @staticmethod
    def get_info() -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "board_read",
                "description": (
                    "Read entries from the shared team board. Default mode='delta' returns unseen "
                    "peer posts since your last read (excluding your own posts) and advances your "
                    "cursor; if unread peer posts exceed the size limit, only the newest whole "
                    "entries that fit are returned along with omitted_count and omitted_id_range. "
                    "Use mode='history' with optional from_id, to_id, and limit (1-50) for a "
                    "bounded lookup that does not move your read cursor."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "mode": {
                            "type": "string",
                            "enum": ["delta", "history"],
                            "description": "Read mode: 'delta' (default) for unseen peer entries, or 'history' for bounded ID-range lookup.",
                        },
                        "from_id": {
                            "type": "string",
                            "description": "History mode only: inclusive starting entry ID (e.g. 'b_000001').",
                        },
                        "to_id": {
                            "type": "string",
                            "description": "History mode only: inclusive ending entry ID (e.g. 'b_000010').",
                        },
                        "limit": {
                            "type": "integer",
                            "description": "History mode only: maximum number of entries to return (1 to 50, default 20).",
                        },
                    },
                    "required": [],
                },
            },
        }
