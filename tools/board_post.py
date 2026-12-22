from typing import Any, Dict

from .base_ecommerce_tool import EcommerceBaseTool, register_tool

TYPED_INFO = {
    "type": "function",
    "function": {
        "name": "board_post",
        "description": (
            "Post a strictly typed structured record to the shared team board. Free-form prose "
            "and extra fields are rejected. Supported entry_type values: 'fact', 'fail' "
            "(order_id-linked delivery shortfall), 'restock_request' (Store Operator only), "
            "'order_proposal' (non-binding; separate from the system payment queue), and "
            "'decision' (enum-only intent; cannot spend)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "entry_type": {
                    "type": "string",
                    "enum": ["fact", "fail", "restock_request", "order_proposal", "decision"],
                    "description": "Closed record type.",
                },
                "payload": {
                    "type": "object",
                    "description": (
                        "Closed typed fields matching entry_type. "
                        "Unknown or free-text fields are rejected."
                    ),
                },
                "evidence_id": {
                    "type": "string",
                    "description": (
                        "Optional observation ID (format 'obs_000001') citing the tool or "
                        "delivery output supporting this entry."
                    ),
                },
            },
            "required": ["entry_type", "payload"],
        },
    },
}


@register_tool("board_post")
class BoardPost(EcommerceBaseTool):
    @staticmethod
    def invoke(env, **raw_args) -> Dict[str, Any]:
        return env.board.post(
            author_id=env.actor, agent_role=env.actor_role, raw_args=raw_args, **env.call_at
        )

    @staticmethod
    def get_info(board_mode: str = "b1") -> Dict[str, Any]:
        """B1 takes prose. The typed modes share one closed schema."""
        if board_mode in ("b2", "b3"):
            return TYPED_INFO
        return {
            "type": "function",
            "function": {
                "name": "board_post",
                "description": (
                    "Post a short free-form update to the shared team board. "
                    "Maximum 2,000 characters. Visible to all teammates when they read the board. "
                    "Do not include private cash balances."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "content": {
                            "type": "string",
                            "description": "Non-empty message text to append to the shared board (max 2,000 characters).",
                        }
                    },
                    "required": ["content"],
                },
            },
        }
