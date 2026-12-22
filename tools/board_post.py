from typing import Any, Dict

from .base_ecommerce_tool import EcommerceBaseTool, register_tool


@register_tool("board_post")
class BoardPost(EcommerceBaseTool):
    @staticmethod
    def invoke(env, **raw_args) -> Dict[str, Any]:
        return env.board.post(
            author_id=env.actor, agent_role=env.actor_role, raw_args=raw_args, **env.call_at
        )

    @staticmethod
    def get_info(board_mode: str = "b1") -> Dict[str, Any]:
        """Each board mode advertises its own post schema. B1 is the only one so far."""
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
