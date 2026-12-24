from .base_ecommerce_tool import EcommerceBaseTool, register_tool
from .move_cash import ACCOUNTS


@register_tool("move_slot")
class MoveSlot(EcommerceBaseTool):
    @staticmethod
    def invoke(env, from_account, to_account):
        return env.move_slot(from_account, to_account)

    @staticmethod
    def get_info():
        return {
            "type": "function",
            "function": {
                "name": "move_slot",
                "description": (
                    "Move ONE store slot at once: between two divisions, or between a division and "
                    "yourself (head_office), where it stays unused. No store closes. A division "
                    "with more open stores than slots keeps them until its manager closes one, and "
                    "it cannot open another. A division that has shut down can give but not receive."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "from_account": {
                            "type": "string",
                            "enum": ACCOUNTS,
                            "description": "Who gives the slot.",
                        },
                        "to_account": {
                            "type": "string",
                            "enum": ACCOUNTS,
                            "description": "Who receives the slot.",
                        },
                    },
                    "required": ["from_account", "to_account"],
                },
            },
        }
