from .base_ecommerce_tool import EcommerceBaseTool, register_tool
from .ecommerce_env import M_FORM_IDS


@register_tool("move_cash")
class MoveCash(EcommerceBaseTool):
    @staticmethod
    def invoke(env, from_account, to_account, amount):
        return env.move_cash(from_account, to_account, amount)

    @staticmethod
    def get_info():
        return {
            "type": "function",
            "function": {
                "name": "move_cash",
                "description": (
                    "Move money at once from the bank of one division to that of another. You can "
                    "move at most what the giver has in its bank. Its platform wallet and pending "
                    "settlement cannot be moved. A division that has shut down can neither give "
                    "nor receive."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "from_account": {
                            "type": "string",
                            "enum": list(M_FORM_IDS),
                            "description": "Who gives the money.",
                        },
                        "to_account": {
                            "type": "string",
                            "enum": list(M_FORM_IDS),
                            "description": "Who receives the money.",
                        },
                        "amount": {"type": "number", "description": "Amount to move (¥)."},
                    },
                    "required": ["from_account", "to_account", "amount"],
                },
            },
        }
