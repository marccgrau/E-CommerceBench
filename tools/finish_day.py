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
