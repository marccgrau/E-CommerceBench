from .base_ecommerce_tool import EcommerceBaseTool, register_tool


@register_tool("check_pending_payments")
class CheckPendingPayments(EcommerceBaseTool):
    @staticmethod
    def invoke(env, **kwargs):
        rows = env.payment_queue.list_unresolved()
        return {"pending_payments": rows, "count": len(rows)}

    @staticmethod
    def get_info():
        return {
            "type": "function",
            "function": {
                "name": "check_pending_payments",
                "description": (
                    "List every supplier payment that still awaits a decision, oldest first. "
                    "A product with status 'waiting_vip' cannot be approved until its "
                    "supplier's VIP membership fee is paid."
                ),
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        }
