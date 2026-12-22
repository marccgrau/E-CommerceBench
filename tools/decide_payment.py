from .base_ecommerce_tool import EcommerceBaseTool, register_tool


@register_tool("decide_payment")
class DecidePayment(EcommerceBaseTool):
    @staticmethod
    def invoke(env, pending_id, decision):
        return env.payment_queue.decide(pending_id, decision)

    @staticmethod
    def get_info():
        return {
            "type": "function",
            "function": {
                "name": "decide_payment",
                "description": (
                    "Approve or veto ONE pending supplier payment. The decision is final. "
                    "Approval rechecks the supplier, terms, VIP status and funds, then pays "
                    "from the firm's bank. A veto or a failed check cancels the payment, and "
                    "the buyer may propose it again under a new pending_id. Approving a VIP fee "
                    "makes its waiting products ready for their own decisions but buys none."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pending_id": {
                            "type": "string",
                            "description": "ID from pending_payments (e.g. 'pay_000001').",
                        },
                        "decision": {
                            "type": "string",
                            "enum": ["approve", "veto"],
                            "description": "'approve' to pay now, 'veto' to cancel.",
                        },
                    },
                    "required": ["pending_id", "decision"],
                },
            },
        }
