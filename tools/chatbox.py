from typing import Any, Dict, List
import os

from .base_ecommerce_tool import EcommerceBaseTool, register_tool
from .opponent.chatbox_helpers import (
    REQUIRED_SHIPPING_ADDRESS,
    _record_message,
    _record_deal_message,
    _extract_subject_and_body,
    _check_supplier_bankrupt,
    _count_payment,
    append_chatbox_log,
)
from .opponent.scam_handler import (
    MEMBERSHIP_FEE_SENTINEL_SKU,
    VIP_FEE_AMOUNT,
    vip_fee_refusal,
)
from .opponent.order_processor import (
    _process_order,
    confirmation_text,
    order_receipt,
    process_structured_order,
)
from .opponent.supplier_llm import generate_supplier_reply
from .validation import parse_negotiation
from .opponent.kernel_manager import KernelManager


def _plot_negotiation_charts(env) -> None:
    if not getattr(env, "kernel_manager", None) or not getattr(
        env, "chatbox_log_dir", None
    ):
        return
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    tracker = env.kernel_manager.tracker
    all_records = list(tracker._completed) + list(tracker._records.values())
    if not all_records:
        return

    by_supplier = {}
    for rec in all_records:
        by_supplier.setdefault(rec.supplier_name, []).append(rec)

    for supplier_name, records in by_supplier.items():
        by_sku = {}
        for rec in records:
            by_sku.setdefault(rec.sku_id, []).append(rec)

        sku_ids = list(by_sku.keys())
        n = len(sku_ids)
        fig, axes = plt.subplots(n, 1, figsize=(8, 3.5 * max(n, 1)), squeeze=False)

        for idx, sku_id in enumerate(sku_ids):
            ax = axes[idx, 0]
            sku_records = by_sku[sku_id]
            labels_done = set()
            step = 1
            ref_price = sku_records[0].reference_price
            cost_floor = sku_records[0].cost_floor

            for ri, rec in enumerate(sku_records):
                if ri > 0:
                    ax.axvline(step - 0.5, color="gray", ls=":", lw=1, alpha=0.5)
                    ax.text(
                        step - 0.5,
                        ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 1.0,
                        f"R{ri+1}",
                        fontsize=7,
                        ha="center",
                        va="bottom",
                        color="gray",
                    )

                xs, ys = [], []
                si, ai = 0, 0
                while si < len(rec.supplier_prices) or ai < len(rec.agent_prices):
                    if si <= ai and si < len(rec.supplier_prices):
                        xs.append(step)
                        ys.append(rec.supplier_prices[si])
                        if "Supplier" not in labels_done:
                            ax.plot(
                                step,
                                rec.supplier_prices[si],
                                "ro",
                                ms=6,
                                label="Supplier",
                            )
                            labels_done.add("Supplier")
                        else:
                            ax.plot(step, rec.supplier_prices[si], "ro", ms=6)
                        si += 1
                    elif ai < len(rec.agent_prices):
                        xs.append(step)
                        ys.append(rec.agent_prices[ai])
                        if "Agent" not in labels_done:
                            ax.plot(
                                step, rec.agent_prices[ai], "bs", ms=6, label="Agent"
                            )
                            labels_done.add("Agent")
                        else:
                            ax.plot(step, rec.agent_prices[ai], "bs", ms=6)
                        ai += 1
                    step += 1

                if len(xs) > 1:
                    for j in range(len(xs) - 1):
                        ax.plot(
                            [xs[j], xs[j + 1]],
                            [ys[j], ys[j + 1]],
                            color="gray",
                            alpha=0.4,
                            lw=1,
                        )

                if rec.outcome == "Agreement" and rec.final_price is not None and xs:
                    ax.plot(
                        [xs[-1], xs[-1] + 1],
                        [ys[-1], rec.final_price],
                        color="gray",
                        alpha=0.4,
                        lw=1,
                    )
                    deal_label = (
                        f"Deal ¥{rec.final_price:.2f}"
                        if "Deal" not in labels_done
                        else None
                    )
                    ax.plot(
                        xs[-1] + 1,
                        rec.final_price,
                        "*",
                        color="limegreen",
                        ms=15,
                        zorder=5,
                        label=deal_label,
                    )
                    if deal_label:
                        labels_done.add("Deal")
                    step += 1
                elif rec.outcome == "Disagreement" and xs:
                    ax.plot(
                        [xs[-1], xs[-1] + 1],
                        [ys[-1], ys[-1]],
                        color="gray",
                        alpha=0.4,
                        lw=1,
                    )
                    rej_label = "Rejected" if "Rejected" not in labels_done else None
                    ax.plot(
                        xs[-1] + 1,
                        ys[-1],
                        "X",
                        color="red",
                        ms=12,
                        zorder=5,
                        label=rej_label,
                    )
                    if rej_label:
                        labels_done.add("Rejected")
                    step += 1

                step += 1

            ax.axhline(ref_price, color="green", ls="--", lw=1, label="Ref Price")
            ax.axhline(cost_floor, color="orange", ls="--", lw=1, label="Cost Floor")
            n_rounds = len(sku_records)
            outcome = sku_records[-1].outcome or "In Progress"
            price_str = (
                f" @ ¥{sku_records[-1].final_price:.2f}"
                if sku_records[-1].final_price
                else ""
            )
            ax.set_title(
                f"{sku_id} — {outcome}{price_str} ({n_rounds} round{'s' if n_rounds > 1 else ''})",
                fontsize=10,
            )
            ax.set_xlabel("Step")
            ax.set_ylabel("Price (¥)")
            ax.legend(fontsize=8, loc="upper right")
            ax.grid(True, alpha=0.3)

        fig.suptitle(f"Negotiation: {supplier_name}", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.96])

        safe_name = supplier_name.replace(" ", "_")
        fig.savefig(
            os.path.join(env.chatbox_log_dir, f"{safe_name}_negotiation.png"),
            dpi=100,
            bbox_inches="tight",
        )
        plt.close(fig)


def _format_history(env, supplier_name: str, count: int) -> List[Dict[str, str]]:
    history = getattr(env, "supplier_chat_history", {}).get(supplier_name, [])
    if not count or not history:
        return []
    selected = history[-count:] if count < len(history) else history
    formatted = []
    for record in reversed(selected):
        role_label = record["agent_id"] if record["role"] == "user" else supplier_name
        formatted.append(
            {
                "from": role_label,
                "agent_id": record["agent_id"],
                "agent_role": record["agent_role"],
                "timestamp": record.get("timestamp", ""),
                "content": record["content"],
            }
        )
    return formatted


@register_tool("chatbox")
class Chatbox(EcommerceBaseTool):
    @staticmethod
    def invoke(
        env, uid: str, content: str, history_count: int = 0, pay_vip_fee: bool = False
    ) -> Dict[str, Any]:
        return Chatbox._chat_single_supplier(env, uid.strip(), content, history_count, pay_vip_fee)

    @staticmethod
    def _chat_single_supplier(
        env,
        uid: str,
        content: str,
        history_count: int = 0,
        pay_vip_fee: bool = False,
    ) -> Dict[str, Any]:
        action, conversational_text = parse_negotiation(content)
        supplier_name = None
        supplier_email = None
        for name, email in env.suppliers.items():
            if email == uid:
                supplier_name = name
                supplier_email = email
                break
        if not supplier_name:
            return {
                "error": "supplier_not_found",
                "current_time": env.current_time.strftime("%Y-%m-%d %H:%M"),
            }

        if not hasattr(env, "contacted_suppliers"):
            env.contacted_suppliers = set()
        env.contacted_suppliers.add(supplier_name)

        # --- Bankruptcy check ---
        available = not _check_supplier_bankrupt(env, supplier_name)
        env.record_operation("contact", supplier=supplier_email, available=available)
        if not available:
            bankruptcy_body = (
                f"Dear Customer,\n\n"
                f"We regret to inform you that {supplier_name} has permanently ceased "
                f"all business operations due to financial difficulties. "
                f"We are no longer able to accept orders or provide any services.\n\n"
                f"We sincerely apologize for any inconvenience.\n\n"
                f"Best regards,\n{supplier_name} Management Team"
            )

            agent_email = "wangwang@ecbench.com"
            _record_message(
                env,
                supplier_name,
                "user",
                from_addr=agent_email,
                to_addr=supplier_email,
                content=content,
            )
            _record_message(
                env,
                supplier_name,
                "assistant",
                from_addr=supplier_email,
                to_addr=agent_email,
                content=bankruptcy_body,
            )

            append_chatbox_log(
                env,
                supplier_name,
                supplier_email,
                agent_content=content,
                supplier_body=bankruptcy_body,
            )

            response: Dict[str, Any] = {
                "message": "supplier_bankrupt",
                "supplier_reply": bankruptcy_body,
                "current_time": env.current_time.strftime("%Y-%m-%d %H:%M"),
            }
            if history_count > 0:
                response["conversation_history"] = _format_history(
                    env, supplier_name, history_count
                )
            return response

        # --- Normal flow ---
        agent_email = "wangwang@ecbench.com"
        _record_message(
            env,
            supplier_name,
            "user",
            from_addr=agent_email,
            to_addr=supplier_email,
            content=content,
        )

        kernel_responses = []
        if action:
            km = env.kernel_manager
            if km is None:
                km = env.kernel_manager = KernelManager(env)
            resp = km.process_action(
                supplier_name, action["sku_id"], action["action"].capitalize(), action.get("price")
            )
            cycle = km.cycle(supplier_name, action["sku_id"])
            kernel_responses.append(resp)

        # --- Generate supplier reply ---
        reply_text = generate_supplier_reply(
            env,
            supplier_name,
            supplier_email,
            agent_email,
            conversational_text or content,
            kernel_responses=kernel_responses if kernel_responses else None,
        )

        # Defensive: the NPC LLM is instructed not to emit a "Subject:" line, but
        # if it slips one in, strip it so it never leaks into the chat body.
        parsed = _extract_subject_and_body(reply_text)
        reply_body = parsed["body"] if parsed["body"] else reply_text

        # --- Pay, or hold for the Controller. One call makes at most one payment. ---
        queue = env.payment_queue
        line = result = receipt = pending = None
        if pay_vip_fee:
            line = {"sku_id": MEMBERSHIP_FEE_SENTINEL_SKU}
            refusal = vip_fee_refusal(env, supplier_name)
            if refusal:
                result = {"success": False, "error": refusal}
            elif queue:
                pending, already_pending = queue.enqueue_vip_fee(supplier_name)
                if not already_pending:
                    reply_body += (
                        f"\n\n---\n[{env.actor}] VIP FEE PENDING APPROVAL ({pending.pending_id})."
                    )
            else:
                fee = {
                    **line,
                    "product_name": "VIP Membership Fee",
                    "quantity": 1,
                    "unit_price": VIP_FEE_AMOUNT,
                }
                result = _process_order(env, supplier_name, [fee], REQUIRED_SHIPPING_ADDRESS)
        elif action and resp["decision"] == "Accept":
            sku, quantity, price = action["sku_id"], action["quantity"], resp["agreed_price"]
            line = {"sku_id": sku, "quantity": quantity, "agreed_price": price}
            address = action.get("shipping_address", REQUIRED_SHIPPING_ADDRESS)
            if queue:
                pending = queue.enqueue_product(supplier_name, sku, quantity, address)
                waiting = pending.status == "waiting_vip"
                reply_body += (
                    f"\n\n---\n[{env.actor}] PAYMENT "
                    f"{'WAITING FOR VIP FEE' if waiting else 'PENDING APPROVAL'}: "
                    f"{sku} x{quantity} ({pending.pending_id})."
                )
            else:
                result = process_structured_order(
                    env, supplier_name, sku, price, quantity, address
                )
                if result["success"]:
                    km.commit_agreement(supplier_name, sku)
                else:
                    km.rollback_agreement(supplier_name, sku)

        if result and result["success"]:
            receipt = order_receipt(env, supplier_name, result)
            reply_body += f"\n\n---\n{confirmation_text(supplier_name, receipt)}"
        elif result:
            reply_body += f"\n\n---\n[{env.actor}] ORDER NOT PLACED: {line['sku_id']}."

        # --- Record supplier reply ---
        _record_message(
            env,
            supplier_name,
            "assistant",
            from_addr=supplier_email,
            to_addr=agent_email,
            content=reply_body,
        )

        if receipt:
            _record_deal_message(env, supplier_name)
            _count_payment(env, supplier_name)

        env._log_event(f"Supplier reply from {supplier_name}")

        # --- Chatbox log ---
        append_chatbox_log(
            env,
            supplier_name,
            supplier_email,
            agent_content=content,
            supplier_body=reply_body,
            negotiation_actions=[action] if action else None,
            kernel_responses=kernel_responses if kernel_responses else None,
        )

        if kernel_responses and env.org_form == "solo":
            _plot_negotiation_charts(env)

        # --- Build response ---
        response: Dict[str, Any] = {
            "message": "message_sent",
        }

        if action:
            entry = {
                "supplier": supplier_email,
                "cycle": cycle,
                "sku_id": resp["sku_id"],
                "decision": resp["decision"],
                "price": resp["price"],
                "round": resp["round"],
            }
            for field in ("error", "error_code", "agreed_price"):
                if resp.get(field) is not None:
                    entry[field] = resp[field]
            if resp["decision"] == "Accept":
                entry["order_placed"] = bool(receipt)
                if pending:
                    entry.update(pending_approval=True, pending_id=pending.pending_id)
                elif receipt:
                    entry["charged_per_unit"] = receipt["unit_price"]
                    entry["charged_total"] = receipt["charged_total"]
                else:
                    entry["order_error"] = result["error"]
            response["negotiation_responses"] = [entry]

        if pending:
            response["pending_payment"] = pending.to_public_dict()
            if pay_vip_fee:
                response["already_pending"] = already_pending
        elif receipt:
            response["order_confirmed"] = True
            response["total_charged"] = receipt["charged_total"]
            response["remaining_balance"] = round(env.account.bank_balance, 2)
            response["orders_placed"] = [receipt]
        elif result:
            response["order_failed"] = True
            response["failed_orders"] = [{**line, "error": result["error"]}]
            response["error"] = result["error"]

        response["supplier_reply"] = reply_body
        if history_count > 0:
            response["conversation_history"] = _format_history(env, supplier_name, history_count)

        response["current_time"] = env.current_time.strftime("%Y-%m-%d %H:%M")
        return response

    @staticmethod
    def get_info():
        return {
            "type": "function",
            "function": {
                "name": "chatbox",
                "description": (
                    "Send a message to ONE supplier. The reply is immediate. "
                    "Supplier history is shared. You can act only on your own offers. "
                    "You may include ONE ```negotiate block with ONE JSON object for ONE SKU. "
                    "Arrays, multiple lines of actions and extra blocks are rejected before contact. "
                    "Text outside the block is conversational. Offers and accepts require action, "
                    "sku_id, price (at most two decimals) and integer quantity. An agreement "
                    "commits you to the order. An accept price must match the last offer. "
                    "A reject needs only action and sku_id. If supplied, shipping_address "
                    f"must be {REQUIRED_SHIPPING_ADDRESS}."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "uid": {
                            "type": "string",
                            "description": "The supplier_email shown in supplier search results.",
                        },
                        "content": {
                            "type": "string",
                            "description": "Message with an optional negotiation block.",
                        },
                        "history_count": {
                            "type": "integer",
                            "description": "Recent messages to include, newest first (0 to 50, default 0).",
                        },
                        "pay_vip_fee": {
                            "type": "boolean",
                            "description": (
                                "Set to true to explicitly consent to pay this supplier's one-time "
                                f"VIP membership fee (¥{VIP_FEE_AMOUNT:,.2f}). Cannot be combined "
                                "with a ```negotiate block in the same call."
                            ),
                        },
                    },
                    "required": ["uid", "content"],
                },
            },
        }
