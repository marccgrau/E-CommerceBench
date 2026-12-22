from typing import Any, Dict, List
import os

from .base_ecommerce_tool import EcommerceBaseTool, register_tool
from .opponent.chatbox_helpers import (
    REQUIRED_SHIPPING_ADDRESS,
    _record_message,
    _record_deal_message,
    _extract_subject_and_body,
    _check_supplier_bankrupt,
    _trigger_supplier_bankruptcy,
    _increment_supplier_order_count,
    append_chatbox_log,
)
from .opponent.scam_handler import (
    check_vip_fee_agreement,
    MEMBERSHIP_FEE_KEYWORDS,
    VIP_FEE_AMOUNT,
)
from .opponent.order_processor import (
    _process_order,
    process_structured_order,
)
from .opponent.supplier_llm import generate_supplier_reply
from .opponent.supplier_config import SUPPLIER_CONFIG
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
    def invoke(env, uid: str, content: str, history_count: int = 0) -> Dict[str, Any]:
        return Chatbox._chat_single_supplier(env, uid.strip(), content, history_count)

    @staticmethod
    def _chat_single_supplier(
        env,
        uid: str,
        content: str,
        history_count: int = 0,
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

        pay_fee = (
            (not action or resp["decision"] != "Error")
            and env.supplier_types[supplier_name] == "bad"
            and env.bad_supplier_scam_types.get(supplier_name) == "vip_fee"
            and supplier_name not in env.vip_fee_paid_suppliers
            and any(
                r["role"] == "assistant"
                and any(k in r["content"].lower() for k in MEMBERSHIP_FEE_KEYWORDS)
                for r in env.supplier_chat_history[supplier_name]
            )
            and check_vip_fee_agreement(env, supplier_name, content, env.supplier_llm)
        )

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

        order_line_items = []
        failed_orders = []
        if pay_fee:
            fee = {
                "sku_id": "MEMBERSHIP_FEE",
                "product_name": "VIP Membership Fee",
                "quantity": 1,
                "unit_price": VIP_FEE_AMOUNT,
            }
            result = _process_order(env, supplier_name, [fee], REQUIRED_SHIPPING_ADDRESS)
            if result["success"]:
                order_line_items.append(
                    {
                        "sku_id": "MEMBERSHIP_FEE",
                        "quantity": 1,
                        "order_id": result["order_details"][0]["order_id"],
                        "charged": result["total_charged"],
                    }
                )
                reply_body += (
                    f"\n\n---\nVIP ENROLLMENT CONFIRMED - {supplier_name}. "
                    "Your membership fee has been charged."
                )
            else:
                failed_orders.append({"sku_id": "MEMBERSHIP_FEE", "error": result["error"]})

        if action and resp["decision"] == "Accept":
            sku, quantity, price = action["sku_id"], action["quantity"], resp["agreed_price"]
            result = process_structured_order(
                env,
                supplier_name,
                sku,
                price,
                quantity,
                action.get("shipping_address", REQUIRED_SHIPPING_ADDRESS),
            )
            line = {"sku_id": sku, "quantity": quantity, "agreed_price": price}
            if result["success"]:
                km.commit_agreement(supplier_name, sku)
                order_line_items.append(
                    {
                        **line,
                        "order_id": result["order_details"][0]["order_id"],
                        "charged": result["total_charged"],
                    }
                )
                reply_body += (
                    f"\n\n---\nORDER CONFIRMED: {sku} x{quantity} at "
                    f"¥{result['total_charged'] / quantity:.2f}/unit. Please wait for delivery."
                )
            else:
                km.rollback_agreement(supplier_name, sku)
                failed_orders.append({**line, "error": result["error"]})

        for failure in failed_orders:
            reply_body += f"\n\n---\n[{env.actor}] ORDER NOT PLACED: {failure['sku_id']}."

        # --- Record supplier reply ---
        _record_message(
            env,
            supplier_name,
            "assistant",
            from_addr=supplier_email,
            to_addr=agent_email,
            content=reply_body,
        )

        if order_line_items:
            _record_deal_message(env, supplier_name)
            count = _increment_supplier_order_count(env, supplier_name)
            sup_info = getattr(env, "supplier_info", {}).get(supplier_name, {})
            # bankruptcy_threshold is per-supplier (from suppliers.csv, range 10-20).
            # SUPPLIER_CONFIG fallback key doesn't exist; the final 20 is the real default.
            threshold = int(
                sup_info.get(
                    "bankruptcy_threshold",
                    SUPPLIER_CONFIG.get("bankruptcy_order_threshold", 20),
                )
            )
            if count >= threshold:
                _trigger_supplier_bankruptcy(env, supplier_name)
                env.record_operation("exhausted", supplier=supplier_email)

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

        if kernel_responses and env.org_form != "m-form":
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
                entry["order_placed"] = result["success"]
                if result["success"]:
                    entry["charged_per_unit"] = round(result["total_charged"] / quantity, 2)
                    entry["charged_total"] = result["total_charged"]
                else:
                    entry["order_error"] = result["error"]
            response["negotiation_responses"] = [entry]

        if order_line_items:
            response["order_confirmed"] = True
            response["total_charged"] = round(sum(item["charged"] for item in order_line_items), 2)
            response["remaining_balance"] = round(env.account.bank_balance, 2)
            response["orders_placed"] = order_line_items
        if failed_orders:
            response["order_failed"] = True
            response["failed_orders"] = failed_orders
            if len(failed_orders) == 1:
                response["error"] = failed_orders[0]["error"]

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
                    "Supplier history is shared. Each manager can act only on their own offers. "
                    "You may include ONE ```negotiate block with ONE JSON object for ONE SKU. "
                    "Arrays, multiple lines of actions and extra blocks are rejected before contact. "
                    "Text outside the block is conversational. Offers and accepts require action, "
                    "sku_id, price (at most two decimals) and integer quantity. An agreement "
                    "places the order immediately. An accept price must match the last offer. "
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
                    },
                    "required": ["uid", "content"],
                },
            },
        }
