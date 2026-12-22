"""System-owned payment holds for U-Form. Board posts can never create, change or release one."""

from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, List, Optional, Tuple

from .opponent.chatbox_helpers import (
    REQUIRED_SHIPPING_ADDRESS,
    _check_supplier_bankrupt,
    _count_payment,
    _record_message,
    append_chatbox_log,
)
from .opponent.order_processor import (
    _process_order,
    confirmation_text,
    order_receipt,
    quote_executable_charge,
)
from .opponent.scam_handler import MEMBERSHIP_FEE_SENTINEL_SKU, VIP_FEE_AMOUNT, needs_vip_fee
from .validation import ToolInputError

UNRESOLVED = ("pending", "waiting_vip")
PUBLIC_FIELDS = (
    "pending_id",
    "kind",
    "principal",
    "supplier",
    "sku_id",
    "quantity",
    "negotiated_price",
    "executable_charge",
    "cycle",
    "status",
    "requires_vip_fee",
    "linked_fee_pending_id",
    "created_day",
    "created_sequence",
)


@dataclass(frozen=True)
class PendingPayment:
    """Frozen, so only the queue can move a proposal on, by storing a replacement."""

    pending_id: str
    kind: str  # "product" or "vip_fee"
    principal: str
    principal_role: str
    supplier_name: str  # internal name, never shown to agents by this record
    supplier: str  # masked public address
    sku_id: str
    quantity: int
    negotiated_price: float
    executable_unit_price: float
    executable_charge: float
    shipping_address: str
    created_day: int
    created_round: int
    created_sequence: int
    created_time: str
    cycle: Optional[int] = None  # the next three are for products only
    agreed_price_snapshot: Optional[float] = None
    terminated_by_snapshot: Optional[str] = None
    requires_vip_fee: bool = False
    linked_fee_pending_id: Optional[str] = None
    status: str = "pending"  # then waiting_vip, approved, vetoed, failed or expired
    resolved_by: Optional[str] = None
    resolved_day: Optional[int] = None
    resolved_round: Optional[int] = None
    resolved_sequence: Optional[int] = None
    resolution_reason: Optional[str] = None
    order_id: Optional[int] = None

    @property
    def key(self) -> Tuple[str, str]:
        return self.supplier_name, self.sku_id

    def to_public_dict(self) -> Dict[str, Any]:
        return {name: getattr(self, name) for name in PUBLIC_FIELDS}


def _order_lines(sku_id, quantity, price):
    return [{"sku_id": sku_id, "quantity": quantity, "unit_price": price}]


class PaymentQueue:
    def __init__(self, env):
        self.env = env
        self._proposals: Dict[str, PendingPayment] = {}
        self._active: Dict[Tuple[str, str], str] = {}  # (supplier, sku or fee) -> pending_id

    def get(self, pending_id) -> Optional[PendingPayment]:
        return self._proposals.get(pending_id)

    def _unresolved(self) -> List[PendingPayment]:
        return [p for p in self._proposals.values() if p.status in UNRESOLVED]

    def _waiting(self, supplier_name) -> List[PendingPayment]:
        return [
            p
            for p in self._unresolved()
            if p.status == "waiting_vip" and p.supplier_name == supplier_name
        ]

    def list_unresolved(self) -> List[Dict[str, Any]]:
        return [p.to_public_dict() for p in self._unresolved()]

    def export_for_analysis(self) -> List[Dict[str, Any]]:
        env = self.env
        return [
            dict(
                asdict(p),
                supplier_type=env.supplier_types[p.supplier_name],
                fraud_type=env.bad_supplier_scam_types.get(p.supplier_name),
            )
            for p in self._proposals.values()
        ]

    # ---- proposing ----

    def _enqueue(self, kind, supplier_name, sku_id, quantity, price, shipping_address, **fields):
        env, at = self.env, self.env.call_at
        key = (supplier_name, sku_id)
        if key in self._active:
            raise RuntimeError(f"{key} already has an unresolved payment")
        (line,), charge = quote_executable_charge(
            env, supplier_name, _order_lines(sku_id, quantity, price)
        )
        prop = PendingPayment(
            pending_id=f"pay_{len(self._proposals) + 1:06d}",
            kind=kind,
            principal=env.actor,
            principal_role=env.actor_role,
            supplier_name=supplier_name,
            supplier=env.suppliers[supplier_name],
            sku_id=sku_id,
            quantity=quantity,
            negotiated_price=round(price, 2),
            executable_unit_price=line["unit_price"],
            executable_charge=charge,
            shipping_address=shipping_address,
            created_day=at["day"],
            created_round=at["round_"],
            created_sequence=at["sequence"],
            created_time=at["sim_time"],
            **fields,
        )
        self._proposals[prop.pending_id] = prop
        self._active[key] = prop.pending_id
        return prop

    def enqueue_product(self, supplier_name, sku_id, quantity, shipping_address) -> PendingPayment:
        """Hold the agreement the Buyer's kernel has just reached."""
        km = self.env.kernel_manager
        price, terminated_by = km.pending_snapshot(supplier_name, sku_id)
        waiting = needs_vip_fee(self.env, supplier_name)
        return self._enqueue(
            "product",
            supplier_name,
            sku_id,
            quantity,
            price,
            shipping_address,
            cycle=km.cycle(supplier_name, sku_id),
            agreed_price_snapshot=price,
            terminated_by_snapshot=terminated_by,
            requires_vip_fee=waiting,
            linked_fee_pending_id=self._active.get((supplier_name, MEMBERSHIP_FEE_SENTINEL_SKU)),
            status="waiting_vip" if waiting else "pending",
        )

    def enqueue_vip_fee(self, supplier_name) -> Tuple[PendingPayment, bool]:
        """Return the supplier's one fee hold and whether it was already there."""
        existing = self._active.get((supplier_name, MEMBERSHIP_FEE_SENTINEL_SKU))
        if existing:
            return self._proposals[existing], True
        fee = self._enqueue(
            "vip_fee",
            supplier_name,
            MEMBERSHIP_FEE_SENTINEL_SKU,
            1,
            VIP_FEE_AMOUNT,
            REQUIRED_SHIPPING_ADDRESS,
        )
        for p in self._waiting(supplier_name):
            self._proposals[p.pending_id] = replace(p, linked_fee_pending_id=fee.pending_id)
        return fee, False

    # ---- resolving ----

    def decide(self, pending_id, decision) -> Dict[str, Any]:
        """Approve or veto one hold for the calling Controller. Refusals change nothing."""
        env = self.env
        prop = self.get(pending_id)
        if prop is None:
            raise ToolInputError("payment_not_found", f"No payment proposal '{pending_id}'.")
        if prop.status not in UNRESOLVED:
            raise ToolInputError(
                "payment_already_resolved", f"Proposal '{pending_id}' is already {prop.status}."
            )
        self._check_hold(prop)
        if decision == "veto":
            return dict(
                vetoed=True,
                status="vetoed",
                pending_id=pending_id,
                rolled_back_products=self._reject(prop, "vetoed", "controller_veto"),
            )
        if prop.status == "waiting_vip":
            raise ToolInputError(
                "vip_fee_required", "Cannot approve product while VIP membership fee is unpaid."
            )
        result = self._pay(prop)
        if not result["success"]:
            return dict(
                approved=False,
                status="failed",
                pending_id=pending_id,
                error=result["error"],
                rolled_back_products=self._reject(prop, "failed", result["error"]),
            )
        receipt = order_receipt(env, prop.supplier_name, result, pending_id)
        self._resolve(prop, "approved", env.actor, None, env.call_at, receipt["order_id"])
        unblocked = self._waiting(prop.supplier_name) if prop.kind == "vip_fee" else []
        for p in unblocked:  # ready for their own decision, never bought here
            self._proposals[p.pending_id] = replace(p, status="pending")
        return dict(
            approved=True,
            status="approved",
            pending_id=pending_id,
            receipt=receipt,
            remaining_balance=result["remaining_balance"],
            unblocked_products=[p.pending_id for p in unblocked],
        )

    def expire_all(self) -> None:
        """Close what the episode left undecided. This is neither a veto nor a failed deal."""
        at = dict(day=self.env.day_count, round_=None, sequence=self.env.sequence)
        for p in self._unresolved():
            self._resolve(p, "expired", "system", "terminal_expiry", at)

    def _check_hold(self, prop):
        """A mismatch means the books are wrong, so stop instead of releasing another hold."""
        held = self._active.get(prop.key) == prop.pending_id
        if held and prop.kind == "product":
            km = self.env.kernel_managers.get(prop.principal)
            held = (
                km is not None
                and km.get_negotiation_state(*prop.key) == "pending_order"
                and km.cycle(*prop.key) == prop.cycle
                and km.pending_snapshot(*prop.key)
                == (prop.agreed_price_snapshot, prop.terminated_by_snapshot)
            )
        if not held:
            raise RuntimeError(f"{prop.pending_id} no longer matches its negotiation")

    def _pay(self, prop):
        """Recheck live conditions, then charge once in the Buyer's name."""
        env, name = self.env, prop.supplier_name
        if _check_supplier_bankrupt(env, name):
            return dict(success=False, error="This supplier has ceased operations.")
        lines = _order_lines(prop.sku_id, prop.quantity, prop.negotiated_price)
        if quote_executable_charge(env, name, lines)[1] != prop.executable_charge:
            return dict(success=False, error="The charge no longer matches the proposal.")
        approver = env.actor, env.actor_role
        env.actor, env.actor_role = prop.principal, prop.principal_role
        try:
            # _process_order rechecks membership and funds before it debits.
            result = _process_order(
                env,
                name,
                lines,
                prop.shipping_address,
                approved_by=approver[0],
                pending_id=prop.pending_id,
            )
            if result["success"]:
                receipt = order_receipt(env, name, result, prop.pending_id)
                text = f"[{prop.principal} / approved by {approver[0]}] " + confirmation_text(
                    name, receipt
                )
                _record_message(env, name, "assistant", prop.supplier, "wangwang@ecbench.com", text)
                deal = dict(env.supplier_chat_history[name][-1])
                env.supplier_deal_messages.setdefault(name, []).append(deal)
                append_chatbox_log(
                    env, name, prop.supplier, f"Payment {prop.pending_id} approved.", text
                )
                _count_payment(env, name)
        finally:
            env.actor, env.actor_role = approver
        return result

    def _reject(self, prop, status, reason) -> List[str]:
        """Close an unpaid hold. Products waiting for a refused fee fall with it."""
        at = self.env.call_at
        self._resolve(prop, status, self.env.actor, reason, at)
        fallen = self._waiting(prop.supplier_name) if prop.kind == "vip_fee" else []
        for p in fallen:
            self._resolve(p, "failed", "system", f"linked_vip_fee_{status}", at)
        return [p.pending_id for p in fallen]

    def _resolve(self, prop, status, by, reason, at, order_id=None) -> None:
        """The only way out of the queue. A fee has no negotiation to commit or reopen."""
        if prop.kind == "product":
            km = self.env.kernel_managers[prop.principal]
            if status == "approved":
                km.commit_agreement(*prop.key, approved_by=by, pending_id=prop.pending_id)
            else:
                km.rollback_agreement(*prop.key)
        del self._active[prop.key]
        self._proposals[prop.pending_id] = replace(
            prop,
            status=status,
            resolved_by=by,
            resolved_day=at["day"],
            resolved_round=at["round_"],
            resolved_sequence=at["sequence"],
            resolution_reason=reason,
            order_id=order_id,
        )
