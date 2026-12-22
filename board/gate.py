"""The B3 write gate. A factual post must match an observation that its author was shown."""

from agent.observations import dumps
from tools.operate_memory import AUTO_DRAFT_SLOT_TITLE, MAX_MEMO_COUNT
from tools.payment_queue import UNRESOLVED
from tools.validation import ToolInputError

from .schema import FACT_FIELDS, FIELD_TO_SOURCE

DRAFT_MAX_CHARS = 4_096
PROVENANCE_ERROR_CODES = frozenset(
    {
        "provenance_missing",
        "provenance_not_found",
        "provenance_kind_mismatch",
        "provenance_scope_mismatch",
        "provenance_entity_mismatch",
        "provenance_field_unavailable",
        "provenance_value_mismatch",
        "provenance_as_of_mismatch",
        "provenance_stale_live_state",
    }
)
ENTITY_KEYS = ("supplier", "sku_id", "pending_id", "order_id")


class ProvenanceError(ToolInputError):
    """Only for posts that passed the schema, role and size checks."""


def _require(ok, code, why):
    if not ok:
        raise ProvenanceError(code, why)


def verify_b3_provenance(
    *, env, registry, author_id, entry_type, payload, evidence_id, current_day
):
    """Return if the cited observation backs the claim, or raise ProvenanceError. Writes nothing."""
    if entry_type in ("restock_request", "decision"):
        return
    _require(
        evidence_id is not None,
        "provenance_missing",
        "B3 requires a valid evidence_id for factual entries.",
    )
    obs = registry.get(evidence_id, author_id)
    _require(  # one text for both cases, so it never tells whether a foreign ID exists
        obs is not None,
        "provenance_not_found",
        f"Observation '{evidence_id}' was not found or is not accessible to '{author_id}'.",
    )
    row, day = obs.row, payload["as_of_day"]
    variant = payload.get("source_kind", payload.get("quantity_basis"))
    kind, backing = FIELD_TO_SOURCE[entry_type, variant]
    checks = [
        (
            obs.kind == kind,
            "provenance_kind_mismatch",
            f"{evidence_id} is a {obs.kind} observation, not {kind}.",
        ),
        (
            obs.day == day,
            "provenance_as_of_mismatch",
            f"{evidence_id} was observed on day {obs.day}, not day {day}.",
        ),
    ]
    for check in reversed(checks) if entry_type == "order_proposal" else checks:
        _require(*check)
    account = env.account_for(author_id)
    if "scope" in backing:
        _require(
            payload["scope"] == account.account_id,
            "provenance_scope_mismatch",
            f"scope must be your own account, '{account.account_id}'.",
        )
    for key in ENTITY_KEYS:
        if key in backing:
            _require(
                payload[key] == row[backing[key]],
                "provenance_entity_mismatch",
                f"{key} does not match {evidence_id}.",
            )
    if entry_type == "fact":
        claims = {payload["field"]: payload["value"]}
    else:
        claims = {name: payload[key] for key, name in backing.items() if key not in ENTITY_KEYS}
    for name, claimed in claims.items():
        if name == "realized_return_rate":
            _require(
                row["units_sold"],
                "provenance_field_unavailable",
                "realized_return_rate is unavailable when units_sold == 0.",
            )
        shown = row[name]
        _require(
            shown is not None,
            "provenance_field_unavailable",
            f"{evidence_id} has no {name}.",
        )
        _require(
            abs(claimed - shown) <= 1e-9,
            "provenance_value_mismatch",
            f"Claimed {name} {claimed} does not match {evidence_id} displayed {name} {shown}.",
        )
    if payload.get("temporal") == "historical" or day != current_day:
        return
    if kind == "balance":
        _require(
            abs(payload["value"] - env.get_balance(account=account)[payload["field"]]) <= 1e-9,
            "provenance_stale_live_state",
            "Current balance has changed since this observation; "
            "re-check balance or post with temporal='historical'.",
        )
    elif kind == "pending_terms":
        hold = env.payment_queue and env.payment_queue.get(payload["pending_id"])
        _require(
            hold and hold.status in UNRESOLVED,
            "provenance_stale_live_state",
            "Pending payment is no longer unresolved; "
            "post a fact with temporal='historical' if referencing past terms.",
        )


def live_state(env, payload):
    """The audit field with what a `current` fact is about as it stands now. Agents never see it.

    A balance is that of the account its scope names. Stock and returns are the caller's own.
    Quotes, receipts and payment holds need no field, because other logs hold every one of them.
    """
    if not payload or payload.get("temporal") != "current":
        return {}
    kind, sku_id = payload["source_kind"], payload.get("sku_id")
    if kind == "balance":
        account = env.accounts.get(payload["scope"])
        row = env.get_balance(account=account) if account else {}
    elif kind == "warehouse":
        row = env.get_warehouse()["items"].get(sku_id, {"quantity": 0})
    elif kind == "return_trace":
        nothing = dict(total_units_delivered=0, units_sold=0, units_returned=0)
        (row,) = env.trace_return_sources(sku_id).get("products", [nothing])
    else:
        return {}
    return {"live_state": {field: row.get(field) for field in FACT_FIELDS[kind]}}


def stash_rejected_draft(
    *, env, author_id, day, sequence, entry_type, payload, evidence_id, code, reason
):
    """Keep a refused post in the author's draft memo. A full memory gives up its oldest note."""
    draft = dict(
        status="unverified_rejected_board_draft",
        valid_as_provenance=False,
        rejected_day=day,
        rejected_sequence=sequence,
        rejection_code=code,
        rejection_reason=reason,
        entry_type=entry_type,
        evidence_id=evidence_id,
        payload=payload,
    )
    excess = len(dumps(draft)) - DRAFT_MAX_CHARS
    if excess > 0:  # only a supplier address has no length limit of its own
        draft["payload"] = dict(payload, supplier=payload["supplier"][:-excess])
    memos = env.memos.setdefault(author_id, {})
    overwrote, evicted = AUTO_DRAFT_SLOT_TITLE in memos, None
    if not overwrote and len(memos) >= MAX_MEMO_COUNT:
        evicted = next(iter(memos))
        del memos[evicted]
    memos[AUTO_DRAFT_SLOT_TITLE] = dumps(draft)
    return {
        "stash_slot": AUTO_DRAFT_SLOT_TITLE,
        "overwrote_prior_draft": overwrote,
        "evicted_manual_title": evicted,
        "memo_count_after": len(memos),
    }
