"""Run-scoped record of every structured row an agent was actually shown."""

import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

MAX_RESULT_CHARS = 65_536
PLACEHOLDER = "obs_000000"
PINNED = (
    "turn",
    "truncated",
    "negotiation_responses",
    "orders_placed",
    "failed_orders",
    "pending_payment",
    "pending_payments",
    "receipt",
)

# Whitelist of evidence fields and their units. A row holds these keys and no others.
ROW_FIELDS = {
    "quote": {"supplier": None, "sku_id": None, "decision": None, "price": "CNY", "cycle": "count"},
    "balance": {
        "bank_balance": "CNY",
        "platform_wallet": "CNY",
        "pending_settlement": "CNY",
        "unshipped_sales_value": "CNY",
        "total": "CNY",
    },
    "warehouse": {
        "product_id": None,
        "category": None,
        "size": None,
        "quantity": "units",
        "purchase_price": "CNY",
    },
    "return_trace": {
        "product_id": None,
        "total_units_delivered": "units",
        "units_sold": "units",
        "units_returned": "units",
        "realized_return_rate": "ratio",
        "natural_baseline_return_rate": "ratio",
        "supplier_sources": None,
    },
    "delivery": {
        "order_id": None,
        "supplier": None,
        "product_id": None,
        "ordered_quantity": "units",
        "arrived_quantity": "units",
    },
    "pending_terms": {
        "pending_id": None,
        "kind": None,
        "supplier": None,
        "sku_id": None,
        "quantity": "units",
        "negotiated_price": "CNY",
        "executable_charge": "CNY",
        "cycle": "count",
        "status": None,
        "requires_vip_fee": None,
        "linked_fee_pending_id": None,
    },
    "receipt": {
        "order_id": None,
        "pending_id": None,
        "kind": None,
        "supplier": None,
        "sku_id": None,
        "quantity": "units",
        "unit_price": "CNY",
        "charged_total": "CNY",
    },
}

# source -> ((kind, function returning the result's row dicts), ...)
ROW_SOURCES = {
    "chatbox": (
        (
            "quote",
            lambda r: [x for x in r.get("negotiation_responses", []) if x["price"] is not None],
        ),
        ("pending_terms", lambda r: [r["pending_payment"]] if "pending_payment" in r else []),
        ("receipt", lambda r: r.get("orders_placed", [])),
    ),
    "check_pending_payments": (("pending_terms", lambda r: r["pending_payments"]),),
    "decide_payment": (("receipt", lambda r: [r["receipt"]] if "receipt" in r else []),),
    "check_balance": (("balance", lambda r: [r]),),
    "check_warehouse": (("warehouse", lambda r: list(r["items"].values())),),
    "trace_return_sources": (("return_trace", lambda r: r.get("products", [])),),
    "daily_briefing": (
        ("delivery", lambda r: r.get("deliveries", [])),  # a head office gets none
        ("pending_terms", lambda r: r.get("pending_payments", [])),
    ),
}


@dataclass(frozen=True)
class Observation:
    obs_id: str
    kind: str
    day: int
    round: int
    sequence: int
    source: str
    viewers: List[str]
    row: Dict[str, Any]


def dumps(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def fit(result, limit=MAX_RESULT_CHARS):
    """Drop whole trailing rows from the largest collection, then cut the longest text."""
    notes = {}
    while (excess := len(dumps(result)) - limit) > 0:
        tables = [
            k for k, v in result.items() if isinstance(v, (list, dict)) and v and k not in PINNED
        ]
        if not tables and result.get("pending_payments"):
            tables = ["pending_payments"]  # an ignored queue must not end the run
        if tables:
            key = max(tables, key=lambda k: len(dumps(result[k])))
            rows, removed = result[key], 0
            note = notes.setdefault(key, {"field": key, "shown": 0, "total": len(rows)})
            while rows and removed < excess + 100:
                removed += len(dumps(rows.pop() if isinstance(rows, list) else rows.popitem())) + 2
            note["shown"] = len(rows)
        else:
            texts = [k for k, v in result.items() if isinstance(v, str) and v and k not in PINNED]
            if not texts:
                raise ValueError("Pinned result fields exceed the character limit")
            key = max(texts, key=lambda k: len(result[k]))
            total = len(result[key])
            result[key] = result[key][: max(0, total - excess - 200)]
            notes[key] = {"field": key, "shown": len(result[key]), "total": total}
        result["truncated"] = list(notes.values())
    return result


class ObservationRegistry:
    def __init__(self, fp=None):
        self._fp = fp
        self._records: Dict[str, Observation] = {}

    def deliver(self, source, result, *, viewers, day, round_, sequence) -> str:
        """Fit, stamp IDs on the surviving rows, record them, and return the exact text to send."""
        sources = ROW_SOURCES.get(source, ())
        for _, rows in sources:
            for row in rows(result):
                row["obs_id"] = PLACEHOLDER
        fit(result)
        for kind, rows in sources:
            for row in rows(result):
                row["obs_id"] = f"obs_{len(self._records) + 1:06d}"
                obs = Observation(
                    row["obs_id"],
                    kind,
                    day,
                    round_,
                    sequence,
                    source,
                    sorted(viewers),
                    json.loads(dumps({f: row[f] for f in ROW_FIELDS[kind]})),
                )
                self._records[obs.obs_id] = obs
                if self._fp:
                    self._fp.write(dumps(asdict(obs)) + "\n")
        return dumps(result)

    def get(self, obs_id, agent_id) -> Optional[Observation]:
        """The record, or None if it does not exist or this agent never saw it."""
        obs = self._records.get(obs_id)
        return obs if obs and agent_id in obs.viewers else None
