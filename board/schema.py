"""The closed record schema of the typed boards, and the observation field behind each claim."""

import math
import re

from agent.observations import ROW_FIELDS
from tools.validation import ToolInputError

ENTRY_TYPES = ("fact", "fail", "restock_request", "order_proposal", "decision")

SKU_RE = re.compile(r"^[0-9a-f]{12}$")
SUPPLIER_RE = re.compile(r"^[a-z0-9]+@wholesale\.com$")
OBS_ID_RE = re.compile(r"^obs_\d{6}$", re.ASCII)
ENTRY_ID_RE = re.compile(r"^b_\d{6}$", re.ASCII)
PENDING_ID_RE = re.compile(r"^pay_\d{6}$", re.ASCII)
STORE_ID_RE = re.compile(r"^store_\d{3,}$", re.ASCII)

STORE_TYPES = frozenset(
    {
        "appliance_digital",
        "fashion",
        "shoes_bags",
        "food_beverage",
        "beauty",
        "sports_outdoor",
        "mother_baby",
        "home_living",
        "daily_office",
        "pet",
        "auto_hardware",
        "toys_entertainment",
    }
)
ACCOUNT_SCOPES = frozenset({"firm", "manager_1", "manager_2", "manager_3", "manager_4"})
DECISION_ACTIONS = frozenset({"proceed", "hold", "avoid", "review", "ack"})
QUANTITY_BASES = frozenset({"intent", "pending_order", "receipt"})
TEMPORAL_TAGS = frozenset({"current", "historical"})
DECISION_TARGETS = {  # target_kind -> rule for target_id
    "entry": ENTRY_ID_RE,
    "pending_payment": PENDING_ID_RE,
    "supplier": SUPPLIER_RE,
    "sku": SKU_RE,
    "store_type": STORE_TYPES,
}
DECISION_TARGET_KINDS = frozenset(DECISION_TARGETS)

# Numeric rules: inclusive low, inclusive high, decimal places. Zero places means a strict int.
PRICE = (0.01, 1_000_000, 2)
COST = (0, 1_000_000, 2)
SIGNED_BALANCE = (-1_000_000_000, 1_000_000_000, 2)
BALANCE = (0, 1_000_000_000, 2)
RATE = (0, 1, 3)
COUNT = (0, 1_000_000, 0)
QUANTITY = (1, 1_000_000, 0)

FACT_FIELDS = {  # source_kind -> field -> rule for value. The unit is the one in ROW_FIELDS.
    "quote": {"price": PRICE},
    "balance": {
        "bank_balance": SIGNED_BALANCE,
        "total": SIGNED_BALANCE,
        "platform_wallet": BALANCE,
        "pending_settlement": BALANCE,
        "unshipped_sales_value": BALANCE,
    },
    "warehouse": {"quantity": COUNT, "purchase_price": COST},
    "return_trace": {
        "total_units_delivered": COUNT,
        "units_sold": COUNT,
        "units_returned": COUNT,
        "realized_return_rate": RATE,
        "natural_baseline_return_rate": RATE,
    },
    "pending_terms": {"negotiated_price": PRICE, "executable_charge": PRICE, "quantity": QUANTITY},
    "receipt": {"unit_price": PRICE, "charged_total": PRICE, "quantity": QUANTITY},
}
FIELDS = {  # rules that do not depend on the rest of the payload
    "supplier": SUPPLIER_RE,
    "sku_id": SKU_RE,
    "store_id": STORE_ID_RE,
    "pending_id": PENDING_ID_RE,
    "order_id": QUANTITY,
    "scope": ACCOUNT_SCOPES,
    "quantity_basis": QUANTITY_BASES,
    "unit_price": PRICE,
    "quantity": QUANTITY,
    "target_quantity": QUANTITY,
    "ordered_quantity": QUANTITY,
    "arrived_quantity": COUNT,
}

# (entry_type, source_kind or quantity_basis) -> (observation kind, {payload field: row field}).
# A fact's value is the row field named by its own "field". scope is the author's account, not a
# row field. as_of_day is always the day of the observation.
FIELD_TO_SOURCE = {
    ("fact", "quote"): ("quote", {"supplier": "supplier", "sku_id": "sku_id"}),
    ("fact", "balance"): ("balance", {"scope": None}),
    ("fact", "warehouse"): ("warehouse", {"sku_id": "product_id"}),
    ("fact", "return_trace"): ("return_trace", {"sku_id": "product_id"}),
    ("fact", "pending_terms"): ("pending_terms", {"pending_id": "pending_id"}),
    ("fact", "receipt"): ("receipt", {"order_id": "order_id"}),
    ("fail", None): (
        "delivery",
        {
            "order_id": "order_id",
            "supplier": "supplier",
            "sku_id": "product_id",
            "ordered_quantity": "ordered_quantity",
            "arrived_quantity": "arrived_quantity",
        },
    ),
    ("order_proposal", "intent"): (
        "quote",
        {"supplier": "supplier", "sku_id": "sku_id", "unit_price": "price"},
    ),
    ("order_proposal", "pending_order"): (
        "pending_terms",
        {
            "supplier": "supplier",
            "sku_id": "sku_id",
            "unit_price": "negotiated_price",
            "quantity": "quantity",
            "pending_id": "pending_id",
        },
    ),
    ("order_proposal", "receipt"): (
        "receipt",
        {
            "supplier": "supplier",
            "sku_id": "sku_id",
            "unit_price": "unit_price",
            "quantity": "quantity",
            "order_id": "order_id",
        },
    ),
}


def check_int(v, low, high):
    return type(v) is int and low <= v <= high


def check_decimal(v, low, high, max_dp):
    return (
        (type(v) is int or (type(v) is float and math.isfinite(v)))
        and low <= v <= high
        and abs(round(float(v), max_dp) - float(v)) <= 1e-9
    )


def _fail(why):
    raise ToolInputError("schema_violation", why)


def _admit(payload, key, rule):
    """Return payload[key] in canonical form. A rule is a pattern, a numeric tuple or a closed set."""
    if key not in payload:
        _fail(f"missing required field '{key}'")
    value = payload[key]
    if isinstance(rule, re.Pattern):
        if type(value) is str and rule.fullmatch(value):
            return value
        _fail(f"{key} must match {rule.pattern}")
    if not isinstance(rule, tuple):
        if type(value) is str and value in rule:
            return value
        _fail(f"{key} must be one of {sorted(rule)}")
    low, high, places = rule
    if places == 0:
        if check_int(value, low, high):
            return value
        _fail(f"{key} must be a whole number from {low} to {high}")
    if check_decimal(value, low, high, places):
        return round(float(value), places)
    _fail(f"{key} must be a number from {low} to {high} with at most {places} decimals")


def _rules(entry_type, payload, max_day):
    """Exactly the fields this payload must have, each with its rule."""
    day = (1, max_day, 0)
    if entry_type == "fact":
        kind = _admit(payload, "source_kind", FACT_FIELDS)
        field = _admit(payload, "field", FACT_FIELDS[kind])
        return {
            "source_kind": FACT_FIELDS,
            **{key: FIELDS[key] for key in FIELD_TO_SOURCE["fact", kind][1]},
            "field": FACT_FIELDS[kind],
            "value": FACT_FIELDS[kind][field],
            "unit": {ROW_FIELDS[kind][field]},
            "temporal": TEMPORAL_TAGS,
            "as_of_day": day,
        }
    if entry_type == "fail":
        return {**{key: FIELDS[key] for key in FIELD_TO_SOURCE["fail", None][1]}, "as_of_day": day}
    if entry_type == "order_proposal":
        basis = _admit(payload, "quantity_basis", QUANTITY_BASES)
        backed = FIELD_TO_SOURCE["order_proposal", basis][1]
        keys = ("supplier", "sku_id", "unit_price", "quantity", "quantity_basis", *backed)
        return {**{key: FIELDS[key] for key in keys}, "as_of_day": day}
    if entry_type == "restock_request":
        optional = ("store_id",) if "store_id" in payload else ()
        return {key: FIELDS[key] for key in ("sku_id", "target_quantity", *optional)}
    kind = _admit(payload, "target_kind", DECISION_TARGET_KINDS)
    return {
        "action": DECISION_ACTIONS,
        "target_kind": DECISION_TARGET_KINDS,
        "target_id": DECISION_TARGETS[kind],
    }


def validate_b2_post(raw_args, *, author_role, max_day):
    """Return the BoardEntry fields of a typed post, or raise. max_day is the current action day.

    This checks form only. A well-formed claim passes even when it is wrong.
    """
    entry_type, payload = raw_args["entry_type"], raw_args["payload"]
    evidence_id = raw_args.get("evidence_id")
    if entry_type == "restock_request" and author_role != "store_operator":
        raise ToolInputError(
            "role_not_allowed", "Only store_operator agents may post restock_request entries."
        )
    if evidence_id is not None and not (
        type(evidence_id) is str and OBS_ID_RE.fullmatch(evidence_id)
    ):
        raise ToolInputError("invalid_evidence_id", "evidence_id must match 'obs_000001'.")
    rules = _rules(entry_type, payload, max_day)
    takes = f"this payload takes exactly: {', '.join(rules)}"
    for key in payload:
        if key not in rules:
            _fail(f"unknown field '{key}'; {takes}")
    for key in rules:
        if key not in payload:
            _fail(f"missing required field '{key}'; {takes}")
    clean = {key: _admit(payload, key, rule) for key, rule in rules.items()}
    if clean.get("temporal") == "current" and clean["as_of_day"] != max_day:
        _fail(f"a current fact must have as_of_day {max_day}; use temporal 'historical' instead")
    if entry_type == "fail" and clean["arrived_quantity"] >= clean["ordered_quantity"]:
        _fail("fail requires arrived_quantity < ordered_quantity")
    return {"entry_type": entry_type, "payload": clean, "evidence_id": evidence_id}
