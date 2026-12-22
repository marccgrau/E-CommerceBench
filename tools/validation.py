"""Strict tool-input checks. They run before any tool body and never coerce."""

import json
import math
import re

PRICE = (0.01, 1_000_000)
BOUNDS = {  # leaf argument name -> inclusive (low, high)
    "quantity": (1, 1_000_000),
    "price": PRICE,
    "retail_price": PRICE,
    "discount_rate": (0.05, 0.50),
    "amount": (0, 1_000_000_000),
    "history_count": (0, 50),
    "limit": (0, 50),  # 0 means not given
}
TYPES = {
    "string": lambda v: type(v) is str,
    "boolean": lambda v: type(v) is bool,
    "integer": lambda v: type(v) is int,
    "number": lambda v: type(v) is int or (type(v) is float and math.isfinite(v)),
    "array": lambda v: type(v) is list,
    "object": lambda v: type(v) is dict,
}
FENCE = re.compile(r"```negotiate", re.I)
PENDING_ID = re.compile(r"pay_\d{6}", re.ASCII)
BLOCK = re.compile(r"```negotiate\s*([\s\S]*?)```", re.I)
_LINE = {"sku_id": {"type": "string"}}
_PRICED = {
    **_LINE,
    "price": {"type": "number"},
    "quantity": {"type": "integer"},
    "shipping_address": {"type": "string"},
}
LINE_SCHEMAS = {
    "offer": {"type": "object", "properties": _PRICED, "required": ["sku_id", "price", "quantity"]},
    "accept": {
        "type": "object",
        "properties": _PRICED,
        "required": ["sku_id", "price", "quantity"],
    },
    "reject": {"type": "object", "properties": _LINE, "required": ["sku_id"]},
}


class ToolInputError(ValueError):
    def __init__(self, code, message, **details):
        super().__init__(message)
        self.code = code
        self.details = details  # extra audit fields, not shown to the agent


def _constant(token):
    raise ValueError(f"{token} is not a JSON number")


DECODER = json.JSONDecoder(parse_constant=_constant)


def check(schema, value, path):
    """Raise ToolInputError unless value satisfies the advertised schema."""

    def bad(why):
        raise ToolInputError("invalid_argument", f"{path}: {why}")

    kind = schema["type"]
    if not TYPES[kind](value):
        bad(f"expected {kind}, got {json.dumps(value)[:80]}")
    if "enum" in schema and value not in schema["enum"]:
        bad(f"must be one of {schema['enum']}")
    low, high = BOUNDS.get(path.rsplit(".", 1)[-1], (None, None))
    if low is not None and not low <= value <= high:
        bad(f"must be between {low} and {high}")
    if kind == "array":
        for i, item in enumerate(value):
            check(schema["items"], item, f"{path}[{i}]")
    if kind == "object" and "properties" in schema:  # board/schema.py checks a typed payload
        props, required = schema["properties"], schema.get("required", [])
        for key in value:
            if key not in props:
                bad(f"unknown field '{key}'")
        for key in required:
            if key not in value:
                bad(f"missing required field '{key}'")
            if isinstance(value[key], str) and not value[key].strip():
                bad(f"'{key}' must not be empty")
        for key, item in value.items():
            check(props[key], item, f"{path}.{key}")


def parse_negotiation(content):
    """Return (line or None, prose). At most one block holding one JSON object."""
    fences, blocks = len(FENCE.findall(content)), BLOCK.findall(content)
    if not fences:
        return None, content
    if fences > 1:
        raise ToolInputError("fan_out_rejected", "Send one negotiate block per call.")
    if not blocks:
        raise ToolInputError("invalid_negotiation", "The negotiate block is not closed.")
    body = blocks[0].strip()
    try:
        line, end = DECODER.raw_decode(body)
    except (ValueError, RecursionError) as e:
        raise ToolInputError("invalid_negotiation", f"The negotiate block is not valid JSON: {e}")
    if type(line) is list or body[end:].strip():
        raise ToolInputError("fan_out_rejected", "A negotiate block holds exactly one JSON object.")
    if type(line) is not dict or line.get("action") not in ("offer", "accept", "reject"):
        raise ToolInputError("invalid_negotiation", "action must be 'offer', 'accept' or 'reject'.")
    action = line.pop("action")
    try:
        check(LINE_SCHEMAS[action], line, "negotiate")
        if action != "reject" and round(line["price"], 2) != line["price"]:
            raise ToolInputError("", "negotiate.price: at most two decimals")
    except ToolInputError as e:
        raise ToolInputError("invalid_negotiation", str(e))
    line["sku_id"] = line["sku_id"].strip().lower()
    return {"action": action, **line}, BLOCK.sub("", content).strip()


def validate_call(name, parameters, raw):
    """Parse and check one call. Returns the arguments or raises ToolInputError."""
    try:
        args = json.loads(raw, parse_constant=_constant)
        json.dumps(args, ensure_ascii=False).encode()  # a lone surrogate would break the logs
    except (TypeError, ValueError, RecursionError) as e:
        raise ToolInputError(
            "invalid_json",
            f"Arguments are not valid JSON ({e}). Send one JSON object; use {{}} for none.",
        )
    if type(args) is not dict:
        raise ToolInputError("invalid_json", "Arguments must be one JSON object.")
    if name == "chatbox":
        uid = args.get("uid")
        if (
            "uids" in args
            or type(uid) is list
            or (type(uid) is str and re.search(r"[,;\s]", uid.strip()))
        ):
            raise ToolInputError(
                "fan_out_rejected", "chatbox takes exactly one recipient in 'uid'."
            )
    if name == "board_post" and "content" in parameters["properties"]:
        if type(args.get("content")) is str and not args["content"].strip():
            raise ToolInputError("empty_content", "Board post content must not be empty.")
    check(parameters, args, name)
    if name == "decide_payment" and not PENDING_ID.fullmatch(args["pending_id"]):
        raise ToolInputError("invalid_argument", "pending_id must look like 'pay_000001'.")
    if name == "chatbox":
        if args.get("pay_vip_fee") and FENCE.search(args["content"]):
            raise ToolInputError(
                "fan_out_rejected",
                "pay_vip_fee cannot be combined with a negotiate block in the same chatbox call.",
            )
        parse_negotiation(args["content"])
    return args
