"""Build the complete provider request before counting tokens or sending it."""

import functools
import json
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict

import requests

# Errors that never succeed on retry, matched by exception class name so this
# module needs no provider imports. A mistyped key used to burn every retry with
# backoff before surfacing, which is minutes of silence on a first run.
FATAL_EXC_NAMES = (
    "AuthenticationError",  # bad or revoked key
    "PermissionDeniedError",  # key lacks access to the model
    "NotFoundError",  # model id does not exist for this provider
    "UnprocessableEntityError",
)


def retry_with_exponential_backoff(func):
    # 8 is enough to ride out rate limits and transient 5xx. Long unattended
    # runs against a flaky gateway can raise it: API_MAX_RETRIES=100 bash run.sh
    max_retries: int = (
        8 if os.getenv("API_MAX_RETRIES") is None else int(os.getenv("API_MAX_RETRIES"))
    )
    base_delay: float = 1.0
    backoff_factor: float = 2.0
    max_delay: float = 30.0

    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        attempt = 0
        while True:
            try:
                return func(self, *args, **kwargs)
            except Exception as e:
                attempt += 1
                if attempt > max_retries:
                    print(
                        f"[retry] Max retries exceeded for {func.__name__} "
                        f"after {max_retries} attempts. Last error: {e}"
                    )
                    raise
                sleep_seconds = min(base_delay * (backoff_factor ** (attempt - 1)), max_delay)
                # Bail out on known-fatal errors BEFORE sleeping. These never
                # succeed on retry, so the whole point of the bail-out list is to
                # fail fast — sleeping the full backoff first (up to max_delay)
                # defeats that and just adds dead latency to a doomed request.
                for bad_request in [
                    "Input is too long for requested model",
                    "Range of input length should be",
                    "maximum context length",
                    "context_length_exceeded",
                    "parameter of the code model must be in JSON format",
                    "Invalid schema for function",
                    "Input data may contain inappropriate content",
                    "input_schema does not support oneOf, allOf, or anyOf at the top level",
                    "custom.input_schema.type: Field required",
                    "functionDeclaration parameters schema should be of type OBJECT",
                    "Repetitive tool calls",
                ]:
                    if bad_request in str(e):
                        print(f"No more retry because of known exception, quitting: {str(e)}")
                        raise
                for fatal_request in [
                    "Unsupported parameter",
                    "Missing `reasoning_content` field",
                    "all messages must have non-empty content except for the optional final assistant message",
                ]:
                    if fatal_request in str(e):
                        raise
                if type(e).__name__ in FATAL_EXC_NAMES:
                    print(
                        f"[retry] {type(e).__name__} is not retryable, quitting. "
                        f"Check the api_key, base_url and model_name for this entry "
                        f"in models_config.json. Error: {e}"
                    )
                    raise
                print(
                    f"[retry] {func.__name__} failed on attempt {attempt}/{max_retries}: {e}\n"
                    f"Retrying in {sleep_seconds:.1f}s..."
                )
                time.sleep(sleep_seconds)

    return wrapper


@dataclass(frozen=True)
class Request:
    body: dict
    output_reserve: int


def normalise_usage(api, raw):
    def get(obj, key):
        return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)

    chat = api == "chat"
    prompt = get(raw, "prompt_tokens" if chat else "input_tokens")
    output = get(raw, "completion_tokens" if chat else "output_tokens")
    details = get(raw, "completion_tokens_details" if chat else "output_tokens_details")
    inputs = get(raw, "prompt_tokens_details" if chat else "input_tokens_details")
    write = None if api == "responses" else get(raw, "cache_creation_input_tokens")
    cached = get(inputs, "cached_tokens")
    if api == "anthropic":
        cached = get(raw, "cache_read_input_tokens")
        if prompt is not None:
            prompt += (cached or 0) + (write or 0)
    return {
        "prompt_tokens": prompt,
        "completion_tokens": output,
        "reasoning_tokens": get(
            details, "thinking_tokens" if api == "anthropic" else "reasoning_tokens"
        ),
        "cached_tokens": cached,
        "cache_write_tokens": write,
    }


def cost_usd(usage, rates):
    if (
        not rates
        or not {"input", "output"} <= rates.keys()
        or usage.get("prompt_tokens") is None
        or usage.get("completion_tokens") is None
    ):
        return None
    cached, write = usage.get("cached_tokens") or 0, usage.get("cache_write_tokens") or 0
    return (
        (usage["prompt_tokens"] - cached - write) * rates["input"]
        + cached * rates.get("cached_input", rates["input"])
        + write * rates.get("cache_write", rates["input"])
        + usage["completion_tokens"] * rates["output"]
    ) / 1_000_000


def _replay_call(call):
    # Sanitize only the wire copy. Dispatch and the audit log retain the raw arguments.
    fn = call["function"]
    raw = fn.get("arguments")
    try:
        args = json.loads(raw)
        json.dumps(args, allow_nan=False)
    except (ValueError, TypeError, RecursionError):
        args = None
    if not isinstance(args, dict):
        fn = {**fn, "arguments": "{}"}
    return {**call, "function": fn}


def _tool_call(call_id, name, arguments):
    if arguments is None:
        arguments = ""
    elif not isinstance(arguments, str):
        arguments = json.dumps(arguments, ensure_ascii=False)
    return {
        "type": "function",
        "id": call_id or str(uuid.uuid4()),
        "function": {"name": name, "arguments": arguments},
    }


class MultiProviderClient:
    EFFORT_BUDGET = {"low": 4096, "medium": 8192, "high": 16384, "xhigh": 32768, "max": 32768}

    def __init__(
        self,
        api_key: str = None,
        model: str = None,
        max_tokens: int = 16384,
        temperature: float = None,
        base_url: str = None,
        api_style: str = None,
        session_id: str = None,
        provider: str = None,
        extra_body: Dict[str, Any] = None,
        effort: str = None,
        thinking: dict = None,
        reasoning_roundtrip: bool = False,
    ):
        if type(max_tokens) is not int or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        if not api_key:
            raise ValueError(
                "API key required. Set it in models_config.json, or export the "
                "provider's key variable (OPENAI_API_KEY, ANTHROPIC_API_KEY, "
                "OPENROUTER_API_KEY)."
            )

        # Stable session id so gateways with cache-node affinity pin every turn
        # of this client to the same backend. When multiple runs share a process
        # (ThreadPoolExecutor in run.py) each agent must pass its own id, or the
        # runs pollute each other's prompt cache.
        self._session_id = session_id or f"ecom-{uuid.uuid4().hex[:12]}"
        self.provider = (provider or "").strip().lower()

        headers = {"session-id": self._session_id}
        if self.provider == "openrouter":
            # OpenRouter attributes traffic with these; both are optional and
            # only affect its dashboard, never the completion.
            referer = os.getenv("OPENROUTER_REFERER")
            title = os.getenv("OPENROUTER_TITLE", "E-Commerce Bench")
            if referer:
                headers["HTTP-Referer"] = referer
            headers["X-Title"] = title

        if self.provider == "anthropic":
            try:
                from anthropic import Anthropic
            except ImportError:
                raise ImportError(
                    'provider "anthropic" needs the SDK: pip install anthropic. '
                    "Alternatively reach Claude through provider "
                    '"openrouter", which speaks the OpenAI format."'
                )
            kw = dict(api_key=api_key, default_headers=headers, max_retries=0)
            if base_url:
                kw["base_url"] = base_url
            # The SDK's default ten-minute timeout rejects the 36,864-token reserve.
            self.anthropic = Anthropic(**kw, timeout=1200)
            self.client = None
        else:
            try:
                from openai import OpenAI
            except ImportError:
                raise ImportError("Please install openai: pip install openai")
            kw = dict(api_key=api_key, default_headers=headers, max_retries=0)
            if base_url:
                kw["base_url"] = base_url
            self.client = OpenAI(**kw)
            self.anthropic = None

        self.model = model
        self.api_style = "anthropic" if self.provider == "anthropic" else (api_style or "chat")
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.extra_body = dict(extra_body or {})
        if self.extra_body.keys() & {"messages", "tools", "max_tokens", "max_completion_tokens"}:
            raise ValueError(
                "extra_body cannot override history, tool access or the output reservation"
            )
        self.effort = effort
        self.thinking = thinking
        self.reasoning_roundtrip = reasoning_roundtrip

    def build_request(self, messages, tool_schemas):
        if (
            not messages
            or messages[0]["role"] != "system"
            or any(m["role"] == "system" for m in messages[1:])
        ):
            raise ValueError("Exactly one leading system message is required")
        history = []
        for m in messages:
            item = {
                k: m[k] for k in ("role", "content", "tool_call_id", "reasoning_content") if k in m
            }
            if m.get("tool_calls"):
                item["tool_calls"] = [_replay_call(c) for c in m["tool_calls"]]
            if self.api_style == "responses" and self.reasoning_roundtrip:
                item["reasoning_items"] = m.get("reasoning_items", [])
            history.append(item)

        body = {"model": self.model}
        reserve = self.max_tokens
        if self.api_style == "anthropic":
            body["system"] = [
                {
                    "type": "text",
                    "text": history[0]["content"],
                    "cache_control": {"type": "ephemeral"},
                }
            ]
            body["messages"] = self._anthropic_messages(history[1:])
            if tool_schemas:
                body["tools"] = [
                    {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "input_schema": t["parameters"],
                    }
                    for t in tool_schemas
                ]
            if self.effort:
                body["extra_body"] = {"output_config": {"effort": self.effort}}
            if self.thinking:
                body["thinking"] = self.thinking
                budget = self.EFFORT_BUDGET[self.effort or "high"]
                reserve = max(reserve, budget + 4096)
            body["max_tokens"] = reserve
        elif self.api_style == "responses":
            body.update(
                instructions=history[0]["content"],
                input=self._response_items(history[1:]),
                max_output_tokens=reserve,
                reasoning={"effort": self.effort or "high", "summary": "auto"},
            )
            if self.reasoning_roundtrip:
                body.update(store=False, include=["reasoning.encrypted_content"])
            if tool_schemas:
                body["tools"] = [{"type": "function", **t} for t in tool_schemas]
        else:
            extra = self.extra_body.copy()
            if self.effort:
                extra["reasoning_effort"] = self.effort
            body.update(messages=history, max_tokens=reserve, stream=False, extra_body=extra)
            if tool_schemas:
                body["tools"] = [{"type": "function", "function": t} for t in tool_schemas]
                body["tool_choice"] = "auto"
        if self.temperature is not None and not (
            self.thinking
            or self.extra_body.get("thinking")
            or self.extra_body.get("enable_thinking")
        ):
            body["temperature"] = self.temperature
        return Request(body, reserve)

    @staticmethod
    def _anthropic_messages(history):
        turns = []
        for msg in history:
            role = msg["role"]
            if role == "tool":
                role = "user"
                blocks = [
                    {
                        "type": "tool_result",
                        "tool_use_id": msg["tool_call_id"],
                        "content": msg["content"],
                    }
                ]
            else:
                blocks = [{"type": "text", "text": msg["content"]}] if msg.get("content") else []
                for call in msg.get("tool_calls", []):
                    fn = call["function"]
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": call["id"],
                            "name": fn["name"],
                            "input": json.loads(fn["arguments"]),
                        }
                    )
            if turns and turns[-1]["role"] == role:
                turns[-1]["content"].extend(blocks)
            else:
                turns.append({"role": role, "content": blocks})
        return turns

    @staticmethod
    def _response_items(history):
        items = []
        for msg in history:
            if msg["role"] == "tool":
                items.append(
                    {
                        "type": "function_call_output",
                        "call_id": msg["tool_call_id"],
                        "output": msg["content"],
                    }
                )
                continue
            items.extend(msg.get("reasoning_items", []))
            if msg.get("content"):
                content = msg["content"]
                if msg["role"] == "assistant":
                    content = [{"type": "output_text", "text": content}]
                items.append({"type": "message", "role": msg["role"], "content": content})
            for call in msg.get("tool_calls", []):
                items.append({"type": "function_call", "call_id": call["id"], **call["function"]})
        return items

    @retry_with_exponential_backoff
    def send(self, request):
        body = request.body
        calls = []
        answer = reasoning = ""
        replay = []
        fell_back = False
        if self.api_style == "responses":
            data, fell_back = self._post_responses(body)
            usage, version = data.get("usage"), data.get("model")
            finish = (data.get("incomplete_details") or {}).get("reason") or data.get("status")
            malformed = False
            for item in data["output"]:
                if item["type"] == "reasoning":
                    reasoning += "\n\n".join(
                        c["text"] for c in item.get("summary", []) if c["type"] == "summary_text"
                    )
                    if item.get("encrypted_content"):
                        replay.append(
                            {
                                k: item[k]
                                for k in ("type", "id", "summary", "encrypted_content")
                                if k in item
                            }
                        )
                elif item["type"] == "message":
                    answer += "".join(
                        c["text"] for c in item["content"] if c["type"] == "output_text"
                    )
                elif item["type"] == "function_call":
                    if not item.get("name"):
                        malformed = True
                        continue
                    calls.append(
                        _tool_call(item.get("call_id"), item["name"], item.get("arguments"))
                    )
            if malformed and not calls and not answer:
                raise ValueError("Responses returned only nameless tool calls")
        elif self.api_style == "anthropic":
            response = self.anthropic.messages.create(**body)
            usage, version, finish = (
                getattr(response, "usage", None),
                response.model,
                response.stop_reason,
            )
            for block in response.content:
                if block.type == "thinking":
                    reasoning += block.thinking
                elif block.type == "redacted_thinking":
                    reasoning += "[redacted]"
                elif block.type == "text":
                    answer += block.text
                elif block.type == "tool_use":
                    value = getattr(block, "input", None)
                    calls.append(
                        _tool_call(
                            block.id, block.name, json.dumps(value) if value is not None else ""
                        )
                    )
        else:
            response = self.client.chat.completions.create(**body)
            choice = response.choices[0]
            usage, version, finish = (
                getattr(response, "usage", None),
                response.model,
                choice.finish_reason,
            )
            msg = choice.message
            answer = msg.content or ""
            reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
            for call in msg.tool_calls or []:
                tc = _tool_call(
                    call.id, call.function.name, getattr(call.function, "arguments", None)
                )
                # Gemini requires its original thought signature on replay.
                extra = getattr(call, "extra_content", None) or (
                    getattr(call, "model_extra", None) or {}
                ).get("extra_content")
                if extra is not None:
                    tc["extra_content"] = (
                        extra.model_dump() if hasattr(extra, "model_dump") else extra
                    )
                calls.append(tc)

        message = {"role": "assistant", "content": answer or ("" if calls else ".")}
        if calls:
            message["tool_calls"] = calls
        if reasoning:
            message["reasoning_content"] = reasoning
        if replay:
            message["reasoning_items"] = replay
        return {
            "message": message,
            "usage": normalise_usage(self.api_style, usage),
            "model_version": version,
            "finish_reason": finish,
            "cut_off": finish in ("length", "max_tokens", "max_output_tokens"),
            "reasoning_fallback": fell_back,
        }

    def _post_responses(self, payload):
        """Return the reply and whether it took a resend without the reasoning items."""
        input_items = payload["input"]
        api_key = self.client.api_key
        base_url = str(self.client.base_url).rstrip("/")
        url = base_url + "/responses"

        def _post(p):
            return requests.post(
                url,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                },
                json=p,
                timeout=120,
            )

        fell_back = False
        resp = _post(payload)
        if resp.status_code != 200:
            txt = resp.text or ""
            # Graceful fallback: the model-router routed this replay to a backend
            # that cannot decrypt the reasoning items we sent. Strip them and
            # resend once — we lose the reasoning chain for this hop but the call
            # succeeds. Other 4xx/5xx (e.g. transient upstream saturation) fall
            # through to the outer retry_with_exponential_backoff.
            decrypt_failed = (
                "could not be verified" in txt
                or "could not be decrypted" in txt
                or "encrypted content" in txt.lower()
            )
            had_reasoning = any(it.get("type") == "reasoning" for it in input_items)
            if decrypt_failed and had_reasoning:
                payload_fb = dict(payload)
                payload_fb["input"] = [it for it in input_items if it.get("type") != "reasoning"]
                print(
                    "Reasoning replay rejected by backend (encrypted content unverifiable); "
                    "resending without reasoning items."
                )
                resp = _post(payload_fb)
                fell_back = True
            if resp.status_code != 200:
                raise Exception(f"Responses API error {resp.status_code}: {resp.text[:4000]}")

        return resp.json(), fell_back
