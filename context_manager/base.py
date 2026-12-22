"""One agent's conversation, kept under a hard token cap on the outgoing request."""

import functools
import json
import os
from pathlib import Path

DEFAULT_TOKENIZER = Path(__file__).parent / "tokenizer"
CLEAR_AT_LEAST = 60_000  # hysteresis, so a full context is not trimmed on every turn
CLEARED_NOTICE = (
    "<system_warning>Your oldest turns were removed to stay within the context limit. "
    "Facts you saved with operate_memory are still available.</system_warning>"
)


class ContextOverflow(RuntimeError):
    """The request does not fit even after every eligible group was cleared."""


def load_token_counter(path=None):
    """Any failure propagates: a run never starts without a working counter."""
    from transformers import AutoTokenizer

    path = path or os.getenv("TOKENIZER_PATH") or str(DEFAULT_TOKENIZER)
    tokenizer = AutoTokenizer.from_pretrained(path)
    return lambda text: len(tokenizer.encode(text))


class ContextManager:
    def __init__(self, messages, count_tokens, max_tokens=128_000):
        self.messages = [dict(m) for m in messages]
        self.max_tokens = min(max_tokens, 128_000)
        self._count = functools.lru_cache(maxsize=2048)(count_tokens)

    def add(self, message):
        last = self.messages[-1]
        if message["role"] == last["role"] == "user":
            last["content"] += "\n\n" + message["content"]
        else:
            self.messages.append(dict(message))

    def request_tokens(self, body):
        """Sum over the provider-shaped body, part by part so unchanged parts stay cached."""
        envelope = {key: [] if isinstance(v, list) else v for key, v in body.items()}
        total = self._count(json.dumps(envelope, ensure_ascii=False))
        for value in body.values():
            if isinstance(value, list):
                total += sum(
                    self._count(json.dumps(item, ensure_ascii=False)) + 1 for item in value
                )
        return total

    def _drop_oldest_group(self, keep):
        """A group is an assistant message plus everything up to the next one."""
        starts = [i for i, m in enumerate(self.messages) if m["role"] == "assistant"]
        if len(starts) <= keep:
            return False
        del self.messages[starts[0] : starts[1]]
        return True

    def prepare(self, client, tool_schemas):
        """Return (request, input_tokens, tokens_freed) or raise ContextOverflow."""

        def build():
            request = client.build_request(self.messages, tool_schemas)
            return request, self.request_tokens(request.body)

        request, used = build()
        budget = self.max_tokens - request.output_reserve
        if used <= budget:
            return request, used, 0
        before = used
        if self.messages[-1]["role"] != "system" and not self.messages[-1]["content"].endswith(
            CLEARED_NOTICE
        ):
            self.messages[-1]["content"] += "\n\n" + CLEARED_NOTICE
        request, used = build()
        for keep, target in ((2, budget - CLEAR_AT_LEAST), (1, budget)):
            while used > target and self._drop_oldest_group(keep):
                request, used = build()
            if used <= budget:
                return request, used, before - used
        raise ContextOverflow(
            f"{used} input tokens exceed {budget} ({self.max_tokens} - {request.output_reserve} reserved)"
        )
