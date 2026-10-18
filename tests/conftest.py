"""Fake provider clients: same call shapes as the SDKs, no network."""

from __future__ import annotations

from types import SimpleNamespace as NS
from typing import Any

import pytest

from llm_cost_tracker import reset_table
from llm_cost_tracker.store import Store


@pytest.fixture(autouse=True)
def _pristine_price_table():
    reset_table()
    yield
    reset_table()


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "calls.db")
    yield s
    s.close()


def a_usage(i=10, o=20, cache_read=None, cache_write=None):
    return NS(input_tokens=i, output_tokens=o, cache_read_input_tokens=cache_read,
              cache_creation_input_tokens=cache_write)


def a_response(i=10, o=20, **kw):
    return NS(usage=a_usage(i, o, **kw), content=[NS(text="hi")])


def o_response(p=10, c=20):
    return NS(usage=NS(prompt_tokens=p, completion_tokens=c),
              choices=[NS(message=NS(content="hi"))])


class Recorder:
    """Shared by fakes: remembers the kwargs the SDK-level method saw."""

    def __init__(self, response=None, raises: Exception | None = None, stream: Any = None):
        self.calls: list[dict] = []
        self.response, self.raises, self.stream = response, raises, stream

    def _go(self, kwargs):
        self.calls.append(dict(kwargs))
        if self.raises:
            raise self.raises
        if kwargs.get("stream") and self.stream is not None:
            return self.stream
        return self.response


class FakeAnthropic:
    def __init__(self, response=None, raises=None, stream=None):
        self.rec = Recorder(response if response is not None else a_response(), raises, stream)
        self.messages = NS(create=lambda **kw: self.rec._go(kw))


class FakeAsyncAnthropic:
    """Shaped like the REAL async SDK: `create` is a plain `def` that returns a coroutine
    (the SDK wraps it in a decorator), so `inspect.iscoroutinefunction(create)` is False."""

    def __init__(self, response=None, raises=None, stream=None):
        self.rec = Recorder(response if response is not None else a_response(), raises, stream)

        async def _run(kw):
            return self.rec._go(kw)

        self.messages = NS(create=lambda **kw: _run(kw))


class FakeAsyncDefAnthropic:
    """The other possible shape: `async def create`."""

    def __init__(self, response=None, raises=None, stream=None):
        self.rec = Recorder(response if response is not None else a_response(), raises, stream)

        async def create(**kw):
            return self.rec._go(kw)

        self.messages = NS(create=create)


class FakeOpenAI:
    def __init__(self, response=None, raises=None, stream=None):
        self.rec = Recorder(response if response is not None else o_response(), raises, stream)
        self.chat = NS(completions=NS(create=lambda **kw: self.rec._go(kw)))


class FakeAsyncOpenAI:
    def __init__(self, response=None, raises=None, stream=None):
        self.rec = Recorder(response if response is not None else o_response(), raises, stream)

        async def _run(kw):
            return self.rec._go(kw)

        self.chat = NS(completions=NS(create=lambda **kw: _run(kw)))


# ---- streams ----------------------------------------------------------------------------

class FakeStream:
    """Sync stream: iterable of events, supports close() and the context-manager protocol."""

    def __init__(self, events, fail_after: int | None = None):
        self.events, self.fail_after = list(events), fail_after
        self.closed = False
        self.response = "raw-http-response"

    def __iter__(self):
        for i, e in enumerate(self.events):
            if self.fail_after is not None and i == self.fail_after:
                raise ConnectionError("stream dropped")
            yield e

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
        return False


class FakeAsyncStream:
    def __init__(self, events):
        self.events = list(events)
        self.closed = False

    def __aiter__(self):
        async def gen():
            for e in self.events:
                yield e
        return gen()

    async def close(self):
        self.closed = True

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        await self.close()
        return False


def a_start(i=25, cache_read=None, cache_write=None):
    return NS(type="message_start",
              message=NS(usage=a_usage(i, 1, cache_read=cache_read, cache_write=cache_write)))


def a_delta(o):
    return NS(type="message_delta", usage=NS(output_tokens=o))


def a_text():
    return NS(type="content_block_delta", delta=NS(text="x"))


def a_stop():
    return NS(type="message_stop")


def o_chunk(usage=None):
    return NS(choices=[NS(delta=NS(content="x"))], usage=usage)
