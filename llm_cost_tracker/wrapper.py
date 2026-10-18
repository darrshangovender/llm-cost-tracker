"""Transparent instrumentation of the OpenAI and Anthropic Python clients.

We replace ONE method on the client instance (`messages.create` or
`chat.completions.create`) instead of subclassing the client: subclassing breaks when an
SDK reshuffles its internal classes, patching a method is stable. Sync and async clients
are both handled, and so are `stream=True` calls (usage is read from the stream events and
the row is written when the stream ends, is closed, or fails).

Async is detected by looking at what the call RETURNS (an awaitable), not at the function:
the real SDKs wrap `create` in a plain `def` that returns a coroutine, so
`inspect.iscoroutinefunction` is False for them.

What is NOT instrumented, and therefore not in your database: Anthropic's
`messages.stream()` helper, the OpenAI Responses API, embeddings, the batch APIs, a client
returned by `client.with_options(...)` / `client.copy()`, and `client.beta.*`.

Tags are merged per call, lowest precedence first: tags given to `track()`, then the
innermost `tagged(...)` context, then a per-call `llm_cost_tags={...}` keyword (removed
before the SDK sees it). The merged dict is copied at call time, so concurrent requests
never share or overwrite each other's attribution. `tagged` rides on `contextvars`: a plain
thread pool does not copy the context, so submit work with `contextvars.copy_context().run`.
"""

from __future__ import annotations

import contextvars
import inspect
import time
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from .pricing import active_version, estimate_cost
from .store import Call, Store, default_store

#: Keyword accepted on a tracked `create()` call; stripped before the SDK is called.
PER_CALL_TAGS = "llm_cost_tags"

_context_tags: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "llm_cost_tags", default=None,
)

_log_failures = 0


def log_failure_count() -> int:
    """How many calls could not be written to the store in this process (see `_safe_log`)."""
    return _log_failures


@contextmanager
def tagged(**tags: Any) -> Iterator[None]:
    """Add tags to every tracked call made inside the block (thread- and task-safe)."""
    token = _context_tags.set({**(_context_tags.get() or {}), **tags})
    try:
        yield
    finally:
        try:
            _context_tags.reset(token)
        except ValueError:
            # The block was resumed in a different context (a generator or async-generator
            # that yields inside `with tagged()`); there is nothing sensible to restore.
            pass


def _int(x: Any) -> int:
    """Token counts come from SDK objects; None, missing or non-numeric means 0."""
    return x if isinstance(x, int) and not isinstance(x, bool) and x > 0 else 0


class _Usage:
    """Token usage accumulated for one call."""

    def __init__(self) -> None:
        self.input = self.output = self.cache_read = self.cache_write = 0
        self.seen = False        # any usage object was read
        self.complete = True     # False for a stream until its final event arrives

    def read_anthropic(self, u: Any) -> None:
        if u is None:
            return
        self.seen = True
        # Streaming sends input tokens in message_start and cumulative output tokens in
        # message_delta: keep the largest value seen for each field.
        self.input = max(self.input, _int(getattr(u, "input_tokens", 0)))
        self.output = max(self.output, _int(getattr(u, "output_tokens", 0)))
        self.cache_read = max(self.cache_read, _int(getattr(u, "cache_read_input_tokens", 0)))
        self.cache_write = max(self.cache_write, _int(getattr(u, "cache_creation_input_tokens", 0)))

    def read_openai(self, u: Any) -> None:
        if u is None:
            return
        self.seen = True
        prompt = _int(getattr(u, "prompt_tokens", 0))
        # prompt_tokens INCLUDES cached tokens; bill them at the cached-input rate.
        details = getattr(u, "prompt_tokens_details", None)
        cached = min(_int(getattr(details, "cached_tokens", 0)), prompt)
        self.input = max(self.input, prompt - cached)
        self.cache_read = max(self.cache_read, cached)
        self.output = max(self.output, _int(getattr(u, "completion_tokens", 0)))


def _safe_log(store: Store, call: Call) -> None:
    """Bookkeeping must never break the LLM call it is observing."""
    global _log_failures
    try:
        store.log_call(call)
    except Exception as e:  # noqa: BLE001 - deliberately broad
        _log_failures += 1
        warnings.warn(f"llm-cost-tracker could not log a call: {e}", RuntimeWarning, stacklevel=2)


def _err(e: BaseException) -> str:
    return str(e) or type(e).__name__          # CancelledError() has an empty message


def _build_call(
    provider: str, model: str, usage: _Usage, t0: float, tags: dict[str, Any],
    *, error: str | None = None, streamed: bool = False,
) -> Call:
    # A cost is only recorded when the usage is final. An abandoned or truncated stream has
    # only the placeholder output count from message_start, so its true cost is unknown.
    priced = usage.seen and usage.complete and error is None
    cost = (
        estimate_cost(
            model, usage.input, usage.output,
            cache_read_tokens=usage.cache_read, cache_write_tokens=usage.cache_write,
        )
        if priced else None
    )
    return Call(
        provider=provider, model=model,
        input_tokens=usage.input, output_tokens=usage.output, cost_usd=cost,
        latency_ms=int((time.perf_counter() - t0) * 1000), tags=tags,
        error=error[:500] if error else None,
        cache_read_tokens=usage.cache_read, cache_write_tokens=usage.cache_write,
        price_version=active_version(), streamed=streamed,
    )


# ---- streams -------------------------------------------------------------------------

class _StreamBase:
    """Shared bookkeeping for sync and async wrappers: log exactly once."""

    def __init__(self, inner: Any, provider: str, model: str, tags: dict, store: Store,
                 t0: float) -> None:
        self._inner, self._provider, self._model = inner, provider, model
        self._tags, self._store, self._t0 = tags, store, t0
        self._usage = _Usage()
        self._usage.complete = False
        self._logged = False
        self._it: Any = None

    def _feed(self, event: Any) -> None:
        if self._provider == "anthropic":
            kind = getattr(event, "type", "")
            if kind == "message_start":
                self._usage.read_anthropic(getattr(getattr(event, "message", None), "usage", None))
            elif kind == "message_delta":
                self._usage.read_anthropic(getattr(event, "usage", None))
            elif kind == "message_stop":
                self._usage.complete = True
        else:
            u = getattr(event, "usage", None)
            if u is not None:
                self._usage.read_openai(u)
                self._usage.complete = True      # the final usage chunk marks a finished stream

    def _finish(self, error: str | None = None) -> None:
        if self._logged:
            return
        self._logged = True
        _safe_log(self._store, _build_call(
            self._provider, self._model, self._usage, self._t0, self._tags,
            error=error, streamed=True,
        ))

    def __getattr__(self, name: str) -> Any:   # delegate .response, .controller, ...
        if name.startswith("__") or name == "_inner":
            raise AttributeError(name)         # never recurse during copy/pickle
        return getattr(self._inner, name)


class _TrackedStream(_StreamBase):
    def __iter__(self) -> _TrackedStream:
        return self

    def __next__(self) -> Any:
        try:
            if self._it is None:
                self._it = iter(self._inner)
            event = next(self._it)
        except StopIteration:
            self._finish()
            raise
        except BaseException as e:
            self._finish(error=_err(e))
            raise
        self._feed(event)
        return event

    def close(self) -> None:
        try:
            if hasattr(self._inner, "close"):
                self._inner.close()
        finally:
            self._finish()

    def __enter__(self) -> _TrackedStream:
        if hasattr(self._inner, "__enter__"):
            self._inner.__enter__()
        return self

    def __exit__(self, *exc: object) -> None:
        try:
            if hasattr(self._inner, "__exit__"):
                self._inner.__exit__(*exc)
        finally:
            self._finish(error=_err(exc[1]) if exc and exc[1] else None)


class _TrackedAsyncStream(_StreamBase):
    def __aiter__(self) -> _TrackedAsyncStream:
        return self

    async def __anext__(self) -> Any:
        try:
            if self._it is None:
                self._it = self._inner.__aiter__()
            event = await self._it.__anext__()
        except StopAsyncIteration:
            self._finish()
            raise
        except BaseException as e:
            self._finish(error=_err(e))
            raise
        self._feed(event)
        return event

    async def close(self) -> None:
        try:
            if hasattr(self._inner, "close"):
                await self._inner.close()
        finally:
            self._finish()

    async def __aenter__(self) -> _TrackedAsyncStream:
        if hasattr(self._inner, "__aenter__"):
            await self._inner.__aenter__()
        return self

    async def __aexit__(self, *exc: object) -> None:
        try:
            if hasattr(self._inner, "__aexit__"):
                await self._inner.__aexit__(*exc)
        finally:
            self._finish(error=_err(exc[1]) if exc and exc[1] else None)


# ---- the patch ---------------------------------------------------------------------------

def _make_create(original: Any, provider: str, base_tags: dict, store: Store,
                 stream_usage: bool) -> Any:
    def prepare(kwargs: dict) -> tuple[str, dict, bool]:
        per_call = kwargs.pop(PER_CALL_TAGS, None) or {}
        tags = {**base_tags, **(_context_tags.get() or {}), **per_call}   # a copy: never shared
        streaming = bool(kwargs.get("stream"))
        if streaming and provider == "openai" and stream_usage:
            opts = dict(kwargs.get("stream_options") or {})
            opts.setdefault("include_usage", True)
            kwargs["stream_options"] = opts
        return str(kwargs.get("model", "")), tags, streaming

    def finish(resp: Any, model: str, tags: dict, streaming: bool, usage: _Usage,
               t0: float) -> Any:
        if streaming:
            wrapper = (_TrackedAsyncStream
                       if hasattr(resp, "__aiter__") and not hasattr(resp, "__iter__")
                       else _TrackedStream)
            return wrapper(resp, provider, model, tags, store, t0)
        u = getattr(resp, "usage", None)
        (usage.read_anthropic if provider == "anthropic" else usage.read_openai)(u)
        _safe_log(store, _build_call(provider, model, usage, t0, tags))
        return resp

    def create(*args: Any, **kwargs: Any) -> Any:
        model, tags, streaming = prepare(kwargs)
        t0, usage = time.perf_counter(), _Usage()
        try:
            resp = original(*args, **kwargs)
        except BaseException as e:
            _safe_log(store, _build_call(provider, model, usage, t0, tags, error=_err(e)))
            raise
        if inspect.isawaitable(resp):
            async def awaited() -> Any:
                try:
                    result = await resp
                except BaseException as e:
                    _safe_log(store, _build_call(provider, model, usage, t0, tags, error=_err(e)))
                    raise
                return finish(result, model, tags, streaming, usage, t0)

            return awaited()
        return finish(resp, model, tags, streaming, usage, t0)

    return create


def _detect_provider(client: Any) -> str:
    cls = type(client).__name__
    module = type(client).__module__.lower()
    if cls.endswith("Anthropic") or "anthropic" in module:
        return "anthropic"
    if cls.endswith("OpenAI") or "openai" in module:
        return "openai"
    return "unknown"


def track(
    client: Any, *, tags: dict[str, Any] | None = None, store: Store | None = None,
    stream_usage: bool = False,
) -> Any:
    """Instrument an OpenAI or Anthropic client (sync or async) and return it.

    `stream_usage=True` makes OpenAI streaming calls request a final usage chunk
    (`stream_options={"include_usage": True}`); without it OpenAI streams carry no usage,
    so their rows have zero tokens and an unknown (NULL) cost. Anthropic streams always
    report usage.
    """
    if getattr(client, "_llm_cost_originals", None) is not None:
        raise ValueError("client is already tracked; call untrack(client) first")
    provider = _detect_provider(client)
    if provider == "unknown":
        raise TypeError(
            f"Unknown LLM client type: {type(client)!r}. "
            "Supported: anthropic.Anthropic / AsyncAnthropic, openai.OpenAI / AsyncOpenAI."
        )
    base_tags = dict(tags or {})
    store = store or default_store()
    target = client.messages if provider == "anthropic" else client.chat.completions
    original = target.create
    target.create = _make_create(original, provider, base_tags, store, stream_usage)
    client._llm_cost_originals = (target, original)
    client._llm_cost_tags = base_tags       # mutate to change tags for later calls
    return client


def untrack(client: Any) -> Any:
    """Undo `track()`: restore the SDK's own method."""
    saved = getattr(client, "_llm_cost_originals", None)
    if saved is None:
        raise ValueError("client is not tracked")
    target, original = saved
    target.create = original
    client._llm_cost_originals = None
    return client
