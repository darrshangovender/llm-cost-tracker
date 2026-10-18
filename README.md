# llm-cost-tracker

[![tests](https://github.com/darrshangovender/llm-cost-tracker/actions/workflows/tests.yml/badge.svg)](https://github.com/darrshangovender/llm-cost-tracker/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://python.org)
[![SQLite](https://img.shields.io/badge/SQLite-3-003B57?logo=sqlite&logoColor=white)](https://sqlite.org)

> A thin wrapper around the OpenAI and Anthropic clients that records tokens, model, latency and cost for every call, tagged with your own context (feature, user, tenant), in a SQLite file you own. Sync, async and streaming. Versioned price tables, reconciling per-feature and per-user reports, and a CLI.

**Why this exists.** Every team building on LLMs hits the same question: "what is my cost per customer this month?" Provider dashboards aggregate by API key, not by your feature or your customer. This moves the bookkeeping into your process and your database, where a `GROUP BY` can answer it.

Pairs with [prompt-versioner](https://github.com/darrshangovender/prompt-versioner): tag calls with the prompt version they were routed to and you get cost per prompt version.

---

## Quick start

No API key needed to see it work end to end:

```bash
pip install -e ".[dev]"
python examples/offline_demo.py        # fake client, 300 synthetic calls, writes demo_calls.db
llm-cost --db demo_calls.db top --by feature --since 2020-01-01
llm-cost --db demo_calls.db report --by feature,user_id --since 2020-01-01
```

With a real client (`pip install -e ".[anthropic]"` or `".[openai]"`):

```python
from anthropic import Anthropic
from llm_cost_tracker import Store, tagged, track

store = Store("llm_calls.db")
client = track(Anthropic(), tags={"env": "prod"}, store=store)

with tagged(feature="rag-chatbot", user_id="u_123"):          # applies to calls inside the block
    client.messages.create(model="claude-sonnet-4-5", max_tokens=512,
                           messages=[{"role": "user", "content": "..."}])

client.messages.create(model="claude-sonnet-4-5", max_tokens=512, messages=[...],
                       llm_cost_tags={"feature": "batch-job"})   # or per call
```

Works the same for `OpenAI`, `AsyncAnthropic`, `AsyncOpenAI` and `stream=True` calls. Streams are written when they end, are closed, or fail; cancellation (`asyncio.wait_for` timeouts, `KeyboardInterrupt`) is logged and re-raised. Dated snapshot ids (`claude-haiku-4-5-20251001`, `gpt-4o-2024-08-06`) are priced as the undated model.

```bash
llm-cost stats --since 24h                         # spend by model
llm-cost top --by feature --since 7d               # spend by one tag, top 20
llm-cost report --by feature,user_id --since 30d   # feature x user matrix, with totals
llm-cost export --format csv > spend.csv
llm-cost prices                                    # the active price table and its version
llm-cost reprice --table prices-2026-10.json --dry-run
```

Add `--format json` to `stats`, `top` and `report` for machine-readable output. The database is `--db PATH`, else `$LLM_COST_DB`, else `./llm_calls.db`; a path that does not exist is an error, not an empty report.

## How it works

```mermaid
flowchart LR
    T["track(client)"] --> PM[replace one create method]
    C[your call] --> PM
    PM --> TG[merge tags: track < tagged < per-call]
    TG --> SDK[original SDK call]
    SDK -->|ok| U[read usage]
    SDK -->|stream| W[wrap stream, read usage events]
    SDK -->|raises| E[error row, re-raise]
    U --> P[price lookup, active table]
    W --> P
    P --> DB[("SQLite llm_calls")]
    E --> DB
    DB --> R[reports and CLI]
```

1. `track()` patches exactly one method on the client instance: `messages.create` or `chat.completions.create`.
2. Tags are merged per call, lowest precedence first: `track(tags=)`, then `tagged(...)`, then `llm_cost_tags=`. The merged dict is a copy, so concurrent requests never share attribution (`tagged` uses `contextvars`, so it is correct across threads and asyncio tasks).
3. After the call, usage (input, output, cache read, cache write tokens) is priced with the **active price table** and one row is written, stamped with the table's `price_version`.
4. A failed call writes a row with zero tokens and the error text, then re-raises the same exception. A failure inside the logger raises a `RuntimeWarning` and never breaks the LLM call.
5. Reports are plain SQL. Every user-supplied value is a bound parameter, and tag keys are validated before they become a JSON path.

### Accounting rules (so the numbers reconcile)

- Cost is the sum over calls with a **known** cost. Calls with an unknown cost (model not in the table, a response with no usage, a stream that was abandoned or truncated before its final event) are counted separately as `unpriced`, never as $0.
- Failed calls are `errors` and carry no cost.
- Calls without the requested tag form the `(untagged)` group, so groups always add up to the total. A test checks this against an independent Python computation over a 600-call seeded ledger.
- Time windows are `[since, until)`.

### Price-table versioning

A cost in the log is only reproducible if you know which prices produced it. Each table has a `version`, an `effective` date and a `source`; each row records the `price_version` it was costed with; `set_price()` marks the version `+local`.

```bash
# prices-2026-10.json: {"version": "2026.10", "effective": "2026-10-01", "source": "...",
#                       "prices": {"claude-sonnet-4-5": {"input": 3.0, "output": 15.0, ...}}}
llm-cost reprice --table prices-2026-10.json --dry-run    # shows old total, new total, delta
llm-cost reprice --table prices-2026-10.json              # applies in one transaction
```

`reprice` re-costs successful calls that reported usage, stamps them with the new version, keeps the old cost in `cost_usd_prev`, and is idempotent. If a model is missing from the new table its calls would lose their cost, so `reprice` **refuses** (and a dry run reports the count and the dollars) unless you pass `--allow-unpriced`.

## Results

`python examples/offline_demo.py` output. The traffic is **synthetic**: a fake client returns token counts from a seeded random generator, with 3 invented features and 4 invented users, priced from the shipped table (which is not re-verified, see Limitations). The dollar figures describe that traffic only; what the run demonstrates is that attribution and reconciliation work.

```text
300 calls, 728,570 input / 173,447 output tokens, $4.0752 total, 0 unpriced, 0 errors

by model
  claude-sonnet-4-5     133 calls     $3.7191
  claude-haiku-4-5      167 calls     $0.3561

by feature
  code-review            77 calls     $2.0843
  doc-summary            56 calls     $1.6349
  support-bot           167 calls     $0.3561

by user
  u_dlamini              84 calls     $1.2018
  u_chen                 81 calls     $1.1989
  u_bruno                67 calls     $0.8908
  u_alice                68 calls     $0.7836

feature x user (USD)
                         u_alice     u_bruno      u_chen   u_dlamini
  code-review             0.3241      0.4409      0.6815      0.6379
  doc-summary             0.3646      0.3688      0.4299      0.4715
  support-bot             0.0950      0.0812      0.0875      0.0924

groups reconcile to the total: True
```

A test runs the demo and fails if this block drifts from its real output.

**Tracking overhead** (`python benchmarks/overhead.py`): a fake client whose `create()` returns instantly, so this is the overhead alone, on one Windows 10 laptop (Python 3.12) that was also running other work, 2,000 calls after warm-up:

| configuration | median | p99 |
|---|---|---|
| untracked | 0.9 µs | 1.3 µs |
| tracked, in-memory SQLite | 94.6 µs | 282.6 µs |
| tracked, file SQLite (WAL) | 205.3 µs | 1,408.1 µs |

The file figure depends on the disk. A real API call takes hundreds of milliseconds or more, so tracking is a small fraction of it, but measure on your own hardware before quoting a number.

## Design decisions

| Decision | Why |
|---|---|
| **A wrapper, not a metering proxy** | A proxy adds a hop and a failure surface, and cannot see `user_id` or `feature` without headers you would have to plumb anyway. A wrapper stays in your process. |
| **Failed calls are logged too** | A 400 still burned latency and a truncated response still burned tokens. A table of successes understates the spend you most want to find. |
| **Unknown cost is NULL, reported as `unpriced`** | A defaulted price gives a cost report that is wrong and confident. |
| **Versioned price tables, version stored per row** | Prices change. Without a version per row you cannot tell old rows from new, or re-cost history without guessing. |
| **Tags merged and copied per call, via contextvars** | A shared mutable dict attributes one request's tags to another's. |
| **Logging failures warn, never raise** | A bookkeeping tool must not become a source of production errors. |
| **SQLite, WAL, `synchronous=NORMAL`** | One file, no infrastructure, concurrent writers queue instead of failing. An OS crash or power loss can drop the last few rows; an application crash cannot. |

## Limitations

- **Only these calls are tracked:** `messages.create` and `chat.completions.create`, sync and async, with or without `stream=True`, on the client object you passed to `track()`. These pass through **untracked and unwarned**, so the database can look complete while missing their spend: Anthropic's `messages.stream()` helper, the OpenAI Responses API, embeddings, the batch APIs, `client.beta.*`, and any client made by `client.with_options(...)` or `client.copy()` (track the new object too). A call through `messages.with_raw_response.create` is logged as a row with no usage (it shows up as `unpriced`).
- **Async was verified against fakes shaped like the SDKs' real `create` (a plain function returning a coroutine), not against the SDKs themselves.** An independent review ran the real Anthropic and OpenAI SDKs through a mock transport and found the first version's async detection broken; it is fixed and covered, but no real-API run is part of this repo's tests.
- **OpenAI streams carry no usage unless you ask for it.** Without `track(..., stream_usage=True)` (which adds `stream_options={"include_usage": True}`, producing a final chunk with an empty `choices` list that your code must tolerate) the row has zero tokens and an unknown cost. It shows up as `unpriced`, not as a low bill.
- **An abandoned or truncated stream has an unknown cost.** The provider bills what was generated before the disconnect, which the client cannot see, so the row keeps the tokens seen and a NULL cost.
- **The shipped price table is a snapshot of two provider pages read on 2026-10-14** (links in `llm-cost prices`). A test pins the figures, but a test cannot know when a provider changes a price: re-check before quoting a dollar figure, or load your own table. List prices only: no batch or volume discounts; Anthropic 1-hour cache writes, Haiku 5.5's prompt-length tiers and long-context surcharges are not modelled (those models are not in the table).
- **Rows are priced when written.** If a provider later changes a price, old rows stay at the old price until you run `reprice`.
- **Streaming rows are written when the stream ends or is closed.** A stream that is neither finished nor closed (a leaked iterator) is never logged.
- **`tagged()` follows `contextvars`.** asyncio tasks inherit it; a plain `ThreadPoolExecutor` does not, so calls made in a pool land in `(untagged)` unless you submit with `contextvars.copy_context().run`. A `with tagged()` block that spans a generator `yield` and ends in a different context cannot restore the previous tags.
- **A logging failure never breaks the call, but it does lose the row.** It raises one `RuntimeWarning` (Python shows a repeated warning once per location) and `llm_cost_tracker.wrapper.log_failure_count()` keeps the true count; alert on it.
- **Single-process, single-file.** No Postgres or DB-API adapter exists; two processes can share a file (WAL, busy timeout) but there is no rotation, retention or size bound on the append-only table.
- **Tag keys are limited to** letters, digits, `_` and `-` (up to 64) so that they are safe JSON paths. Tag values are stored as JSON; non-JSON values become strings, non-string keys become strings, NaN and infinity become the strings `"nan"` / `"inf"`. Values that print alike (`1`, `"1"`, `1.0`, `true`) are one group in reports.
- **Tracking the same client twice is refused**, to avoid double counting; call `untrack(client)` first.

## Project layout

```
llm-cost-tracker/
├── llm_cost_tracker/
│   ├── wrapper.py    # track / untrack / tagged: sync, async, streaming
│   ├── pricing.py    # Price, PriceTable, versioning, load/validate, cost
│   ├── store.py      # SQLite store: WAL, lock, migration from v0.1.0
│   ├── report.py     # by_model, by_tag, matrix, reprice
│   └── cli.py        # llm-cost stats | top | report | export | reprice | prices
├── examples/offline_demo.py       # fake client, synthetic traffic, reports
├── benchmarks/overhead.py         # tracking overhead micro-benchmark
└── tests/                          # 225 tests
```

## Tests

```bash
pytest tests/        # 225 passed, offline
ruff check .         # 0 findings
```

Covered: both providers, sync, async and streaming paths (early close, mid-stream failure, double close), tag layering and isolation between threads and asyncio tasks, failure paths including a broken store, price arithmetic and table validation, the migration of a v0.1.0 database, concurrent writers, every report against an independent oracle, time-window boundaries, rejection of hostile `--by` values, `reprice` (dry run, idempotence, atomicity), and the CLI end to end.

Built by [Darrshan Govender](https://github.com/darrshangovender) · [Agulhas Code](https://agulhascode.co.za)
