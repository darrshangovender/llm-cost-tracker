# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Streaming (`stream=True`) and async clients (`AsyncAnthropic`, `AsyncOpenAI`) are tracked.
- `tagged(...)` context manager and per-call `llm_cost_tags=`; tags are merged and copied per call,
  safe across threads and asyncio tasks.
- Versioned price tables: `PriceTable`, `load_price_table`, `use_table`, `reset_table`; every row
  records `price_version`. Anthropic cache read/write tokens are priced. `llm-cost reprice` re-costs
  history under a new table (dry run, idempotent, one transaction). `llm-cost prices`.
- `report` module and `llm-cost report --by feature,user_id`: per-model, per-tag and tag-by-tag
  attribution that reconciles to the total; `--format json`; `--until`; `--db` and `$LLM_COST_DB`.
- `track()` refuses to track a client twice; `untrack()`.
- Offline demo (`examples/offline_demo.py`) and a tracking-overhead benchmark.
- 225 tests (was 5), including a regression for each fix below.
- Dated snapshot model ids (`claude-haiku-4-5-20251001`, `gpt-4o-2024-08-06`) are priced as the undated
  model. OpenAI cached prompt tokens are billed at the cached-input rate.

### Fixed
- Unknown-cost calls were shown as $0.00 by the CLI (`or 0`); they are now counted as `unpriced`.
  A response without usage was recorded with cost 0.0; it is now NULL.
- Concurrent writers shared one unguarded connection and could raise `database is locked` inside the
  LLM call path: the store now has a lock, WAL and a busy timeout. A failure while logging warns
  (`RuntimeWarning`) and never breaks the call or masks the real exception.
- The wrapper's tag dict was shared by reference between calls; it is now copied per call.
- Running the CLI from another directory silently created an empty database and reported $0; a missing
  database is now an error. `--db` and `$LLM_COST_DB` select the file.
- `--by` values are validated as tag keys (letters, digits, `_`, `-`): the earlier fix bound the path as
  a parameter, but a key containing `.`, `[` or quotes could still address a different JSON path.
- Timestamps are stored UTC with fixed microsecond width so string comparison is chronological.
- Verified that the SQL injection through `--by` listed in the previous README was already fixed in
  `cli.py` (path bound as a parameter, with a regression test); the stale limitation is removed.

- **Shipped prices were wrong (found by independent review, confirmed against the providers' pages).**
  The 0.1.0 table had Claude Haiku 4.5 at 0.80/4 (that is Haiku 3.5; it is 1/5), Opus 4.7 and 4.8 at
  15/75 (retired Opus 4/4.1; they are 5/25, a 3x overstatement), Fable 5 at 8/40 (it is 10/50), and
  models that are not on the page. The table is re-read from `platform.claude.com/docs/en/about-claude/pricing`
  and `developers.openai.com/api/docs/pricing` (2026-10-14); unverifiable entries (`claude-sonnet-4-7`,
  `o1-mini`) are removed, and a test pins the figures.
- **Async tracking did not work on the real SDKs (found by independent review).** `create` is a plain
  function returning a coroutine there, so `inspect.iscoroutinefunction` was False: a successful call
  was logged before it finished with zero tokens and no cost, a failed one with no error, and
  `await create(stream=True)` raised `TypeError`. Async is now detected from the returned awaitable.
- Reports lost cost when tag values of different JSON types printed alike (`"1"`, `1`, `1.0`, `true`):
  matrix cells were overwritten. They are merged now.
- A stream abandoned early, or truncated before `message_stop`, was priced from the placeholder output
  count in `message_start`; its cost is now unknown (NULL, reported as unpriced).
- Cancellation (`asyncio.CancelledError`, `KeyboardInterrupt`) was not logged; it is now, and re-raised.
- `reprice` could silently erase the cost of every model missing from a partial table and report the
  loss as savings. It now refuses unless `--allow-unpriced`, reports how many calls and dollars would be
  lost, and keeps the old cost in `cost_usd_prev`.
- `export` ignored `--until`; CSV export doubled line breaks on Windows and passed spreadsheet formulas
  (`=...`, `+...`) through; `prices --table` printed a traceback on a bad path; `report --by a,b --limit`
  silently ignored the limit; tags with mixed-type keys or NaN dropped the whole row.
- A failed log write is counted (`log_failure_count()`), not only warned about once.

### Changed
- `Price` gained optional `cache_read` / `cache_write`; `Store` gained columns for cache tokens, price
  version and streaming (older databases are migrated in place on open).
- README rewritten; every number in it is produced by a script in the repo.

## [0.1.0] - 2026-10-09

### Added
- `track()` for OpenAI and Anthropic clients, SQLite call log, price table, `llm-cost` CLI.
