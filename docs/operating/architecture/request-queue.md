# The request queue

<!-- STUB — not yet written.
     Lands with: feat(database_engine): add staged writes and request queue
     Sources: jkent/driver/database_engine/queue.py
     Delete this comment when the page has real content. -->

Ordering, priority and deduplication inside the driver.

## Request states

Every row in `requests` carries a `status` from `RequestStatus`
(`jkent/driver/database_engine/enums.py`). `pending` and `in_progress` are
*active* — work the run still owns. `completed` and `failed` are *terminal* —
nothing in jkent moves them again. `stubbed` is *parked*: only a replay
writes it, and the replay resolves it before it hands the database on.

```mermaid
stateDiagram-v2
    [*] --> pending: E1 enqueued
    pending --> in_progress: E2 dequeued
    in_progress --> completed: E3 done
    in_progress --> pending: E4 retry or release
    in_progress --> failed: E5 gave up
    in_progress --> stubbed: E6 replay miss
    completed --> stubbed: E7 replay anchor
    stubbed --> pending: E8 finalize_stubs
    in_progress --> deleted: E9 replay skip
    completed --> deleted: E10 replay reseed

    state "Replay only" as replay {
        state "row deleted" as deleted
        stubbed
    }
```

| Edge | From → to | Cause |
|---|---|---|
| E1 | new → `pending` | `insert_request`: the seed, or a parent step's flushed yields. A duplicate dedup key inserts nothing. A promoted incidental is inserted pre-resolved, with its response already attached. |
| E2 | `pending` → `in_progress` | `dequeue_next_request` claims the lowest priority, then lowest id, among rows whose `started_at` is null or past. |
| E3 | `in_progress` → `completed` | The step ran and its staged writes flushed (`StagedWrites.flush`); or the request has no step; or a speculative probe missed (persistent HTTP, or a 2xx `actually_successful` rejects), stored without running its step; or the probe's template had already stopped (`terminated_early`, never fetched). |
| E4 | `in_progress` → `pending` | A `TransientException` within the backoff budget: `schedule_retry` bumps `retry_count` and pushes `started_at` forward by the delay. Or the run ended with the row still claimed — `close_run` on the way down, `restore_queue` on the next startup — after a `RequestFailedHalt`, interrupt or crash. |
| E5 | `in_progress` → `failed` | A `TransientException` that would push `cumulative_backoff` past `max_backoff_time`; a `PersistentHTTPResponseException`; a `PersistentException` (assumption or config violation); a claimed row that cannot be deserialized back into a `Request` (`_fail_undeserializable`); `SpeculationHTTPFailure` on a non-speculative request; any other exception, including one the step raises. |
| E6 | `in_progress` → `stubbed` | Replay only: a miss or step error under `--miss stub`, or under `--miss reseed` when the row is its own reseedable anchor. |
| E7 | `completed` → `stubbed` | Replay only: a transient error in a step below this row. `--miss stub` and `--miss reseed` stub the nearest `reseedable` ancestor, which has already completed. |
| E8 | `stubbed` → `pending` | Replay only: `finalize_stubs` at the end of the replay deletes each stub's descendants (except under reseed anchors), then re-pends it so a downstream `jkent run` re-fetches it. |
| E9 | `in_progress` → deleted | Replay only: `--miss skip` deletes the row and its subtree. |
| E10 | `completed` → deleted | Replay only: `--miss reseed` deletes the chain between the failed row and its anchor, after grafting the chain's other children onto the anchor. |

Notes on the edges:

- **Retry backoff is not a state.** A retried row is plain `pending` with a
  future `started_at`; `dequeue_next_request` skips it until that time passes.
- **Terminal failures carry their error.** With a run's `ErrorBudget` sink,
  `fail_request` writes the `failed` status and the `errors` row in one
  transaction. A transient or persistent HTTP failure stores its observed
  response on the row first.
- **A failed step leaves nothing behind.** The step's staged results and
  child requests roll back with it; the row goes to `failed` with no children.
- **`in_progress` never survives a restart.** `close_run` releases claimed
  rows on the way down, and if that is skipped (crash, `kill -9`), the next
  startup's `restore_queue` releases them. `RequestFailedHalt` deliberately
  leaves its row claimed, so the halted request is retried on resume.
- **`stubbed` is replay-only** (`jent/replay/storage.py`). A live run never
  writes or reads it; a replay that dies before `finalize_stubs` is discarded,
  so no downstream run sees a `stubbed` row. `--miss skip` deletes the row and
  its subtree instead of stubbing it.

## Planned contents

- Priority semantics and `ARCHIVE_DEFAULT_PRIORITY`
- Dedup at enqueue time
- Seeding and re-seeding on resume
