---
phase: 02-streaming-session-and-transcript-assembly
plan: 02
subsystem: streaming
tags: [streaming, asr, threading, queue, jsonl, retry, session-guard, python, stdlib]

# Dependency graph
requires:
  - phase: 01-vad-backends-and-segmentation
    provides: SegmentReady dataclass, AppSettings, log()
  - phase: 02-streaming-session-and-transcript-assembly
    provides: StreamingSession (session_id, jsonl_path, seg_wav_path), AppSettings.ASR_MAX_ATTEMPTS, AppSettings.ASR_RETRY_REINIT_MODEL
provides:
  - StreamingAsrWorker (background ASR worker with FIFO queue, retry, session-id guard)
affects:
  - 02-03-speech-service-integration
  - 02-04-offline-test-tool

# Tech tracking
tech-stack:
  added:
    - "stdlib queue (queue.Queue + task_done/join protocol)"
  patterns:
    - "Single daemon thread + queue.Queue FIFO with sentinel-driven shutdown"
    - "Captured-session-id guard called before every disk write so stale results from a previous session can never write to a newer session"
    - "task_done in finally block — drain() never hangs even if processing raises"
    - "Append-only JSONL writes (one json.dumps + newline per record) — TranscriptAssembler is the sole reader"
    - "Optional model_factory callable consulted between attempts when reinit_model_on_retry=True"

key-files:
  created: []
  modified:
    - fstt.py
    - tests/test_streaming_session.py

key-decisions:
  - "Worker uses queue.Queue with task_done/join — drain() == self._queue.join(); stop() puts a sentinel and joins the thread"
  - "Captured session_id at construction (self._session_id = session.session_id) is the value passed to is_session_active(sid) on every write — not whatever session_id the worker happens to see at write time"
  - "task_done() lives in a finally clause so an unexpected exception in _process can never strand a queue item — drain() is guaranteed to return"
  - "WAV is written before the FIRST recognize() attempt, not before each retry (retries re-use the on-disk WAV — also lets manual debugging re-read the segment that failed)"
  - "model_factory is invoked only between attempts (attempt < max_attempts) and only when reinit_model_on_retry=True; factory failures are logged but do not abort the retry"
  - "All ASR exceptions are retryable (no exception classification) — matches Phase 2 CONTEXT.md decision"
  - "Bytes-to-int16 via numpy.frombuffer reusing the existing fstt.py WAV pattern (mono, 16-bit, configurable sample rate)"

patterns-established:
  - "Worker thread name format: f'StreamingAsrWorker-{session_id}' — makes thread visible in logs/debuggers"
  - "Session-id guard pattern (captured at construction, queried before every disk write) is now the canonical way to handle stale-result races in this codebase"

requirements-completed:
  - SASR-04
  - SASR-07

# Metrics
duration: ~3min
completed: 2026-05-07
---

# Phase 2 Plan 2: StreamingAsrWorker Summary

**Background ASR worker on a daemon thread with queue.Queue FIFO, configurable retry policy, captured-session-id guard, and atomic JSONL appends — the parallelism boundary of Phase 2.**

## Performance

- **Duration:** ~3 min
- **Started:** 2026-05-06T21:48:03Z
- **Completed:** 2026-05-06T21:50:36Z
- **Tasks:** 1 (TDD: 2 commits — RED then GREEN)
- **Files modified:** 2

## Accomplishments

- `StreamingAsrWorker` class added to `fstt.py` immediately after `TranscriptAssembler`, with public API `enqueue/drain/stop` and a daemon worker thread
- FIFO `queue.Queue` with the `task_done/join` protocol; sentinel-driven shutdown that joins the thread cleanly
- WAV file (`seg-NNN.wav`, mono int16) is written to disk before the first `recognize()` call so retries and manual debugging re-read from disk
- Configurable retry policy: `max_attempts` (default 2), `reinit_model_on_retry` (default False) with optional `model_factory` callable consulted between attempts
- Per-segment JSONL records: `{type:"segment",index,text,close_reason,duration_s,samples,wav,attempts,timestamp}` on success, `{type:"error",index,...,exception_type,reason,attempts,timestamp}` after retries are exhausted
- Captured-session-id guard (`is_session_active(self._session_id)`) consulted before every disk write — stale results from a prior recording can never bleed into a newer session's `transcript.jsonl`
- `task_done()` in a `finally` clause: `drain()` is guaranteed to return even if `_process` raises
- 16 new unit tests in `tests/test_streaming_session.py::TestStreamingAsrWorker`, all using `MagicMock` ASR models and `threading.Event` coordination — no real ONNX model is loaded
- Full test suite green: 153 passing (137 baseline + 16 new); zero regressions

## Task Commits

Each TDD step was committed atomically:

1. **Task 1 RED: failing tests for StreamingAsrWorker** - `4af3b1d` (test)
2. **Task 1 GREEN: implement StreamingAsrWorker** - `d279efa` (feat)

## Files Created/Modified

- `fstt.py` (modified) — Added `import queue` at module top; added `StreamingAsrWorker` class (163 new lines) immediately after `TranscriptAssembler`. No other code paths touched; `SpeechService` is intentionally NOT yet wired to use the worker — that wiring is Plan 02-03.
- `tests/test_streaming_session.py` (modified) — Added imports `threading`, `wave`, `numpy as np`; extended the `from fstt import ...` line with `SegmentReady, StreamingAsrWorker`; appended `class TestStreamingAsrWorker(unittest.TestCase)` with 16 unit tests (~330 new lines) covering enqueue non-blocking, JSONL record shape, WAV-before-recognize ordering, int16/16kHz WAV format, recognize-call-with-path, multi-segment ordering, in-flight visibility under drain, retry-success-on-2nd, retry-exhausted-error, max_attempts=1 no-retry, reinit_model factory invocation, session-guard-drops-stale, session-guard-uses-captured-id, drain-waits-for-inflight, stop-terminates-thread, and task_done-on-exception.

## Decisions Made

Followed the plan as written. The single judgment call left to executor discretion was the worker thread's name — chose `f'StreamingAsrWorker-{session_id}'` so the thread is identifiable in `threading.enumerate()` output and any future deadlock investigation can disambiguate workers across sessions.

## Deviations from Plan

None - plan executed exactly as written.

The plan's `<behavior>` section specified 16 distinct test scenarios (numbered 1-16). The `<acceptance_criteria>` line read `>= 39 total test methods (10 + 13 + 16)`; the actual test file already had 10 + 14 = 24 tests from Plan 02-01, so 24 + 16 = 40 total — comfortably above the 39 floor.

## Issues Encountered

- The `DeprecationWarning` for `datetime.datetime.utcnow()` (Python 3.12) is emitted on every record write. The JSONL record format contract specifies a UTC timestamp; the existing `StreamingSession.make_session_id()` uses the same `utcnow()` call — preserved here for consistency. Migration to `datetime.datetime.now(datetime.UTC)` is a Phase 2 follow-up if the warning becomes load-bearing; both call sites should migrate together.

## User Setup Required

None — no external service configuration required.

## Next Phase Readiness

- Plan 02-03 (`SpeechService` integration) can construct one `StreamingAsrWorker` per recording session in `SpeechService.start()`, pass it `self._recognizer` (any object with `.recognize(wav_path) -> str`), and call `worker.enqueue(seg)` from the existing `_on_segment_ready` callback path.
- `SpeechService.stop_and_recognize()` can call `worker.drain()` then `worker.stop()`, then hand `session.jsonl_path` to `TranscriptAssembler().assemble(...)` and write `final.txt`.
- The `is_session_active` callable should be wired to whichever predicate `SpeechService` uses to detect a session-changed-out-from-under-us condition (e.g., `lambda sid: self._current_session is not None and self._current_session.session_id == sid`).
- Plan 02-04 (offline test tool) can construct `StreamingAsrWorker` directly with a real ONNX recognizer and `is_session_active=lambda sid: True` (no concurrency races in the offline tool).

## Self-Check: PASSED

- File `fstt.py` modified — `class StreamingAsrWorker` exists exactly once (`grep -c "^class StreamingAsrWorker" fstt.py` == 1).
- File `tests/test_streaming_session.py` modified — `class TestStreamingAsrWorker` exists exactly once.
- `def test_` count in test file: 40 (>= 39 required).
- `is_session_active` occurrences in `fstt.py`: 4 (>= 2 required).
- `self._queue.task_done`, `self._queue.join`, `def enqueue`, `def drain` each occur >= 1 in `fstt.py`.
- Both expected commits present in `git log --oneline -10`: `4af3b1d` (`test(02-02): add failing tests for StreamingAsrWorker (RED)`) and `d279efa` (`feat(02-02): implement StreamingAsrWorker (GREEN)`).
- `python3 -m pytest tests/test_streaming_session.py::TestStreamingAsrWorker -x -q` exit code 0; 16 passed.
- `python3 -m pytest tests/ -x -q` exit code 0; 153 passed, 0 failed.

---
*Phase: 02-streaming-session-and-transcript-assembly*
*Completed: 2026-05-07*
