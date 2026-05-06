---
phase: 02-streaming-session-and-transcript-assembly
plan: 01
subsystem: streaming
tags: [streaming, asr, jsonl, dedup, session-storage, python, stdlib]

# Dependency graph
requires:
  - phase: 01-vad-backends-and-segmentation
    provides: EndpointDetector, SegmentReady, AppSettings layout, env helpers, log()
provides:
  - StreamingSession (session_id, per-session paths, mtime-based cleanup)
  - TranscriptAssembler (sort + word-level boundary dedup + error markers)
  - 5 env-backed AppSettings constants for Phase 2 (RECORDINGS_DIR, RECORDINGS_KEEP_LAST, ASR_MAX_ATTEMPTS, ASR_RETRY_REINIT_MODEL, DEDUP_WINDOW_WORDS)
affects:
  - 02-02-streaming-asr-worker
  - 02-03-speech-service-integration
  - 02-04-offline-test-tool

# Tech tracking
tech-stack:
  added:
    - "stdlib datetime + random for session id generation"
  patterns:
    - "Static methods for ops that exist before any instance (cleanup_old_sessions, make_session_id)"
    - "JSONL append-only as the single source of truth; assembly is a pure function from disk"
    - "Normalization-for-matching-only: lowercase + trailing punctuation strip used to detect overlap, but kept tokens are the literal originals"
    - "Per-dir try/except in cleanup so one failed delete cannot stop the rest; outer try/except wraps the whole function so it never raises"

key-files:
  created:
    - tests/test_streaming_session.py
  modified:
    - fstt.py

key-decisions:
  - "Cleanup loop wraps each rmtree call in its own try/except so a single permission failure does not break the rest of the loop"
  - "TranscriptAssembler treats a missing JSONL file as empty (FileNotFoundError -> 0 records) so finalize is robust to crashes before the worker writes anything"
  - "Dedup window cap applied symmetrically (last N of prev vs first N of next) — matches outside the window are intentionally invisible"
  - "TranscriptAssembler placeholder added in the StreamingSession commit to keep the test file's import line valid across both RED commits, then overwritten by full implementation in Task 2"

patterns-established:
  - "Phase 2 env naming: FSTT_RECORDINGS_*, FSTT_ASR_*, FSTT_DEDUP_*"
  - "Test file mock-before-import header copied verbatim from test_vad_segmentation.py — the locked Phase 1 pattern"

requirements-completed:
  - SASR-05
  - SASR-08

# Metrics
duration: ~3min
completed: 2026-05-07
---

# Phase 2 Plan 1: StreamingSession and TranscriptAssembly Summary

**Pure-logic foundation for Phase 2: per-session directory + UTC-stamped session ids with mtime-based cleanup, plus a JSONL-driven transcript assembler with 15-word boundary dedup and Russian failure markers.**

## Performance

- **Duration:** ~3 min
- **Started:** 2026-05-06T21:40:42Z
- **Completed:** 2026-05-06T21:43:13Z
- **Tasks:** 2 (4 commits with TDD RED/GREEN per task)
- **Files modified:** 2

## Accomplishments

- `StreamingSession` class added to `fstt.py` with `make_session_id()` (UTC + 4-char hex), `create_dirs()`, `seg_wav_path(index)`, and a never-raising `cleanup_old_sessions(dir, keep_last)`
- `TranscriptAssembler` class added to `fstt.py` with sort-by-index, word-level dedup using normalized matching (lowercase + trailing punctuation strip) but original-token preservation, configurable dedup window (default 15), error-record markers (`[!! сегмент N не распознан, ~Xс утрачено]`), and dedup chain broken across error records
- Five new env-backed `AppSettings` constants for Phase 2: `RECORDINGS_DIR`, `RECORDINGS_KEEP_LAST`, `ASR_MAX_ATTEMPTS`, `ASR_RETRY_REINIT_MODEL`, `DEDUP_WINDOW_WORDS`
- `tests/test_streaming_session.py` with 24 unit tests (10 for StreamingSession, 14 for TranscriptAssembler)
- Full test suite green: 137 passing (113 baseline + 24 new); zero regressions

## Task Commits

Each task was committed atomically (TDD RED then GREEN):

1. **Task 1 RED: failing tests for StreamingSession** - `a0a5405` (test)
2. **Task 1 GREEN: implement StreamingSession** - `22b1f27` (feat)
3. **Task 2 RED: failing tests for TranscriptAssembler** - `fd312b5` (test)
4. **Task 2 GREEN: implement TranscriptAssembler** - `07909d9` (feat)

## Files Created/Modified

- `tests/test_streaming_session.py` (new) — 24 unit tests across two test classes; mock-before-import header from Phase 1 pattern; tempfile-based filesystem tests for cleanup; handcrafted JSONL strings for assembler tests
- `fstt.py` (modified) — Added `import datetime` and `import random` at module top; added `StreamingSession` and `TranscriptAssembler` classes after `EndpointDetector` (new STREAMING SESSION section); added 5 new env-backed `AppSettings` attributes after `VAD_ENERGY_RMS_THRESHOLD`

## Decisions Made

- Followed the plan as written. The only judgment call within the plan's discretion was the test for `make_session_id` UTC handling: using `patch("fstt.datetime.datetime")` with `mock_dt.utcnow.return_value = fixed_dt` captures the UTC contract without mocking `strftime` itself.
- A minimal `TranscriptAssembler` placeholder was added in the StreamingSession GREEN commit (with a `NotImplementedError`-raising `assemble()`). Reason: the test file's `from fstt import StreamingSession, TranscriptAssembler, AppSettings` line is shared between both RED commits; the placeholder lets Task 2's RED phase produce `NotImplementedError` (a clear test failure) instead of `ImportError` (a collection error). The placeholder is overwritten with the full implementation in Task 2 GREEN.

## Deviations from Plan

None. Plan executed exactly as written.

The plan suggested 13 tests for `TranscriptAssembler`; the `<behavior>` section actually enumerated 14 distinct test scenarios. The acceptance criterion `>= 23 total test methods` is satisfied (24 are present: 10 + 14).

## Issues Encountered

- A `DeprecationWarning` is emitted on every call to `datetime.datetime.utcnow()` (Python 3.12). The plan's contract explicitly specifies `utcnow()`, so this is preserved as written. Phase 2 follow-up plans can migrate to `datetime.datetime.now(datetime.UTC)` if the warning becomes load-bearing.

## User Setup Required

None — no external service configuration required.

## Next Phase Readiness

- Plan 02-02 (`StreamingAsrWorker`) can rely on `StreamingSession.session_dir`, `session_id`, `jsonl_path`, and `seg_wav_path(N)` being stable.
- Plan 02-02 can write JSONL records that conform to the success/error formats already validated by `TranscriptAssembler` tests.
- Plan 02-03 (`SpeechService` integration) can call `StreamingSession.cleanup_old_sessions()` on `start()` and `TranscriptAssembler().assemble(session.jsonl_path)` on `stop_and_recognize()` without further changes to the contracts.

## Self-Check: PASSED

- File `tests/test_streaming_session.py` exists.
- File `fstt.py` modifications present (StreamingSession, TranscriptAssembler, 5 AppSettings attrs, 2 new imports).
- All 4 commits present in git log: `a0a5405`, `22b1f27`, `fd312b5`, `07909d9`.
- Full test suite: 137 passed, 0 failed.

---
*Phase: 02-streaming-session-and-transcript-assembly*
*Completed: 2026-05-07*
