---
phase: 02-streaming-session-and-transcript-assembly
plan: 03
subsystem: streaming
tags: [streaming, asr, speech-service, session, jsonl, integration, threading, python]

# Dependency graph
requires:
  - phase: 02-streaming-session-and-transcript-assembly
    provides: StreamingSession, TranscriptAssembler, AppSettings.RECORDINGS_DIR, AppSettings.RECORDINGS_KEEP_LAST, AppSettings.ASR_MAX_ATTEMPTS, AppSettings.ASR_RETRY_REINIT_MODEL, AppSettings.DEDUP_WINDOW_WORDS
  - phase: 02-streaming-session-and-transcript-assembly
    provides: StreamingAsrWorker (enqueue/drain/stop, captured-session-id guard, JSONL appends)
  - phase: 01-vad-backends-and-segmentation
    provides: SpeechService, EndpointDetector, SegmentReady, ResilientVadBackend, VadConfig
provides:
  - SpeechService streaming pipeline (Phase 2): cleanup-on-start, per-segment enqueue, drain-on-stop, finalize via assembler, write final.txt, return assembled text
  - Closure-based session-active guard tracking SpeechService._active_session_id
  - Eager ASR model preload before worker spawn to avoid first-segment latency on the worker thread
affects:
  - 02-04-offline-test-tool

# Tech tracking
tech-stack:
  added: []
  patterns:
    - "Closure-captures-self for is_session_active so the predicate reads SpeechService._active_session_id at call time, not a snapshot"
    - "Order-of-operations on stop: flush_stop -> drain -> stop -> assemble -> deactivate session_id -> write final.txt"
    - "Worker spawned AFTER cleanup + dirs + model preload, BEFORE EndpointDetector — so the first SegmentReady can never reach a missing worker"
    - "_on_segment_ready short-circuits when worker is None — late callbacks after stop are dropped, not crashes"

key-files:
  created: []
  modified:
    - fstt.py
    - tests/test_vad_segmentation.py
    - tests/test_english_asr_cohere.py

key-decisions:
  - "_active_session_id is set to None AFTER assemble() returns, BEFORE writing final.txt — assembler reads the JSONL the worker just wrote, then any future stragglers are dropped by the guard"
  - "ASR model preload (onnx_asr.load_model) wrapped in try/except — failure is logged but does not abort start(); the worker can fall back to model_factory between attempts"
  - "is_session_active closure binds self via default argument (lambda sid, self=self: sid == self._active_session_id) — avoids late-binding pitfalls and lets the worker query the live SpeechService state"
  - "_segments list is left declared (Phase 1 backward-compat for tests) but is no longer populated by _on_segment_ready"
  - "Test fixture _DummySettingsConfig in test_english_asr_cohere.py needs DEDUP_WINDOW_WORDS now that SpeechService.__init__ unconditionally constructs a TranscriptAssembler — added the field to the dummy"

patterns-established:
  - "Phase 2 streaming start order: segments=[] -> cleanup_old_sessions -> make_session_id -> StreamingSession + create_dirs -> active_session_id set -> ASR model preload -> StreamingAsrWorker spawn -> EndpointDetector spawn"
  - "Phase 2 streaming stop order: stream_lock(is_recording=False) -> flush_stop + clear detector -> worker.drain -> worker.stop -> clear worker ref -> assemble(jsonl) -> clear active_session_id -> write final.txt -> clear session ref -> return text"
  - "Test mocks for SpeechService streaming start: patch _silero_model_available + STREAMING_ENABLED + RECORDINGS_DIR (tempdir) + onnx_asr.load_model (MagicMock recognizer)"

requirements-completed:
  - SASR-04
  - SASR-05
  - SASR-07
  - SASR-08

# Metrics
duration: ~4min
completed: 2026-05-07
---

# Phase 2 Plan 3: SpeechService Streaming Integration Summary

**SpeechService now drives the parallel streaming pipeline end-to-end: per-recording StreamingSession, per-segment enqueue to a background StreamingAsrWorker, drain-and-finalize on stop via TranscriptAssembler, with the legacy short-phrase path bit-identical to Phase 1.**

## Performance

- **Duration:** ~4 min
- **Started:** 2026-05-06T21:55:52Z
- **Completed:** 2026-05-06T21:59:30Z
- **Tasks:** 2 (single combined commit per plan instruction)
- **Files modified:** 3

## Accomplishments

- `SpeechService.__init__` declares four new instance fields: `_session`, `_asr_worker`, `_active_session_id`, `_assembler` (TranscriptAssembler with `DEDUP_WINDOW_WORDS` from settings)
- `SpeechService.start()` streaming branch now: runs `StreamingSession.cleanup_old_sessions(recordings_dir, keep_last)`, makes a fresh `session_id`, creates `StreamingSession` + on-disk dir, sets `_active_session_id`, eagerly preloads the ASR model (try/except), spawns a `StreamingAsrWorker` with a closure-bound `is_session_active=lambda sid, self=self: sid == self._active_session_id` and a `model_factory` for retry reinit, then constructs the `EndpointDetector`
- `SpeechService._on_segment_ready` enqueues each `SegmentReady` to the worker (no in-memory accumulation); when the worker is `None` (post-stop late callback), the segment is logged-and-dropped without raising
- `SpeechService.stop_and_recognize()` streaming branch now: sets `is_recording=False` under `_stream_lock`, calls `flush_stop` and clears the detector, calls `worker.drain()` then `worker.stop()` and clears the worker, calls `TranscriptAssembler.assemble(jsonl_path)` (try/except), deactivates `_active_session_id` to invalidate the guard, writes `final.txt` next to `transcript.jsonl` (try/except), clears `_session`, and returns the assembled text
- `tests/test_vad_segmentation.py::TestSpeechServiceStreaming` updated: `test_segments_collected_on_stop` deleted (incompatible with disk-backed pipeline); 7 new tests added covering session creation, cleanup invocation, enqueue-on-segment-ready, no-worker safety, drain/stop/assemble call-order, empty-JSONL path, and session-guard invalidation; existing `test_audio_fed_to_detector` and `test_stop_calls_flush` updated to patch `RECORDINGS_DIR` and `onnx_asr.load_model`
- `tests/test_english_asr_cohere.py::_DummySettingsConfig` got `DEDUP_WINDOW_WORDS = 15` (Rule 3 blocking fix — see Deviations)
- Full test suite green: 159 passing (153 baseline + 7 new - 1 deleted = 159); zero regressions

## Task Commits

Both tasks were combined in a single commit per the plan's instruction (production code change + matching test update belong together):

1. **Task 1 + Task 2: wire SpeechService to Streaming\* and update tests** - `87e7cfc` (feat)

## Files Created/Modified

- `fstt.py` (modified) — Four new instance fields in `SpeechService.__init__`; ~33 new lines in `SpeechService.start()` streaming branch (cleanup, session, model preload, worker spawn) before the existing `EndpointDetector` block; `_on_segment_ready` body replaced (5 lines deleted, 11 added — enqueue + None-worker guard); streaming branch of `stop_and_recognize` replaced (~26 lines deleted, ~50 added — flush -> drain -> stop -> assemble -> deactivate -> write final.txt -> return). Legacy branch (`if not self.config.settings.STREAMING_ENABLED:`) byte-for-byte identical to pre-plan code.
- `tests/test_vad_segmentation.py` (modified) — Imports `json` and `tempfile`; extended `from fstt import …` with `StreamingSession`, `StreamingAsrWorker`, `TranscriptAssembler`; replaced `TestSpeechServiceStreaming` body. Added `_patch_onnx_load` helper (patches `_fstt_module.onnx_asr` with a `MagicMock(load_model=…)`). Existing 5 tests updated to also patch `RECORDINGS_DIR` and `onnx_asr.load_model`; deleted `test_segments_collected_on_stop`; added 7 new tests.
- `tests/test_english_asr_cohere.py` (modified) — One-line addition: `DEDUP_WINDOW_WORDS = 15` on `_DummySettingsConfig` (now required by `SpeechService.__init__` because `TranscriptAssembler` is unconditionally constructed).

## Decisions Made

- The plan instructed combining Tasks 1 and 2 into a single commit ("production code change + matching test update belong together"); followed verbatim. The intermediate broken state of fstt.py (after Task 1, before Task 2) was never committed.
- Tests `test_audio_fed_to_detector` and `test_stop_calls_flush` were updated in-place rather than deleted because they cover orthogonal Phase 1 contracts (audio-to-detector wiring and detector.flush_stop() call) that are still part of the streaming path. The plan suggested patching `_fstt_module.onnx_asr.load_model`; chose `patch.object(_fstt_module, "onnx_asr", MagicMock(load_model=MagicMock(return_value=MagicMock())))` because `onnx_asr` is bound to the `fstt` module at import time and replacing the whole module reference is the simplest reliable patch.
- For `test_stop_drains_then_stops_worker_and_assembles`, used `MagicMock.mock_calls` order indices to verify drain() precedes stop() (`drain_index < stop_index`). The plan suggested call_args_list per mock, but mock_calls on a single MagicMock gives total ordering for free.
- For `test_session_active_guard_returns_false_after_stop`, replaced the real `EndpointDetector` with a `MagicMock(spec=EndpointDetector)` before `stop_and_recognize` to avoid flush side effects on uninitialized internal state. The closure (`service._asr_worker._is_session_active`) is captured BEFORE replacing the worker mock, so it still references the real closure built by `start()`.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 3 - Blocking] Added DEDUP_WINDOW_WORDS to _DummySettingsConfig in test_english_asr_cohere.py**
- **Found during:** Task 2 (full regression run)
- **Issue:** `SpeechService.__init__` now unconditionally constructs `TranscriptAssembler(dedup_window_words=self.config.settings.DEDUP_WINDOW_WORDS)`. The pre-existing `_DummySettingsConfig` test fixture in `test_english_asr_cohere.py` only declared `STREAMING_ENABLED = False`; it had no `DEDUP_WINDOW_WORDS`, so `test_alt_recognition_path_uses_english_model` raised `AttributeError: type object '_DummySettingsConfig' has no attribute 'DEDUP_WINDOW_WORDS'` during `SpeechService(config)` construction.
- **Fix:** Added `DEDUP_WINDOW_WORDS = 15` (matching the production default) to the dummy. Production code stays as the plan specified (no `getattr` fallback) — the real `AppSettings` has the field.
- **Files modified:** tests/test_english_asr_cohere.py
- **Verification:** `python3 -m pytest tests/ -q` → 159 passed, 0 failed.
- **Committed in:** 87e7cfc (combined task commit)

---

**Total deviations:** 1 auto-fixed (1 blocking)
**Impact on plan:** The fix is a one-line completion of an existing test fixture, not a plan deviation. No scope creep.

## Issues Encountered

- The `DeprecationWarning` for `datetime.datetime.utcnow()` (Python 3.12) is emitted by `StreamingSession.make_session_id()` and `StreamingAsrWorker._make_*_record()`, both of which are reached by the new streaming `start()` and `stop_and_recognize()` paths. Preserved as-is per the convention established in Plans 02-01 and 02-02; warning is non-blocking. Migration to timezone-aware UTC objects remains a Phase 2 follow-up.

## User Setup Required

None — no external service configuration required. The `recordings/` directory is auto-created by `StreamingSession.create_dirs()` when streaming starts; cleanup is automatic.

## Next Phase Readiness

- Plan 02-04 (offline test tool) can now drive the full streaming pipeline by instantiating `SpeechService` with `STREAMING_ENABLED=true`, calling `start()` and `stop_and_recognize()`, and reading `transcript.jsonl` + `final.txt` from `_session.session_dir`.
- The end-to-end success criteria (1-4) of Phase 2 are achievable on the canonical 243s test recording using the same flow exercised by `test_stop_drains_then_stops_worker_and_assembles` (modulo a real ASR model and real audio).
- The `_segments` list is now dead state on the streaming path; future cleanup plans can remove the field, but doing so requires touching the legacy fallback signature — left for a dedicated cleanup pass.

## Self-Check: PASSED

- File `fstt.py` modified — `self._asr_worker` count: 5 (>= 5 required); `StreamingSession.cleanup_old_sessions`: 1; `StreamingSession.make_session_id`: 1; `self._assembler.assemble`: 1; `self._active_session_id`: 4 (>= 3 required); `session.final_path`: 1; `self._segments.append`: 0 (== 0 required).
- File `tests/test_vad_segmentation.py` modified — all 7 new test method names present (count: 1 each); `test_segments_collected_on_stop` count: 0 (deleted as required).
- Commit `87e7cfc` exists in `git log --oneline -10` and matches `^feat\(02-03\): wire SpeechService`.
- Streaming test class: `python3 -m pytest tests/test_vad_segmentation.py::TestSpeechServiceStreaming -x -q` → 11 passed, 0 failed.
- Full suite: `python3 -m pytest tests/ -q` → 159 passed, 0 failed.
- Legacy path: `git diff HEAD~1 HEAD -- fstt.py` shows changes only inside the `STREAMING_ENABLED == True` branches; the `if not self.config.settings.STREAMING_ENABLED:` block at lines 3175-3194 is byte-for-byte identical to its pre-plan content.

---
*Phase: 02-streaming-session-and-transcript-assembly*
*Completed: 2026-05-07*
