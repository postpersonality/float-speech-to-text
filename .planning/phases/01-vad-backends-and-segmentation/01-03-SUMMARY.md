---
phase: 01-vad-backends-and-segmentation
plan: 03
subsystem: audio
tags: [vad, speech-service, endpoint-detector, feature-flag, resilient-backend, tdd, streaming]

# Dependency graph
requires:
  - 01-01 (VadProtocol, VadConfig, SileroVadBackend, EnergyVadBackend, SegmentReady, AppSettings)
  - 01-02 (EndpointDetector, _DetectorState)
provides:
  - ResilientVadBackend: Silero wrapper with runtime retry + per-chunk energy fallback; constructor errors propagate when model present
  - SpeechService streaming integration: _endpoint_detector, _vad_backend, _segments fields; start() creates EndpointDetector; stop_and_recognize() flushes and recognizes segments
  - _on_segment_ready(): SegmentReady callback accumulator
  - sounddevice callback feeds audio to EndpointDetector outside _stream_lock
  - 63 passing tests in test_vad_segmentation.py (10 new: TestSpeechServiceStreaming + TestSileroRuntimeRecovery)
affects:
  - Human verification (Task 2 checkpoint): test legacy + streaming paths end-to-end

# Tech tracking
tech-stack:
  added: []
  patterns:
    - ResilientVadBackend.__init__ has NO try/except around SileroVadBackend() when primary_available=True (CONTEXT.md locked decision)
    - feed_audio() called outside _stream_lock to avoid holding lock during VAD inference
    - Streaming stop path: flush_stop() -> collect segments -> recognize sequentially
    - patch.object(_fstt_module.AppSettings, "STREAMING_ENABLED", True/False) for class-level bool patching in tests

key-files:
  created: []
  modified:
    - fstt.py
    - tests/test_vad_segmentation.py

key-decisions:
  - "Use patch.object(_fstt_module.AppSettings, 'STREAMING_ENABLED', True/False) instead of patch.dict(os.environ) because AppSettings class-level constants are evaluated at import time, not at runtime"
  - "ResilientVadBackend.__init__ has NO try/except when primary_available=True — per CONTEXT.md locked decision: load errors must propagate as visible failures, not trigger silent energy fallback"
  - "feed_audio() called outside _stream_lock — avoids holding mutex during potentially slow VAD inference"

patterns-established:
  - "ResilientVadBackend placed between create_vad_backend() and ENDPOINT DETECTOR section"
  - "SpeechService streaming fields initialized in __init__ if STREAMING_ENABLED; EndpointDetector created fresh on each start()"

requirements-completed:
  - SASR-01
  - SASR-06

# Metrics
duration: 4min
completed: 2026-03-22
---

# Phase 1 Plan 3: SpeechService Streaming Integration Summary

**ResilientVadBackend (retry+energy fallback, no silent constructor swallowing) + SpeechService streaming wiring (EndpointDetector behind FSTT_STREAMING_ENABLED, feed_audio outside lock, flush_stop on stop, sequential segment recognition); 10 new tests, 98 total passing; checkpoint for human verification pending**

## Performance

- **Duration:** 4 min
- **Started:** 2026-03-22T20:42:14Z
- **Completed:** 2026-03-22T20:45:48Z
- **Tasks:** 1 of 2 (Task 2 is human-verify checkpoint — not code)
- **Files modified:** 2

## Accomplishments

- `ResilientVadBackend` added after `create_vad_backend()` in VAD BACKENDS section; implements startup (no silent fallback when model present) and runtime (retry + per-chunk energy fallback) behavior per CONTEXT.md locked decision
- `SpeechService.__init__` gains `_endpoint_detector`, `_vad_backend`, `_segments`, `_vad_config` fields; initializes `ResilientVadBackend` when `STREAMING_ENABLED`
- `SpeechService.start()` creates fresh `EndpointDetector` per recording session when streaming enabled
- `sounddevice callback` feeds audio to `EndpointDetector.feed_audio()` outside `_stream_lock`
- `SpeechService.stop_and_recognize()` branches: legacy path unchanged; streaming path calls `flush_stop()`, collects segments, recognizes sequentially
- `_on_segment_ready()` accumulates `SegmentReady` callbacks from `EndpointDetector`
- 10 new tests: `TestSpeechServiceStreaming` (5 tests) + `TestSileroRuntimeRecovery` (5 tests); full suite 98 passed

## Task Commits

Each task was committed atomically:

1. **Task 1 RED: Add failing tests for SpeechService streaming + ResilientVadBackend** - `71b18e4` (test)
2. **Task 1 GREEN: Implement SpeechService streaming + ResilientVadBackend** - `a2415c5` (feat)

_Note: TDD tasks — test commit (RED) then feat commit (GREEN)_

## Files Created/Modified

- `fstt.py` — Added: `ResilientVadBackend` class; modified `SpeechService.__init__`, `_init_stream` callback, `start()`, `stop_and_recognize()`; added `_on_segment_ready()` method
- `tests/test_vad_segmentation.py` — Updated imports to add `ResilientVadBackend`, `SpeechService`; added `TestSpeechServiceStreaming` (5 tests) and `TestSileroRuntimeRecovery` (5 tests)

## Decisions Made

- Used `patch.object(_fstt_module.AppSettings, "STREAMING_ENABLED", True/False)` instead of `patch.dict(os.environ, {"FSTT_STREAMING_ENABLED": "true"})`. `AppSettings` class-level constants are evaluated at import time via `get_env_bool()` — setting env vars after import has no effect. The `patch.object` approach directly patches the class attribute for the test duration.

- `ResilientVadBackend.__init__` calls `SileroVadBackend(vad_config)` with NO try/except when `primary_available=True`. Per CONTEXT.md locked decision: "Other Silero errors (load failure, timeout) are NOT fallback triggers at startup." Constructor exceptions must propagate so users see clear failures rather than silent degradation.

- Audio fed to `EndpointDetector.feed_audio()` outside `_stream_lock` to prevent holding the mutex during potentially slow VAD inference. The detector reference is captured before the call for thread-safety.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Bug] Fixed test patching strategy for class-level bool constants**
- **Found during:** Task 1 GREEN (test execution)
- **Issue:** `TestSpeechServiceStreaming` tests initially used `patch.object(type(config.settings), "STREAMING_ENABLED", new_callable=lambda: property(...))` which raised `TypeError: cannot set 'STREAMING_ENABLED' attribute of immutable type 'type'`. AppSettings is a plain class (no metaclass), so its class-level `bool` attribute cannot be patched via a property on its type via mock.
- **Fix:** Changed to `patch.object(_fstt_module.AppSettings, "STREAMING_ENABLED", True/False)` which directly replaces the class attribute for the test's duration.
- **Files modified:** tests/test_vad_segmentation.py
- **Committed in:** `a2415c5`

---

**Total deviations:** 1 auto-fixed (Rule 1 bug in test mocking approach)
**Impact on plan:** Test-only fix. Production code matches plan spec exactly.

## Issues Encountered

- `/usr/bin/python3` from plan verify commands is not the project Python (project uses asdf-managed Python at `~/.asdf/shims/python3`). Used `python3` (asdf shim) for all test runs.

## User Setup Required

Task 2 is a `checkpoint:human-verify` gate requiring manual end-to-end testing:
- Test 1: Legacy path with `FSTT_STREAMING_ENABLED=false` (default)
- Test 2: Streaming path with `FSTT_STREAMING_ENABLED=true`
- Test 3: Long recording (~2 min) does not crash

## Next Phase Readiness

- All streaming infrastructure is implemented and tested
- Human verification (Task 2) required before proceeding to Phase 2
- No blockers

---
*Phase: 01-vad-backends-and-segmentation*
*Completed: 2026-03-22*

## Self-Check: PASSED

- 01-03-SUMMARY.md: FOUND
- fstt.py: FOUND
- tests/test_vad_segmentation.py: FOUND
- commit 71b18e4: FOUND
- commit a2415c5: FOUND
- class ResilientVadBackend: FOUND
- def _on_segment_ready: FOUND

## Post-Checkpoint Fixes (2026-04-20)

Manual verification revealed two issues fixed before re-test:

**1. EndpointDetector O(n^2) -> O(1) (commit 5670ed3)**
- Problem: feed_audio() ran VAD on full accumulated buffer every 64ms chunk (3795 calls for 243s audio, growing buffer per call). Caused real-time pipeline to fall behind, "window shape cannot be larger than input array shape" errors when chunks pile up.
- Fix: Added vad_interval_s, vad_window_s, min_vad_buffer_s constructor params. Production uses sliding 5s VAD window + 0.5s throttle + 1s min buffer. Each call now constant-time. Tests use defaults (full buffer, no throttle) to test FSM logic.
- Validation: Energy VAD pipeline processes 243s audio in 0.77s (315x real-time), 12 segments, 100.1% coverage.

**2. ResilientVadBackend permanent fallback (commit 5670ed3)**
- Problem: On Silero detect() failure, retry path called SileroVadBackend(config) which calls onnx_asr.load_vad('silero') which may hang on HuggingFace network access. Hang blocks sounddevice callback thread -> audio chunks lost -> "parts not recognized" symptom.
- Fix: On first detect() failure, permanently switch to EnergyVadBackend. No Silero reinit attempt in callback thread. Updated 3 ResilientVadBackend tests to match new behavior.

**3. Offline test tool (commit 40a0645)**
- tools/test_pipeline_offline.py — feeds research-long-asr/recording-long.wav through EndpointDetector chunk by chunk. Used to validate the perf/safety fixes against the canonical 243s test recording.

**Re-verification (2026-04-20):** Test 1 (legacy), Test 2 (streaming short), Test 3 (long recording) all PASS. 98/98 tests pass.
