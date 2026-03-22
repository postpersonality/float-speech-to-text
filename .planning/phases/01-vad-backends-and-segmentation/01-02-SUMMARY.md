---
phase: 01-vad-backends-and-segmentation
plan: 02
subsystem: audio
tags: [vad, fsm, segmentation, endpoint-detection, tdd, numpy, enum]

# Dependency graph
requires:
  - 01-01 (VadProtocol, VadConfig, SegmentReady — interfaces EndpointDetector depends on)
provides:
  - EndpointDetector: three-state FSM segmentation engine (VadProtocol DI, callbacks)
  - _DetectorState: enum with WAITING_FOR_SPEECH, IN_SPEECH, TRAILING_SILENCE
affects:
  - 01-vad-backends-and-segmentation/plan-03 (SpeechService integrates EndpointDetector)

# Tech tracking
tech-stack:
  added: []
  patterns:
    - EndpointDetector uses Enum for FSM state (from stdlib enum — already imported)
    - feed_audio() accumulates chunks then calls VAD on full buffer (not per-chunk, avoids Silero overhead)
    - _in_soft_max_mode flag lowers effective silence threshold from 1200ms to 650ms
    - stop-flush merge: prev_segment_tail (last 300ms) prepended if combined <= hard_max
    - Soft max entry only when speech continues to buffer end (not triggered during trailing silence)

key-files:
  created: []
  modified:
    - fstt.py
    - tests/test_vad_segmentation.py

key-decisions:
  - "Soft max mode only entered from IN_SPEECH when speech reaches buffer end (not from TRAILING_SILENCE) — prevents incorrect soft_max close_reason when buffer accumulates silence on top of speech"
  - "feed_audio() runs VAD on full accumulated buffer per call — simpler FSM logic, matches test expectations where MockVad returns precomputed results per call index"

patterns-established:
  - "ENDPOINT DETECTOR section added between VAD BACKENDS and ФАБРИКА СЕРВИСОВ in fstt.py"
  - "_check_trailing_silence() isolates silence threshold logic — used from both IN_SPEECH and TRAILING_SILENCE paths"

requirements-completed:
  - SASR-02
  - SASR-03

# Metrics
duration: 4min
completed: 2026-03-22
---

# Phase 1 Plan 2: EndpointDetector FSM Summary

**EndpointDetector three-state FSM (WAITING/IN_SPEECH/TRAILING_SILENCE) with min-segment merge, hard-max 300ms overlap cut, soft-max micro-pause mode, and stop-flush merge logic; 12 new tests green, 88 total passing**

## Performance

- **Duration:** 4 min
- **Started:** 2026-03-22T20:34:35Z
- **Completed:** 2026-03-22T20:38:43Z
- **Tasks:** 2 (TDD RED + GREEN)
- **Files modified:** 2

## Accomplishments

- `_DetectorState` enum with three states added to fstt.py
- `EndpointDetector` class implemented in new ENDPOINT DETECTOR section of fstt.py
- FSM covers all transitions: speech detection, trailing silence, hard/soft max cuts
- `flush_stop()` implements full merge logic from CONTEXT.md stop-while-buffering spec
- 12 new unit tests cover all specified behaviors; no regressions in existing 76 tests
- Full suite: 88 tests green (excluding test_clipboard_logic.py which was pre-broken)

## Task Commits

Each task was committed atomically:

1. **Task 1: Write failing EndpointDetector tests (RED phase)** - `73eb617` (test)
2. **Task 2: Implement EndpointDetector FSM (GREEN phase)** - `e753b14` (feat)

_Note: TDD tasks — test commit (RED) then feat commit (GREEN)_

## Files Created/Modified

- `tests/test_vad_segmentation.py` — Added 557 lines: MockVad class, _make_audio helper, TestEndpointDetector class with 12 test methods; also updated imports to include EndpointDetector and _DetectorState
- `fstt.py` — Added 192 lines: `_DetectorState` enum, `EndpointDetector` class in new ENDPOINT DETECTOR section; placed between VAD BACKENDS and ФАБРИКА СЕРВИСОВ

## Decisions Made

- **Soft max entry timing:** Soft max mode is only entered from `IN_SPEECH` when speech continues to the end of the buffer (last VAD segment end == total_samples). It is NOT entered when we are transitioning to TRAILING_SILENCE — that would incorrectly label a silence-bounded segment as "soft_max" when the actual speech portion never reached soft_max_segment_s.

- **Full buffer VAD call per feed_audio:** Rather than running VAD on just the new chunk, `feed_audio()` runs VAD on the entire accumulated buffer each time. This matches the test's MockVad pattern (explicit per-call response lists) and avoids complexity of tracking partial-buffer VAD state. In production use, Silero handles internal state and works correctly on accumulated buffers.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Bug] Fixed soft_max mode entry condition**
- **Found during:** Task 2 verification (test_stop_flush_merge_exceeds_hard_max failure)
- **Issue:** Initial implementation entered soft_max mode whenever accumulated buffer duration >= soft_max_segment_s, regardless of FSM state. When a test had soft_max_segment_s=12s and fed 11s speech + 2s silence = 13s total, the buffer exceeded soft_max threshold, triggering soft_max mode in TRAILING_SILENCE. This caused the emit close_reason to be "soft_max" instead of "silence".
- **Root cause:** Soft max should represent "speech has been going on continuously for X seconds without a pause" — not "total buffer exceeds X seconds." The 2s of silence should not count toward the soft_max trigger.
- **Fix:** Moved soft_max mode entry check inside the `IN_SPEECH` branch, only when speech continues to buffer end (`last_end >= self._total_samples`). Also re-checks when transitioning from TRAILING_SILENCE back to IN_SPEECH.
- **Files modified:** fstt.py
- **Commit:** `e753b14`

---

**Total deviations:** 1 auto-fixed (Rule 1 bug)
**Impact on plan:** Fix improves semantic correctness of soft_max logic. No scope creep.

## Issues Encountered

- `/usr/bin/python3` from plan verify commands is not the project Python. Used `python3` (asdf shim) for all test runs, as noted in execution_context important_notes.

## User Setup Required

None.

## Next Phase Readiness

- `EndpointDetector` ready for `SpeechService` integration (plan 03)
- `VadProtocol`, `VadConfig`, `create_vad_backend()` all available
- No blockers

---
*Phase: 01-vad-backends-and-segmentation*
*Completed: 2026-03-22*

## Self-Check: PASSED

- tests/test_vad_segmentation.py: FOUND
- fstt.py: FOUND
- 01-02-SUMMARY.md: FOUND
- commit 73eb617: FOUND
- commit e753b14: FOUND
