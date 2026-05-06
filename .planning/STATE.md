---
gsd_state_version: 1.0
milestone: v1.0
milestone_name: milestone
status: unknown
stopped_at: Completed 02-03-PLAN.md (SpeechService streaming integration). 159 tests passing.
last_updated: "2026-05-06T22:01:06.641Z"
progress:
  total_phases: 6
  completed_phases: 1
  total_plans: 7
  completed_plans: 6
---

# Project State: Float Speech-to-Text — Streaming ASR Milestone

## Project Reference

**Core value:** Accurate, low-latency local speech-to-text that works reliably for both short commands and long dictations, pasting results directly into whatever app the user is working in.

**Current focus:** Phase 02 — streaming-session-and-transcript-assembly

**Architecture constraint:** All changes go into `fstt.py` (single-file app, ~2800 lines) plus config files. Redux-style state management; Effects own async I/O; Services contain domain logic.

## Current Position

Phase: 02 (streaming-session-and-transcript-assembly) — EXECUTING
Plan: 4 of 4 (next: 02-04-PLAN.md — offline test tool / end-to-end validation on 243s recording)

## Performance Metrics

| Metric | Value |
|--------|-------|
| Phases total | 6 |
| Phases complete | 1 |
| Requirements total | 17 |
| Requirements complete | 2 |
| Phase 01-vad-backends-and-segmentation P01 | 7 | 2 tasks | 2 files |
| Phase 01-vad-backends-and-segmentation P02 | 4min | 2 tasks | 2 files |
| Phase 01-vad-backends-and-segmentation P03 | 4min | 1 tasks | 2 files |
| Phase 02-streaming-session-and-transcript-assembly P01 | 3min | 2 tasks | 2 files |
| Phase 02-streaming-session-and-transcript-assembly P02 | 3min | 1 tasks | 2 files |
| Phase 02-streaming-session-and-transcript-assembly P03 | 4min | 2 tasks | 3 files |

## Accumulated Context

### Key Decisions

| Decision | Rationale |
|----------|-----------|
| Silero VAD as primary endpointing | Already in onnx_asr stack, empirically tested on 243s recording, best quality |
| Energy VAD as fallback | No network required, pure Python, acceptable quality as fallback |
| `min_speech_duration_ms` ~10s hard floor | Validated experimentally — shorter segments raise WER from 0.767 to 0.852 |
| `max_segment_s=30` hard ceiling | ONNXRuntime crashes above this; must be enforced at every recognition call site |
| File-based intermediate output | User can `tail -f`; avoids partial paste complexity |
| Smart paste threshold for long text | Large clipboard contents impractical; file path is more useful |
| Per-model config files by model name | Clean separation, no code changes to add new models |
| `FSTT_STREAMING_ENABLED` feature flag | Legacy short-phrase path must remain untouched when streaming is off |
| gigaam-ctc-with-lm via transformers+torch | User confirmed in scope despite incompatibility with onnx_asr stack |
| Streaming ASR is top priority | User wants crash fix and long recording support before new models |
| Test mock isolation via _fstt_module.onnx_asr | sys.modules["onnx_asr"] differs from fstt.py binding when multiple test files replace it; access via `import fstt as _fstt_module; _fstt_module.onnx_asr` |
| Soft max mode entry in IN_SPEECH only | Only enter soft_max mode when speech reaches buffer end (not from TRAILING_SILENCE) — prevents incorrect close_reason when silence accumulates on top of speech |
| EndpointDetector full-buffer VAD calls | feed_audio() runs VAD on full accumulated buffer per call — simpler FSM, matches MockVad test pattern |
| StreamingSession.cleanup_old_sessions never raises | Per-rmtree try/except + outer try/except so a single permission error cannot block a new recording |
| TranscriptAssembler missing-JSONL = empty | FileNotFoundError treated as 0 records so finalize is robust to a crash before the worker writes anything |
| Dedup: normalization for matching only, original tokens preserved | Lowercase + trailing-punctuation strip used to find overlap; the kept tail of segment N+1 retains original casing/whitespace |
| Phase 2 env naming pattern locked | FSTT_RECORDINGS_DIR, FSTT_RECORDINGS_KEEP_LAST, FSTT_ASR_MAX_ATTEMPTS, FSTT_ASR_RETRY_REINIT_MODEL, FSTT_DEDUP_WINDOW_WORDS |
| StreamingAsrWorker: single daemon thread + queue.Queue with task_done/join; sentinel-driven shutdown | FIFO ordering matches Phase 2 CONTEXT.md decision; daemon avoids blocking app exit; sentinel + thread.join is the cleanest cross-thread shutdown pattern |
| Worker captures session_id at construction; is_session_active(sid) checked before every disk write | Stale results from prior recordings (e.g. ASR outliving stop+restart) cannot bleed into a newer session's transcript.jsonl — STATE.md flagged this as critical pitfall |
| Worker task_done() in finally clause | drain() must never hang; an exception in _process must not strand a queue item |
| WAV written before FIRST recognize attempt only; retries reuse on-disk WAV | Avoids redundant I/O between attempts; enables manual debugging of segments that failed all retries |
| All ASR exceptions are retryable (no exception classification) | Matches CONTEXT.md decision; simpler contract; max_attempts=2 default already bounds the retry cost |
| SpeechService streaming start order locked | cleanup -> session+dirs -> active_session_id -> ASR model preload -> worker spawn -> EndpointDetector — first SegmentReady can never reach a missing worker |
| SpeechService streaming stop order: flush_stop -> drain -> stop -> assemble -> deactivate -> write final.txt | Deactivation between assemble and write ensures the assembler reads the just-written JSONL while any future stragglers are dropped by the guard |
| is_session_active wired as closure (lambda sid, self=self: sid == self._active_session_id) | Reads SpeechService state at call time, not a snapshot, so deactivation in stop_and_recognize invalidates the guard immediately |

### Critical Pitfalls (from research)

- VAD parameter names: use `min_silence_duration_ms`, `min_speech_duration_ms`, `max_speech_duration_s` — NOT the names in STREAMING_ASR_RU_PLAN.md
- Stale session results: `session_id` guard must be in place before any concurrent workers are added
- Model loading race: `_model_lock` needed before concurrent workers; existing `_stream_lock` does not cover model init
- Boundary duplicates: suffix/prefix dedup in `TranscriptAssembler` must be tested with explicit boundary cases
- Intermediate file writes: `TranscriptAssembler` is sole writer; use atomic rename to prevent torn reads

### Todos

- [ ] Run T-one quality comparison on representative microphone recordings before deciding if it should be the default
- [ ] Validate energy VAD adaptive noise floor against test recording before shipping fallback as production-quality
- [ ] Start smart paste threshold at 500 chars default; revisit based on actual usage
- [ ] Correct requirements.txt version pin from `0.10.0` to `0.9.1`

### Blockers

None.

## Session Continuity

**Last session:** 2026-05-06T22:01:06.639Z
**Stopped at:** Completed 02-03-PLAN.md (SpeechService streaming integration). 159 tests passing.
**Next action:** `/gsd:execute-plan 02 04` to execute Plan 02-04 (offline test tool / end-to-end validation on the canonical 243s recording).

### Research Flags

| Phase | Research needed? | Notes |
|-------|-----------------|-------|
| Phase 1 | No | Silero VAD API verified from installed source; energy VAD is pure Python |
| Phase 2 | No external research | High internal threading complexity — plan explicit unit tests for `TranscriptAssembler` and `EndpointDetector` FSM before writing `StreamingSpeechSession` |
| Phase 3 | No | Direct onnx_asr API calls for T-one; transformers pattern for gigaam-ctc-with-lm |
| Phase 4 | No | JSON config; `re.sub` — no unknowns |
| Phase 5 | No | File I/O in existing `FinalizeEffect` — no unknowns |
| Phase 6 | No | UI label dispatch and mtime polling are established patterns in codebase |

---
*State initialized: 2026-03-21*
*Last updated: 2026-05-07 after Plan 02-03 execution*
