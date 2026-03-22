---
gsd_state_version: 1.0
milestone: v1.0
milestone_name: milestone
status: unknown
last_updated: "2026-03-22T20:46:59.503Z"
progress:
  total_phases: 6
  completed_phases: 1
  total_plans: 3
  completed_plans: 3
---

# Project State: Float Speech-to-Text — Streaming ASR Milestone

## Project Reference

**Core value:** Accurate, low-latency local speech-to-text that works reliably for both short commands and long dictations, pasting results directly into whatever app the user is working in.

**Current focus:** Phase 01 — vad-backends-and-segmentation

**Architecture constraint:** All changes go into `fstt.py` (single-file app, ~2800 lines) plus config files. Redux-style state management; Effects own async I/O; Services contain domain logic.

## Current Position

Phase: 01 (vad-backends-and-segmentation) — EXECUTING
Plan: 3 of 3

## Performance Metrics

| Metric | Value |
|--------|-------|
| Phases total | 6 |
| Phases complete | 0 |
| Requirements total | 17 |
| Requirements complete | 0 |
| Phase 01-vad-backends-and-segmentation P01 | 7 | 2 tasks | 2 files |
| Phase 01-vad-backends-and-segmentation P02 | 4min | 2 tasks | 2 files |
| Phase 01-vad-backends-and-segmentation P03 | 4min | 1 tasks | 2 files |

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

**Last session:** 2026-03-22T20:46:59.501Z
**Next action:** `/gsd:plan-phase 1` to plan Phase 1 (VAD Backends and Segmentation).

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
*Last updated: 2026-03-21 after phase reordering*
