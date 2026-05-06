# Roadmap: Float Speech-to-Text — Streaming ASR Milestone

**Created:** 2026-03-21
**Granularity:** Standard
**Coverage:** 17/17 v1 requirements

## Phases

- [x] **Phase 1: VAD Backends and Segmentation** - VAD-based audio segmentation with min/max duration enforcement, feature-flagged and independently testable (completed 2026-03-22)
- [ ] **Phase 2: Streaming Session and Transcript Assembly** - Full streaming pipeline: parallel recognition, transcript assembly with dedup, intermediate results file
- [ ] **Phase 3: Multi-Model Support** - Add T-one and gigaam-ctc-with-lm as selectable ASR backends via env config
- [ ] **Phase 4: Per-Model Replacement Dictionaries** - Per-model text correction config files applied after ASR
- [ ] **Phase 5: Smart Paste** - Long transcript routing to file with file path pasted; short transcript uses existing clipboard path unchanged
- [ ] **Phase 6: Polish** - Segment-level progress UI, replacement dictionary hot-reload, and global fallback dictionary

## Phase Details

### Phase 1: VAD Backends and Segmentation
**Goal**: Audio is correctly segmented by VAD into chunks that respect min (10 s) and max (30 s) duration bounds, with the feature flag keeping the legacy path untouched.
**Depends on**: Nothing (first phase)
**Requirements**: SASR-01, SASR-02, SASR-03, SASR-06
**Success Criteria** (what must be TRUE):
  1. With `FSTT_STREAMING_ENABLED=false` (default), the app behaves identically to before — no new code path is active.
  2. With `FSTT_STREAMING_ENABLED=true`, silence in the audio stream triggers a segment boundary at approximately the configured silence threshold (~1200 ms default).
  3. No single segment passed to ASR exceeds 30 seconds, even when the speaker continues without pause.
  4. Segments shorter than ~10 seconds are merged into the next segment rather than dispatched independently.
  5. If Silero VAD is unavailable (no network on first use), the app falls back to energy VAD and logs the reason — no crash or startup failure.
**Plans:** 3/3 plans complete

Plans:
- [ ] 01-01-PLAN.md — VadProtocol, VAD backends (Silero + Energy), AppSettings, SegmentReady action, test scaffold
- [ ] 01-02-PLAN.md — EndpointDetector FSM with min/max duration enforcement and soft/hard max logic
- [ ] 01-03-PLAN.md — SpeechService integration, feature flag wiring, runtime Silero recovery

### Phase 2: Streaming Session and Transcript Assembly
**Goal**: A long recording (2+ minutes) produces a single correctly ordered transcript with no duplicate words at segment boundaries, and partial results are written to a file the user can monitor during recording.
**Depends on**: Phase 1
**Requirements**: SASR-04, SASR-05, SASR-07, SASR-08
**Success Criteria** (what must be TRUE):
  1. A 4-minute recording with `FSTT_STREAMING_ENABLED=true` completes without an ONNXRuntime crash and produces a coherent transcript pasted into the active app.
  2. Words that appear at the end of segment N and the start of segment N+1 appear only once in the final transcript.
  3. Segments are recognized in parallel while recording continues — the ASR worker does not block audio capture.
  4. During recording, a file on disk is updated incrementally with partial transcript text that the user can read with `tail -f`.
  5. Each recording session writes its artifacts to `./recordings/<session_id>/` (path overridable via env); on starting a new recording, only the most recent N sessions are retained (default 10, configurable).
**Plans:** 3/4 plans executed

Plans:
- [x] 02-01-PLAN.md — StreamingSession + TranscriptAssembler (TDD, pure-logic) (completed 2026-05-07)
- [x] 02-02-PLAN.md — StreamingAsrWorker background thread + queue + JSONL + retry + session-id guard (TDD) (completed 2026-05-07)
- [x] 02-03-PLAN.md — Wire StreamingSession + StreamingAsrWorker + TranscriptAssembler into SpeechService (completed 2026-05-07)
- [ ] 02-04-PLAN.md — Offline end-to-end test tool + human verification checkpoint

### Phase 3: Multi-Model Support
**Goal**: Users can select T-one or gigaam-ctc-with-lm as their ASR model via env config, working in both legacy and streaming paths.
**Depends on**: Nothing (independent of Phase 1-2, but benefits from streaming being in place)
**Requirements**: MODL-01, MODL-02
**Success Criteria** (what must be TRUE):
  1. User sets `FSTT_ONNX_ASR_MODEL=t-tech/t-one` and the app recognizes speech using T-one — no crash, no config change needed beyond the env var.
  2. User sets the model env var to `waveletdeboshir/gigaam-ctc-with-lm` and the app loads it via the transformers + torch backend and produces recognized text.
  3. Both new models work correctly with the streaming path (if enabled) and the legacy path.
**Plans**: TBD

### Phase 4: Per-Model Replacement Dictionaries
**Goal**: Each ASR model can have its own text correction rules applied after recognition.
**Depends on**: Phase 3
**Requirements**: MODL-03, MODL-04
**Success Criteria** (what must be TRUE):
  1. If a replacement dictionary config file named after the active model exists, recognized text is post-processed by its rules before pasting.
  2. If no replacement dictionary file exists for the active model, the app works without error.
  3. Replacement rules are applied after ASR but before LLM post-processing (if enabled).
**Plans**: TBD

### Phase 5: Smart Paste
**Goal**: Text longer than a configurable threshold is saved to a file and its path is pasted, while shorter text uses the existing clipboard paste path unchanged.
**Depends on**: Nothing (independent)
**Requirements**: SPST-01, SPST-02, SPST-03
**Success Criteria** (what must be TRUE):
  1. When recognized text length is below `FSTT_LONG_PASTE_THRESHOLD`, it is pasted into the active app exactly as before — no behavior change for short dictations.
  2. When recognized text length is at or above the threshold, the full text is written to a file and the file's absolute path is pasted into the active app.
  3. User can change the threshold by setting `FSTT_LONG_PASTE_THRESHOLD` in their `.env` file and restarting the app, without any code change.
**Plans**: TBD

### Phase 6: Polish
**Goal**: Users see live segment-level progress during long recordings, replacement dictionaries update without restarting the app, and a global fallback dictionary applies when no model-specific file exists.
**Depends on**: Phase 2, Phase 4
**Requirements**: PLSH-01, PLSH-02, PLSH-03
**Success Criteria** (what must be TRUE):
  1. During a long streaming recording, the UI label updates incrementally as each segment is recognized, showing partial transcript progress without waiting for Stop.
  2. When the user edits a replacement dictionary file on disk, the next recognized phrase uses the updated rules without restarting the app.
  3. When no model-specific replacement dictionary exists, a global fallback dictionary file (if present) is applied to recognized text instead.
**Plans**: TBD

## Progress

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. VAD Backends and Segmentation | 3/3 | Complete    | 2026-05-06 |
| 2. Streaming Session and Transcript Assembly | 3/4 | In Progress|  |
| 3. Multi-Model Support | 0/? | Not started | - |
| 4. Per-Model Replacement Dictionaries | 0/? | Not started | - |
| 5. Smart Paste | 0/? | Not started | - |
| 6. Polish | 0/? | Not started | - |

---
*Roadmap created: 2026-03-21*
*Last updated: 2026-05-07 after Plan 02-03 execution*
