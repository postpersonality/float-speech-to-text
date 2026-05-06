# Requirements: Float Speech-to-Text

**Defined:** 2026-03-21
**Core Value:** Accurate, low-latency local speech-to-text that works reliably for both short commands and long dictations

## v1 Requirements

### Streaming ASR

- [x] **SASR-01**: App segments long recordings using VAD-based endpointing (Silero VAD primary, energy VAD fallback)
- [x] **SASR-02**: Minimum segment duration (~10s) enforced to prevent quality degradation
- [x] **SASR-03**: Maximum segment duration (30s) enforced to prevent ONNXRuntime crash
- [x] **SASR-04**: Segments are recognized in parallel while recording continues
- [x] **SASR-05**: Transcript assembler merges segments with overlap dedup (no duplicate words at boundaries)
- [x] **SASR-06**: Feature flag `FSTT_STREAMING_ENABLED` gates streaming path (off by default); legacy path unchanged when off
- [x] **SASR-07**: Intermediate recognition results written to file during recording (user can tail -f)
- [x] **SASR-08**: Per-recording session artifacts (audio segments, raw ASR results) stored in a dedicated directory; old sessions are auto-cleaned, retaining only the N most recent (default 10, configurable)

### Multi-Model Support

- [ ] **MODL-01**: T-one (t-tech/T-one) available as ASR backend via `FSTT_ONNX_ASR_MODEL` env var
- [ ] **MODL-02**: gigaam-ctc-with-lm (waveletdeboshir/gigaam-ctc-with-lm) available as ASR backend via transformers + torch/torchaudio
- [ ] **MODL-03**: Per-model replacement dictionaries loaded from config files named after the model
- [ ] **MODL-04**: Missing replacement dictionary file is not an error (model works without it)

### Smart Paste

- [ ] **SPST-01**: Text below `FSTT_LONG_PASTE_THRESHOLD` goes to clipboard and pastes as now
- [ ] **SPST-02**: Text at or above threshold saves to file and pastes file path instead
- [ ] **SPST-03**: Threshold configurable via `FSTT_LONG_PASTE_THRESHOLD` env var

### Polish

- [ ] **PLSH-01**: Segment-level progress indication in UI (ASRPartial action with label updates)
- [ ] **PLSH-02**: Replacement dictionary hot-reload (watch mtime, reload without app restart)
- [ ] **PLSH-03**: Global/fallback replacement dictionary used when no model-specific file exists

## v2 Requirements

(None — all requirements are in v1)

## Out of Scope

| Feature | Reason |
|---------|--------|
| Runtime model switching in UI | Env config is the established pattern; avoids state complexity |
| Real-time streaming paste (type-as-recognized) | Worse UX than atomic paste on Stop; file-based monitoring instead |
| Cloud ASR integration | Violates core local/private value proposition |
| Replacement dictionary editor UI | Over-engineered; plain config files editable with any text editor |
| Mobile or non-Linux platforms | Desktop Linux only |

## Traceability

| Requirement | Phase | Status |
|-------------|-------|--------|
| SASR-01 | Phase 1 | Complete |
| SASR-02 | Phase 1 | Complete |
| SASR-03 | Phase 1 | Complete |
| SASR-06 | Phase 1 | Complete |
| SASR-04 | Phase 2 | Complete |
| SASR-05 | Phase 2 | Complete |
| SASR-07 | Phase 2 | Complete |
| SASR-08 | Phase 2 | Complete |
| MODL-01 | Phase 3 | Pending |
| MODL-02 | Phase 3 | Pending |
| MODL-03 | Phase 4 | Pending |
| MODL-04 | Phase 4 | Pending |
| SPST-01 | Phase 5 | Pending |
| SPST-02 | Phase 5 | Pending |
| SPST-03 | Phase 5 | Pending |
| PLSH-01 | Phase 6 | Pending |
| PLSH-02 | Phase 6 | Pending |
| PLSH-03 | Phase 6 | Pending |

**Coverage:**
- v1 requirements: 17 total
- Mapped to phases: 17
- Unmapped: 0

---
*Requirements defined: 2026-03-21*
*Last updated: 2026-03-21 after phase reordering*
