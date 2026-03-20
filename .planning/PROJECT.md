# Float Speech-to-Text

## What This Is

A floating Linux desktop widget (GTK3 + Layer Shell) that records speech from the microphone, recognizes it locally via ONNX ASR models, and pastes the text into the active application. Supports Wayland and X11, with app-aware paste methods and optional LLM post-processing via OpenAI API.

## Core Value

Accurate, low-latency local speech-to-text that works reliably for both short commands and long dictations, pasting results directly into whatever app the user is working in.

## Requirements

### Validated

- ✓ Record audio from microphone via sounddevice — existing
- ✓ Recognize speech locally via onnx_asr (gigaam-v3-e2e-rnnt) — existing
- ✓ Alternative ASR model (Whisper EN) via env config toggle — existing
- ✓ Copy recognized text to clipboard (standard or primary selection) — existing
- ✓ Auto-paste into active app via keyboard emulation (wtype) — existing
- ✓ App-specific paste methods (ctrl+v, shift+insert, ctrl+shift+v, middle click) — existing
- ✓ Active window detection for paste method selection — existing
- ✓ LLM post-processing via OpenAI API — existing
- ✓ Floating GTK3 window with Layer Shell support — existing
- ✓ Window position persistence per monitor — existing
- ✓ Settings persistence (model toggle, LLM enabled) — existing
- ✓ Configurable via .env file — existing

### Active

- [ ] Streaming ASR: VAD-based segmentation during recording for long audio support
- [ ] Streaming ASR: Parallel recognition of segments while recording continues
- [ ] Streaming ASR: Transcript assembly with segment ordering and overlap dedup
- [ ] Streaming ASR: Intermediate results written to a file during recognition
- [ ] Smart paste: configurable threshold — short text goes to clipboard, long text saves to file and pastes file path
- [ ] New model: T-one (t-tech/T-one) as additional ASR backend via env config
- [ ] New model: gigaam-ctc-with-lm (waveletdeboshir/gigaam-ctc-with-lm) as additional ASR backend via env config
- [ ] Per-model replacement dictionaries: separate config files named after the model for text post-processing rules

### Out of Scope

- Runtime model switching in UI — env config is sufficient for now
- Real-time streaming paste (typing text as it's recognized) — file-based intermediate output instead
- Mobile or non-Linux platforms — desktop Linux only
- Cloud ASR services — local models only

## Context

**Existing research on streaming ASR:**
- Detailed plan in `STREAMING_ASR_RU_PLAN.md` covering VAD endpointing (Silero + energy fallback), FSM-based segmentation, transcript assembly
- Experiments in `research-long-asr/` directory with a ~243s test recording
- Key finding: full-file recognition crashes on long audio (ONNXRuntime broadcast error), fixed/VAD chunking solves it
- Best tested config: `end_silence_ms=1200, min_segment_s=10, max_segment_s=30` (14 segments, 0 crashes)
- Silero VAD via `onnx_asr` is the primary approach, energy VAD as fallback
- Aggressive short segments (1-3s) degrade quality; minimum segment duration is critical

**New models:**
- Russian ASR leaderboard: https://huggingface.co/spaces/Vikhrmodels/Russian_ASR_Leaderboard
- Comparison article: https://alphacephei.com/nsh/2025/04/18/russian-models.html
- T-one: https://huggingface.co/t-tech/T-one
- gigaam-ctc-with-lm: https://huggingface.co/waveletdeboshir/gigaam-ctc-with-lm

**Architecture:**
- Single-file app (`fstt.py`, ~2800 lines), Redux-style state management
- Effects handle all I/O, services encapsulate domain logic
- Protocol-based dependency injection for testability

## Constraints

- **Architecture**: Single-file `fstt.py` — all changes go into this file (plus config files)
- **ASR runtime**: Must use onnx_asr / onnxruntime for local inference
- **Platform**: Linux only (Wayland primary, X11 fallback)
- **Model config**: Model selection via env vars, not runtime UI
- **Existing research**: Streaming ASR implementation must build on validated hypotheses from `STREAMING_ASR_RU_PLAN.md` and `research-long-asr/`

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| Silero VAD as primary endpointing | Already in onnx_asr stack, tested on long recordings, best quality | — Pending |
| Energy VAD as fallback | Works offline without model download, acceptable quality | — Pending |
| File-based intermediate output | User can tail file; avoids partial paste complexity | — Pending |
| Smart paste threshold for long text | Large clipboard contents are impractical; file path more useful | — Pending |
| Per-model config files by model name | Clean separation, easy to add new models without code changes | — Pending |

---
*Last updated: 2026-03-20 after initialization*
