# External Integrations

**Analysis Date:** 2026-03-20

## APIs & External Services

**LLM/AI Services:**
- OpenAI API - Text post-processing using GPT models
  - SDK/Client: httpx (raw HTTP client, not official SDK)
  - Auth: `OPENAI_API_KEY` environment variable
  - Endpoint: `{OPENAI_BASE_URL}/chat/completions` (default: https://api.openai.com/v1)
  - Model: `OPENAI_MODEL` (default: gpt-4o-mini)
  - Implementation: `PostProcessingService.process()` at line 2181 in `fstt.py`

**Hugging Face:**
- Transformer models for speech recognition (alternative to gigaam)
  - Model: `onnx-community/whisper-medium.en_timestamped`
  - SDK: transformers + optimum[onnxruntime]
  - Implementation: `SpeechService` uses `hf_pipeline` for alternative ASR

## Data Storage

**Databases:**
- None - This is a local application with no backend database

**File Storage:**
- Local filesystem only
  - Settings persistence: `~/.config/float-speech-to-text/settings.json`
  - Window position persistence: `~/.config/voice-recognition-window.json`
  - Recording temp file: `recording.wav` (current directory)

**Caching:**
- ONNX model files cached locally after first download (managed by onnx_asr and transformers libraries)
- No explicit caching mechanism

## Authentication & Identity

**Auth Provider:**
- Custom (API key based)
  - Implementation: Bearer token authentication to OpenAI API
  - Stored in: `OPENAI_API_KEY` environment variable (loaded via python-dotenv)
  - Used in: `PostProcessingService.process()` at line 2199 in `fstt.py`
  - Approach: Standard HTTP Authorization header with Bearer scheme

**No user authentication:**
- Application runs locally, no user identity management required

## Monitoring & Observability

**Error Tracking:**
- None detected - No integration with Sentry, Rollbar, or similar services

**Logs:**
- Stderr-based logging via `log()` function
- Format: Simple text messages with emoji prefixes for categorization
- Output: All logs printed to stderr (line 816-818 in `fstt.py`)

**No telemetry:**
- No analytics or telemetry integration
- No crash reporting

## CI/CD & Deployment

**Hosting:**
- Desktop application (Linux only)
- No server deployment - runs locally on user's machine

**CI Pipeline:**
- Not detected - No GitHub Actions, GitLab CI, or other CI configuration found

**Flatpak Support:**
- Flatpak build configuration present (`flatpak-build/` directory)
- Sandbox-aware implementation for clipboard and system integration

## Environment Configuration

**Required env vars:**
- `OPENAI_API_KEY` - Critical for LLM feature
- `OPENAI_BASE_URL` - Optional, defaults to https://api.openai.com/v1
- `OPENAI_MODEL` - Optional, defaults to gpt-4o-mini
- `FSTT_ONNX_ASR_MODEL` - Optional, defaults to gigaam-v3-e2e-rnnt
- `FSTT_LLM_ENABLED` - Optional, defaults to true
- `FSTT_CLIPBOARD_PASTE_ENABLED` - Optional, defaults to true

**Secrets location:**
- `.env` file (not committed to version control)
- Template available at `.env.example` (contains safe examples)

**Note:** `.env` file is in gitignore and never committed. OpenAI API key is sensitive and must not be leaked.

## Webhooks & Callbacks

**Incoming:**
- None - Application is client-only, no webhook endpoints

**Outgoing:**
- HTTP POST to OpenAI API (`/chat/completions` endpoint)
- Implementation: `PostProcessingService.process()` at line 2196 in `fstt.py`
- Error handling: Retries up to `LLM_MAX_RETRIES` times (default 2) with 1-second delays
- Timeout: `LLM_TIMEOUT_SEC` (default 60 seconds)

## System Integration

**Clipboard Backends:**
- **Wayland:** wl-clipboard (command-line utilities)
- **X11:** xsel or xclip (command-line utilities)
- Implementation: `ClipboardService` at line 1700 in `fstt.py`

**Keyboard Input Emulation:**
- **Wayland:** wtype (emulates keyboard input for auto-paste)
- Implementation: `PasteService` at line 1816 in `fstt.py`
- Methods supported:
  - `ctrl_v` - Standard paste
  - `shift_insert` - Terminal paste
  - `ctrl_shift_v` - Terminal alternative paste
  - `middle_click` - Primary selection paste

**Window Manager Integration:**
- GTK Layer Shell (Wayland only) - Creates floating layer windows
- D-Bus (optional, for active window detection) - Via XDG desktop portal or direct access

**Active Window Detection:**
- Implementation: `WindowDetector` class at line 1923 in `fstt.py`
- Detects app-specific paste methods for context-aware text insertion
- Used to apply different paste strategies per application (terminal vs GUI)

## Connection Details

**OpenAI API:**
- Protocol: HTTPS
- Timeout: 60 seconds (configurable via `LLM_TIMEOUT_SEC`)
- Retry strategy: Up to 2 attempts with 1-second delays
- Request format: JSON with messages array and temperature parameter
- Response handling: Parses `choices[0].message.content` from response

**Audio Device:**
- Via sounddevice library
- Detects and uses default audio input device
- Sample rate: 16000 Hz (configurable)
- Channels: 1 (mono, configurable)

---

*Integration audit: 2026-03-20*
