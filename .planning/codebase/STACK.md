# Technology Stack

**Analysis Date:** 2026-03-20

## Languages

**Primary:**
- Python 3 - Entire application (main runtime)

## Runtime

**Environment:**
- Linux (with Wayland and X11 support)
- GTK 3 with Layer Shell support

**Package Manager:**
- pip (Python package manager)
- Lockfile: requirements.txt (present)

## Frameworks

**Core UI:**
- GTK 3 - GUI framework for desktop application
- GtkLayerShell - Wayland layer shell support for floating windows
- PyGObject 3.54.5 - Python bindings for GTK

**Audio Processing:**
- sounddevice 0.5.3 - Audio recording from microphone
- numpy 2.4.0 - Numerical operations on audio data
- wave - Built-in Python module for WAV file handling

**Speech Recognition (ASR):**
- onnx_asr 0.10.0 - ASR model inference (primary: gigaam-v3-e2e-rnnt)
- onnxruntime 1.23.2 - ONNX model runtime
- transformers (Hugging Face) - Alternative Whisper model support
- optimum[onnxruntime] - Optimized model support

**HTTP Client:**
- httpx 0.28.1 - Async-capable HTTP client for OpenAI API calls

**Configuration & Environment:**
- python-dotenv 1.2.1 - Environment variable loading from .env files

**Clipboard/Input Management:**
- pyclip 0.7.0 - Cross-platform clipboard access
- System tools: wl-clipboard (Wayland), xsel/xclip (X11)
- System tools: wtype (keyboard input emulation)

## Key Dependencies

**Critical:**
- sounddevice - Records audio from microphone; required for core functionality
- onnx_asr + onnxruntime - Local speech recognition; core to app purpose
- httpx - Powers OpenAI API integration for text post-processing
- PyGObject + GTK - Provides GUI and system integration

**Infrastructure:**
- numpy - Handles audio waveform data operations
- transformers - Provides alternative ASR model (Whisper English)
- python-dotenv - Loads API keys and configuration from environment

## Configuration

**Environment:**
- Loaded via `.env` file at runtime (handled by python-dotenv)
- Fallback `.env.example` exists at `/.env.example`

**Required Configuration:**
- `OPENAI_API_KEY` - OpenAI API authentication
- `OPENAI_BASE_URL` - OpenAI API endpoint (default: https://api.openai.com/v1)
- `OPENAI_MODEL` - LLM model to use (default: gpt-4o-mini)
- `FSTT_ONNX_ASR_MODEL` - Primary ASR model (default: gigaam-v3-e2e-rnnt)
- `FSTT_ONNX_ASR_MODEL_ALT` - Alternative ASR model for EN (default: onnx-community/whisper-medium.en_timestamped)
- `FSTT_CLIPBOARD_COPY_METHOD` - Copy method: "clipboard" or "primary"
- `FSTT_CLIPBOARD_PASTE_METHOD` - Auto-paste method
- `FSTT_CLIPBOARD_PASTE_ENABLED` - Enable auto-paste feature
- `FSTT_CLIPBOARD_PASTE_DELAY_MS` - Delay before paste (default: 200ms)
- `FSTT_LLM_ENABLED` - Enable LLM post-processing (default: true)
- `FSTT_LLM_TEMPERATURE` - LLM temperature parameter (default: 1.0)
- `FSTT_LLM_MAX_RETRIES` - LLM request retries (default: 2)
- `FSTT_LLM_TIMEOUT_SEC` - LLM request timeout (default: 60s)
- `FSTT_WAV_SAMPLE_RATE` - Audio sample rate (default: 16000)
- `FSTT_WAV_CHANNELS` - Audio channels (default: 1)
- `FSTT_WAYLAND_COMPOSITOR` - Wayland compositor type
- `FSTT_PASTE_DEFAULT_METHOD` - Default paste method: "ctrl_v", "shift_insert", "middle_click"
- `FSTT_PASTE_TERMINAL_APPS` - Terminal apps for special handling (comma-separated)

**Build:**
- No build configuration (pure Python)
- Entry point: `fstt.py` executed directly with `python3 fstt.py`

## Platform Requirements

**Development:**
- Python 3.x
- GTK 3 development headers
- gir1.2-gtk-layer-shell (Wayland layer shell bindings)
- PortAudio development headers (for sounddevice)
- System clipboard tools

**Production:**
- Linux with X11 or Wayland display server
- GTK 3 runtime
- System clipboard utilities (wl-clipboard for Wayland, xsel/xclip for X11)
- wtype (for keyboard input emulation in Wayland)
- Network connectivity to OpenAI API (for LLM post-processing)

---

*Stack analysis: 2026-03-20*
