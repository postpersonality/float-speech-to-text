# Architecture

**Analysis Date:** 2026-03-20

## Pattern Overview

**Overall:** Redux-style state management with effects-based side effect handling

**Key Characteristics:**
- Pure immutable state (`State` dataclass with frozen=True)
- Unidirectional data flow: UI → Actions → Reducer → State → Subscribers
- Effects system handles all I/O operations (async tasks, timers, file persistence)
- Protocol-based dependency injection for loose coupling between layers
- Single-threaded GUI with async background tasks via thread pool

## Layers

**State Management (Redux Core):**
- Purpose: Centralized state container and action dispatcher
- Location: `fstt.py` lines 42-410 (`State`, `Reducer`, `Store` classes)
- Contains: Immutable state object, pure reducer function, dispatcher/subscriptions
- Depends on: Action types (dataclasses)
- Used by: Effects, UI components, entire application

**Effects (Side Effects Handlers):**
- Purpose: Execute I/O operations and async tasks triggered by state transitions
- Location: `fstt.py` lines 412-810 (all `*Effect` classes)
- Contains: `StartRecordingEffect`, `ASREffect`, `LLMEffect`, `FinalizeEffect`, `RestartEffect`, `SettingsPersistenceEffect`, `WindowPersistenceEffect`
- Depends on: Services (Speech, Clipboard, Paste, PostProcessing), AsyncTaskRunner, configuration
- Used by: Store dispatcher

**Services (Business Logic):**
- Purpose: Encapsulate domain logic for specific concerns
- Location: `fstt.py` lines 1700-2240
- Contains:
  - `ClipboardService` (lines 1700-1813): Copy to standard clipboard or primary selection
  - `PasteService` (lines 1816-1920): Emulate keyboard shortcuts for pasting
  - `WindowDetector` (lines 1923-1994): Query active window via subprocess
  - `SpeechService` (lines 1997-2170): Audio recording and ASR using sounddevice + onnx_asr/Whisper
  - `PostProcessingService` (lines 2172-2240): LLM-based text post-processing via OpenAI API
- Depends on: External libraries (sounddevice, transformers, httpx), system commands (wtype, cosmic-active-window)
- Used by: Effects

**Configuration:**
- Purpose: Centralize settings and constants
- Location: `fstt.py` lines 1260-1495
- Contains: `AudioConfig`, `UIConfig`, `AppSettings`, `PasteRulesConfig`, `WindowPositionPersistence`, `AppConfig`
- Depends on: Environment variables
- Used by: Services, Effects, UI

**UI Layer:**
- Purpose: GTK3 user interface and event handling
- Location: `fstt.py` lines 2240-2756 (`RecognitionWindow` class)
- Contains: Window initialization, button handlers, monitor management, drag-and-drop
- Depends on: Redux Store (dispatch), configuration, GTK3 libraries (Gtk, GtkLayerShell, Gdk)
- Used by: Main entry point

**Entry Point:**
- Purpose: Bootstrap the application
- Location: `fstt.py` lines 2758-2790 (`main()` function)
- Contains: App initialization, signal handlers, GTK application setup
- Depends on: All layers above
- Used by: Python runtime

## Data Flow

**User Interaction → Recording → Recognition → Paste:**

1. User clicks record button → `on_button_clicked()` → `store.dispatch(UIStart())`
2. Reducer transitions `IDLE` → `RECORDING`
3. `StartRecordingEffect` triggers → calls `speech.start()`
4. Audio stream flows into `SpeechService.recording[]` buffer
5. User clicks stop → `on_button_clicked()` → `store.dispatch(UIStop())`
6. Reducer transitions `RECORDING` → `PROCESSING`
7. `ASREffect` runs async task:
   - `speech.stop_and_recognize(use_alt_model)` → processes audio, saves WAV, runs ASR model
   - Returns recognized text
   - Dispatches `ASRDone(text)`
8. Reducer handles `ASRDone`, transitions to `IDLE`
9. `FinalizeEffect` triggers on `ASRDone`:
   - Determines active app window via `WindowDetector`
   - Looks up paste method via `PasteRulesConfig`
   - Copies text to appropriate clipboard via `ClipboardService`
   - Schedules delayed paste via `GLib.timeout_add()` → calls `PasteService.paste(method)`
10. Text appears in target application

**State Subscriptions:**
- UI components subscribe to store via `store.subscribe(_render_state)`
- On every state change, `_render_state()` re-renders UI (button labels, sensitivity)
- On monitor changes, position is recalculated and applied via `GtkLayerShell`

**State Persistence:**
- Window position saved/loaded per monitor via `WindowPositionPersistence`
- Settings (model toggle) saved/loaded via `SettingsPersistenceEffect`
- Both triggered by Redux state changes

## Key Abstractions

**Action Types:**
- Purpose: Represent immutable events/intentions
- Examples: `UIStart`, `UIStop`, `ASRDone`, `LLMDone`, `WindowPositionChanged`
- Pattern: Frozen dataclasses, union type `Action` for type safety

**Protocols (Abstract Interfaces):**
- Purpose: Define contracts for services without coupling to implementations
- Examples:
  - `SpeechProtocol` (lines 1228-1246): Recording/recognition interface
  - `ClipboardProtocol` (lines 1200-1210): Clipboard interface
  - `PasteProtocol` (lines 1212-1218): Paste interface
  - `WindowDetectorProtocol` (lines 1220-1226): Window detection interface
  - `PostProcessingProtocol` (lines 1249-1254): Text processing interface
- Pattern: Used for dependency injection and testability (see `tests/test_paste_rules.py` for mocking)

**ServiceFactory:**
- Purpose: Create services with dependency injection support
- Location: `fstt.py` lines 1603-1693
- Pattern: Lazy initialization of default classes, allows test overrides

**Configuration Objects:**
- Purpose: Group related settings with environment variable parsing
- Examples: `AudioConfig`, `UIConfig`, `AppSettings`, `PasteRulesConfig`
- Pattern: Class attributes with defaults, read from env via `get_env_*()` helpers

## Entry Points

**main() function:**
- Location: `fstt.py` lines 2758-2790
- Triggers: `python fstt.py`
- Responsibilities:
  - Create `RecognitionWindow` with default services/config
  - Create GTK3 `Gtk.Application`
  - Wire up signal handlers (Ctrl+C, SIGTERM)
  - Start GTK event loop

**RecognitionWindow.create_with_defaults():**
- Location: `fstt.py` lines 2240-2330 (constructor chain)
- Triggers: Called from `main()`
- Responsibilities:
  - Initialize config
  - Create all services via `ServiceFactory`
  - Create Redux store with reducer and effects list
  - Set initial state (load from persistence)

## Error Handling

**Strategy:** Suppress errors in effects, dispatch error states, log to stderr

**Patterns:**
- Effects catch exceptions, return error via action (e.g., `ASRDone(text=None, error=str(e))`)
- Reducer handles error states by transitioning to `IDLE` and storing error in `state.error`
- UI displays nothing by default (error field not used in current UI)
- All logging goes to `stderr` via custom `log()` function (lines 816-818)

**Specific Error Handling:**
- ASR model load failure (line 2119-2122): Returns `None`, effect dispatches `ASRDone` with error
- Missing LLM API key (line 2183-2185): Returns original text, no error
- Clipboard operations (lines 1706-1719): Try pyclip, fallback to wl-copy/xsel/xclip, return False
- Primary selection fallback (lines 1721-1739): Try wl-copy → xsel → xclip → GTK API
- Subprocess timeout (line 1971, 1986-1988): Catch `TimeoutExpired`, return None
- Window detection failure (line 1961-1963, 1989-1994): Gracefully fallback to default method

## Cross-Cutting Concerns

**Logging:**
- Mechanism: `log(message)` function (lines 816-818) prints to stderr
- Emoji prefixes for different log levels: ✅ (success), ❌ (error), ⚠️ (warning), ℹ️ (info), 🎤 (audio), 📝 (recognized), etc.
- All major operations logged

**Validation:**
- Reducer validates state transitions (e.g., `if state.phase != Phase.IDLE: return state`)
- Environment parsing with defaults (lines 1262-1283)
- ASR result filtering: empty text treated as failure
- Monitor checks: graceful fallback to first monitor if none found

**Authentication:**
- OpenAI API key read from `OPENAI_API_KEY` env var
- Missing key: LLM processing disabled, logs warning
- No token refresh: assumes key validity

**Thread Safety:**
- Audio stream: Protected by `_stream_lock` (threading.Lock) in `SpeechService` (lines 2008, 2045, 2065, 2078)
- State updates: Protected by `_lock` in `Store` (lines 361, 397-401)
- Callback scheduling: GLib queue is thread-safe, effects dispatch via `GLib.idle_add()`
- UI updates: Always go through Redux → subscriber → `_render_state()` in main thread

**Configuration Hot Reload:**
- Settings persistence effect (lines 721-775) saves on `UIToggleAltModel`
- Window position persistence effect (lines 777-809) saves on manual drag
- No live reload: changes apply after app restart
