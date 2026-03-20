# Codebase Structure

**Analysis Date:** 2026-03-20

## Directory Layout

```
float-speech-to-text/
├── fstt.py                          # Single monolithic application file (2790 lines)
├── requirements.txt                 # Python dependencies
├── .env.example                     # Environment variable template
├── .env                             # Environment configuration (not in git)
├── prompt.md                        # LLM system prompt file (if exists)
├── recording.wav                    # Temporary audio file (created at runtime)
├── tests/
│   ├── test_paste_rules.py          # Unit tests for paste routing and window detection
│   └── test_clipboard_logic.py      # Unit tests for clipboard operations
├── tools/
│   └── paste-spike-test.sh          # Spike test script for paste methods
├── .planning/
│   └── codebase/                    # Analysis documents (this directory)
├── research-long-asr/               # Research data and results
├── flatpak-build/                   # Flatpak build artifacts
├── .idea/                           # JetBrains IDE configuration
├── __pycache__/                     # Python bytecode cache
└── .git/                            # Git repository

```

## Directory Purposes

**Project Root:**
- Purpose: Main application and configuration files
- Contains: Single-file application, requirements, environment setup
- Key files: `fstt.py` (entire application), `requirements.txt` (dependencies), `.env.example`

**tests/:**
- Purpose: Unit test suite
- Contains: Test modules with 100% mocks for external dependencies
- Key files:
  - `test_paste_rules.py`: Tests for PasteRulesConfig, WindowDetector, PasteService, FinalizeEffect
  - `test_clipboard_logic.py`: Tests for clipboard operations (not read yet)

**tools/:**
- Purpose: Development and testing utilities
- Contains: Spike test scripts for validating paste method behavior
- Key files: `paste-spike-test.sh`

**research-long-asr/:**
- Purpose: Experimental data for long audio recording handling
- Contains: Test recordings and ASR endpoint results with different configurations

**flatpak-build/ and other infrastructure:**
- Purpose: Distribution and deployment
- Contains: Flatpak metadata, build artifacts

## Key File Locations

**Entry Points:**
- `fstt.py` lines 2758-2790: `main()` function - starts GTK application
- `fstt.py` line 2762: `RecognitionWindow.create_with_defaults()` - creates app instance

**Configuration:**
- `fstt.py` lines 1286-1495:
  - `AudioConfig`: Audio recording parameters
  - `UIConfig`: UI constants, icons, CSS
  - `AppSettings`: Behavior toggles, API keys, timeouts
  - `PasteRulesConfig`: Per-app paste method routing
  - `WindowPositionPersistence`: Monitor-specific window position storage
  - `AppConfig`: Configuration aggregator

**Core Logic:**
- `fstt.py` lines 42-332: Redux state management (`State`, `Reducer`, `Store`)
- `fstt.py` lines 412-810: Effects (side effect handlers)
- `fstt.py` lines 1700-2170: Services (business logic for core domains)
- `fstt.py` lines 2240-2756: UI and event handling (`RecognitionWindow`)

**Testing:**
- `tests/test_paste_rules.py`: Comprehensive tests for paste routing, window detection, clipboard, and finalization
- `tests/test_clipboard_logic.py`: (not yet inspected)

## Naming Conventions

**Files:**
- Single-file application: `fstt.py` (float-speech-to-text.py)
- Tests: `test_*.py` (pytest convention)
- Temporary files: `recording.wav`, `__pycache__/`

**Classes:**
- Service classes: `*Service` (e.g., `SpeechService`, `ClipboardService`)
- Effect classes: `*Effect` (e.g., `StartRecordingEffect`, `ASREffect`)
- Protocol/Interface classes: `*Protocol` (e.g., `SpeechProtocol`, `ClipboardProtocol`)
- Configuration classes: `*Config` (e.g., `AudioConfig`, `AppConfig`)
- Manager classes: `*Manager` (e.g., `MonitorManager`)
- Action/Event classes: Capitalized, descriptive (e.g., `UIStart`, `ASRDone`, `WindowPositionChanged`)

**Functions:**
- Private methods: `_method_name` (e.g., `_init_stream()`, `_recognize()`)
- Public methods: `method_name` (e.g., `start()`, `stop()`, `dispatch()`)
- Utility functions: `snake_case` (e.g., `log()`, `get_env_bool()`, `load_prompt_from_file()`)

**Variables:**
- State/data objects: `state`, `action`, `prev`, `next` (in reducer context)
- Abbreviations: `asr` (automatic speech recognition), `llm` (large language model), `pp` (post-processing)
- UI elements: `button`, `window`, `box` (standard GTK naming)

**Types:**
- Protocol types: `*Protocol` suffix
- Union types: `Action = Union[...]`
- Config classes: `*Config` suffix
- Service classes: `*Service` suffix

## Where to Add New Code

**New Feature (Speech-to-Text Enhancement):**
- Primary code: Add methods to `SpeechService` (lines 1997-2170)
- Redux integration: Add new action type (with other actions, lines 86-170), add reducer handler (lines 173-332), add effect if needed (lines 412-810)
- Tests: Add test class to `tests/test_paste_rules.py` or create `tests/test_speech.py`
- Configuration: Add settings to `AppSettings` class (lines 1356-1383) or new config class

**New Paste Method/Routing Logic:**
- Primary code: Extend `PasteRulesConfig` (lines 1386-1448) or `PasteService` (lines 1816-1920)
- Integration: Update `FinalizeEffect.copy_paste()` method (lines 594-636)
- Tests: Add test case to `TestPasteRulesConfig` or `TestPasteService` in `tests/test_paste_rules.py`
- Configuration: Add new `FSTT_PASTE_*` environment variables

**UI Enhancement:**
- Button/Layout: Modify `_create_ui_elements()` (lines 2637-2676)
- Event handlers: Add new `on_*_clicked()` method to `RecognitionWindow`
- State rendering: Update `_render_state()` method (lines 2430-2500)
- Redux integration: Add new action type and reducer handler
- Styling: Update `CSS_STYLES` in `UIConfig` (lines 1316-1353)

**Clipboard/Selection Enhancement:**
- Primary code: Extend `ClipboardService` (lines 1700-1813)
- Integration: Update `FinalizeEffect.copy_paste()` to use new method
- Tests: Add test to `test_clipboard_logic.py`

**Window/Monitor Management:**
- Primary code: Extend `MonitorManager` (lines 834-1185)
- Integration: Update `RecognitionWindow` monitor handling
- Redux state: Update `State` dataclass with new fields if needed (lines 56-84)

**Utilities:**
- Shared helpers: Add to bottom of file before `main()` (around line 2700+)
- Configuration helpers: Add to config section (lines 1262-1495)

## Special Directories

**tests/:**
- Purpose: Isolated unit test suite
- Generated: No (manually written)
- Committed: Yes (part of repo)
- Note: All external dependencies (gi, sounddevice, onnx_asr, etc.) are mocked before importing `fstt.py`

**__pycache__/:**
- Purpose: Python bytecode cache
- Generated: Yes (Python runtime creates this)
- Committed: No (in .gitignore)

**research-long-asr/:**
- Purpose: Experimental data for ASR research
- Generated: Yes (test data from recording experiments)
- Committed: Yes (test results tracked for regression detection)
- Note: Different endpoint and parameter combinations tested for long audio handling

**flatpak-build/, .flatpak-builder/:**
- Purpose: Flatpak distribution packaging
- Generated: Yes (build artifacts)
- Committed: Partial (metadata committed, build artifacts in .gitignore)

**Tools (paste-spike-test.sh):**
- Purpose: Manual testing of paste methods
- Generated: No (development script)
- Committed: Yes (untracked per git status)
- Usage: `bash tools/paste-spike-test.sh` to test paste mechanisms

## Code Organization in fstt.py

The single file is organized logically in sections:

```
Lines 1-41:         Imports and module docstring
Lines 42-410:       Redux architecture (State, Reducer, Store)
Lines 412-810:      Effects (all side effect handlers)
Lines 811-1195:     Support classes (AsyncTaskRunner, MonitorManager)
Lines 1200-1255:    Protocol definitions (interfaces)
Lines 1257-1495:    Configuration (all *Config classes)
Lines 1603-1693:    ServiceFactory (dependency injection)
Lines 1695-2170:    Services (Speech, Clipboard, Paste, WindowDetector)
Lines 2172-2240:    PostProcessingService (LLM integration)
Lines 2240-2756:    RecognitionWindow (UI layer)
Lines 2758-2790:    Entry point (main function)
```

## File Path Usage in Documentation

When referencing code in implementation plans, use full paths with backticks:

- Service implementations: ``fstt.py`` (monolithic, all in one file)
- Specific classes/methods: Cite line numbers for clarity
  - Example: `State` dataclass at `fstt.py` lines 56-84
  - Example: `SpeechService.start()` at `fstt.py` lines 2036-2054
- Test files: `tests/test_paste_rules.py`, `tests/test_clipboard_logic.py`
- Configuration: `fstt.py` lines 1286-1495
- Entry point: `fstt.py` line 2758 (`main()`)

## Monolithic Design Rationale

The entire application is intentionally designed as a single "God file" (as noted in line 5 comment). This is a deliberate architectural choice because:

1. **Small scope**: ~2800 lines total, manageable as one file
2. **Simple dependency graph**: No circular dependencies between modules
3. **Startup performance**: No module loading overhead
4. **Distribution**: Single-file deployment (important for Flatpak)
5. **Testing approach**: Mocks external dependencies at import time, doesn't split code into modules

This architecture is appropriate for this application. When the codebase grows beyond 5000+ lines or circular dependencies emerge, refactoring into modules would be warranted.
