# Coding Conventions

**Analysis Date:** 2026-03-20

## Naming Patterns

**Files:**
- Single file architecture: `fstt.py` - main application file
- Test files: `test_*.py` - all test files follow this prefix pattern
- Module/service classes named after their responsibility: `ClipboardService`, `PasteService`, `WindowDetector`, `PostProcessingService`

**Classes:**
- PascalCase for all classes: `ClipboardService`, `PasteRulesConfig`, `WindowPositionPersistence`
- Event/action classes: `UIStart`, `UIStop`, `ASRDone`, `LLMDone` - represents domain events
- Protocol classes (type hints): `ClipboardProtocol`, `PasteProtocol`, `WindowDetectorProtocol`, `PostProcessingProtocol`
- Enum classes use PascalCase: `Phase`, `AudioConfig`, `UIConfig`
- Effect classes: `StartRecordingEffect`, `ASREffect`, `FinalizeEffect`, `RestartEffect` - follow Effect pattern

**Functions:**
- snake_case for all functions: `load_prompt_from_file()`, `get_env_bool()`, `get_monitor_at_cursor()`
- Helper functions use descriptive names with underscore-prefixed private methods: `_copy_primary_wl()`, `_copy_primary_xsel()`, `_copy_primary_gtk()`
- Getter functions: `get_env_bool()`, `get_env_int()`, `get_env_float()` - explicit about return type
- Configuration access functions: `get_paste_method(app_name)`, `get_active_app_id()`

**Variables:**
- snake_case for all variables: `recognized_text`, `auto_paste`, `current_monitor_name`, `rel_x`, `rel_y`
- Private instance variables use underscore prefix: `_copy_primary_wl()`, `_copy_primary_xsel()`
- Configuration variables use full names: `llm_enabled`, `smart_text_processing`, `copy_method`
- State field names are descriptive: `phase`, `error`, `processed_text`

**Types and Type Hints:**
- Union types for action dispatch: `Action = Union[UIStart, UIStop, UIRestart, ...]`
- Protocol classes for interfaces (structural typing): `ClipboardProtocol`, `PasteProtocol`
- Optional types used extensively: `Optional[str]`, `Optional[Gdk.Monitor]`
- Generic List types: `List[str]`, `List[tuple]`

## Code Style

**Formatting:**
- No explicit formatter detected (no `.prettierrc`, `black` config, or `ruff.toml`)
- Line breaks appear to be manually managed
- Import statements use standard Python format with `from __future__ import annotations` at top
- Docstring format: triple-quoted strings describing what functions/classes do

**Linting:**
- No explicit linting config found (no `.flake8`, `pylint.rc`, or `ruff.toml`)
- Code follows PEP 8 naming conventions
- Exception handling logs errors with descriptive messages

## Import Organization

**Order:**
1. Future imports: `from __future__ import annotations`
2. Standard library: `sys`, `wave`, `time`, `json`, `os`, `subprocess`, `shutil`, `threading`, `signal`
3. Third-party: `numpy`, `sounddevice`, `onnx_asr`, `gi`, `dotenv`, `httpx`, `transformers`, `optimum`
4. Relative imports: `from enum import Enum`, `from typing import ...`, `from dataclasses import ...`

**Path Aliases:**
- No path aliases detected - uses absolute imports from project root

**Dynamic Imports:**
- Late imports used for optional dependencies: `import pyclip` inside `copy_standard()` method
- This allows graceful degradation when packages not installed

## Error Handling

**Patterns:**
- try/except blocks with broad `Exception` catching followed by logging
- Specific exception handling for known failures: `except ImportError:` for missing pyclip
- Error logging uses emoji prefixes for clarity:
  - `❌` for errors
  - `⚠️` for warnings
  - `📋` for info
  - `🖱️` for input-specific operations
  - `📺` for monitor information
  - `🔍` for search operations
- Fallback mechanisms: primary copy attempts wl-copy, falls back to xsel, then xclip, then GTK API
- Silent failures in subprocess operations using `subprocess.DEVNULL`

**Error Propagation:**
```python
try:
    # operation
except Exception as e:
    log(f"❌ Error description: {e}")
    return False  # or None
```

## Logging

**Framework:** `print()` to stderr via custom `log()` function

**Function:** `log(message)` at line 816
```python
def log(message):
    """Вывод отладочной информации в stderr"""
    print(message, file=sys.stderr)
```

**Patterns:**
- All logging goes through `log()` function
- Messages use Russian descriptions with English technical details
- Emoji prefixes indicate severity/context
- Logged at key decision points: environment detection, subprocess calls, state transitions
- No conditional log levels (INFO/DEBUG/ERROR) - all messages always logged

## Comments

**When to Comment:**
- Section headers with visual separators (e.g., `# ============================================================================`)
- Class-level docstrings explaining purpose and responsibilities
- Complex logic areas: state transitions, fallback mechanisms
- Configuration explanations in comments next to defaults

**JSDoc/TSDoc:**
- Python docstrings (triple quotes) used for all classes and public methods
- Russian language used throughout docstrings and comments
- Example docstring:
```python
"""
Неизменяемое состояние приложения.

Все изменения состояния проходят через reducer, который возвращает новый экземпляр State.
Это обеспечивает предсказуемые переходы состояний и устраняет race conditions.
"""
```

## Function Design

**Size:**
- Single responsibility principle observed
- Service classes encapsulate related functionality (ClipboardService, PasteService)
- Effect classes handle state transitions and side effects
- Reducer methods keep state logic pure and testable
- Average method length: 10-30 lines

**Parameters:**
- State-based: many methods accept `state: State` as first parameter
- Action-based: event handlers accept action instances (`action: UIStart`)
- Configuration objects passed to constructors for dependency injection
- Optional parameters use `Optional[T] = None` pattern

**Return Values:**
- State transitions return new `State` instance (immutable)
- Service methods return `bool` for success/failure
- Query methods return `Optional[T]` for nullable results
- Async task results wrapped in action objects (`ASRDone`, `LLMDone`)

## Module Design

**Exports:**
- Everything defined in `fstt.py` is implicitly exported
- No explicit `__all__` declaration
- Tests import directly from fstt: `from fstt import State, Phase, PasteRulesConfig, ...`

**Barrel Files:**
- Not used - single monolithic file structure

**Dataclass Pattern:**
- Frozen dataclasses used for immutable events and state: `@dataclass(frozen=True)`
- Regular dataclasses for mutable configuration: `@dataclass` without frozen
- Examples:
  - `State(frozen=True)` - immutable app state
  - `Phase(Enum)` - phase enumeration
  - `AudioConfig(dataclass)` - mutable config
  - `UIStart(frozen=True)` - immutable events

## Redux/Store Pattern

**Core Pattern Observed:**
- Reducer pattern for state management (line 173+)
- Store pattern for centralized state (line 335+)
- Effects system for side effects (StartRecordingEffect, ASREffect, etc.)
- Pure functions in Reducer class - no I/O
- Actions are frozen dataclasses

---

*Convention analysis: 2026-03-20*
