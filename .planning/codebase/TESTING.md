# Testing Patterns

**Analysis Date:** 2026-03-20

## Test Framework

**Runner:**
- unittest (Python standard library)
- No test runner config file found (no pytest.ini, setup.cfg, or tox.ini)

**Assertion Library:**
- unittest.TestCase built-in assertions: `assertEqual()`, `assertIsNone()`, `assert_called_with()`, `assert_called_once()`

**Run Commands:**
```bash
python -m pytest tests/              # Run all tests (if pytest installed)
python -m unittest discover tests/   # Run all tests with unittest discovery
python tests/test_paste_rules.py     # Run specific test file
```

## Test File Organization

**Location:**
- Tests located in `tests/` directory parallel to main code
- Main application: `/home/nikolayseliverstov/Projects/float-speech-to-text/fstt.py`
- Test directory: `/home/nikolayseliverstov/Projects/float-speech-to-text/tests/`

**Naming:**
- Test files: `test_*.py` prefix (unittest discovery pattern)
- Test classes: `Test<Subject>` (e.g., `TestPasteRulesConfig`, `TestWindowDetector`)
- Test methods: `test_<scenario>` (e.g., `test_default_method_when_no_env_vars`, `test_successful_detection_returns_app_id`)

**Structure:**
```
tests/
├── test_clipboard_logic.py      # Tests for clipboard and paste functionality
└── test_paste_rules.py          # Tests for app-specific paste method selection
```

## Test File Inventory

**`tests/test_clipboard_logic.py`** (119 lines):
- `TestClipboardService` - clipboard copy operations
- `TestPasteService` - paste method execution
- `TestFinalizeEffect` - finalize effect copy/paste coordination

**`tests/test_paste_rules.py`** (500+ lines):
- `TestPasteRulesConfig` - app-specific paste method configuration
- `TestWindowDetector` - active window detection
- `TestPasteService` - paste service with app detection
- `TestFinalizeEffectIntegration` - integration tests

## Test Structure

**Suite Organization:**
```python
# Standard unittest structure
class TestPasteRulesConfig(unittest.TestCase):
    """Test suite for PasteRulesConfig - app-specific paste method configuration"""

    def test_default_method_when_no_env_vars(self):
        """Default method should be 'ctrl_v' when no env vars are set"""
        with patch.dict(os.environ, {}, clear=False):
            # Clear any PASTE related env vars
            for key in list(os.environ.keys()):
                if "PASTE" in key:
                    del os.environ[key]

            config = PasteRulesConfig()
            self.assertEqual(config.get_paste_method("unknown_app"), "ctrl_v")
```

**Patterns:**

1. **Setup/Teardown:**
   - `setUp()` method used for test initialization (seen in TestFinalizeEffect)
   - `patch.dict()` for temporary environment variable changes
   - Context managers (`with patch.dict(...)`) for isolated state

2. **Mocking Setup Pattern:**
   ```python
   def setUp(self):
       self.mock_clipboard = MagicMock()
       self.mock_paste = MagicMock()
       self.mock_glib = MagicMock()
       self.config = AppConfig()
       self.effect = FinalizeEffect(self.mock_clipboard, self.mock_paste, self.mock_glib, self.config)
   ```

3. **Environment Isolation:**
   ```python
   with patch.dict(os.environ, {"FSTT_PASTE_DEFAULT_METHOD": "shift_insert"}):
       config = PasteRulesConfig()
       self.assertEqual(config.get_paste_method("some_app"), "shift_insert")
   ```

4. **Module Mocking (Heavy):**
   Lines 7-22 in test_clipboard_logic.py show mocking GTK and external dependencies before importing fstt:
   ```python
   # Mock 'gi' and its dependencies before importing fstt
   gi = MagicMock()
   sys.modules["gi"] = gi
   sys.modules["gi.repository"] = MagicMock()
   sys.modules["gi.repository.Gtk"] = MagicMock()
   # ... more mocks

   sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
   from fstt import (...)
   ```

## Mocking

**Framework:** unittest.mock (built-in)

**MagicMock Usage:**
```python
from unittest.mock import MagicMock, patch

# Create mock objects
mock_clipboard = MagicMock()
mock_run = MagicMock()

# Set return values
mock_result = MagicMock()
mock_result.returncode = 0
mock_result.stdout = "Alacritty"
mock_run.return_value = mock_result

# Verify calls
mock_run.assert_called_once()
mock_paste.assert_called_with("shift_insert")
```

**Patterns - Module Mocking:**

Heavy mocking of external dependencies before imports:
```python
# Mock 'gi' and its dependencies before importing fstt
gi = MagicMock()
sys.modules["gi"] = gi
sys.modules["gi.repository"] = MagicMock()
sys.modules["gi.repository.Gtk"] = MagicMock()
sys.modules["gi.repository.GtkLayerShell"] = MagicMock()
sys.modules["gi.repository.Gdk"] = MagicMock()
sys.modules["gi.repository.GLib"] = MagicMock()

# Mock onnx_asr and sounddevice
sys.modules["onnx_asr"] = MagicMock()
sys.modules["sounddevice"] = MagicMock()
sys.modules["optimum"] = MagicMock()
sys.modules["optimum.onnxruntime"] = MagicMock()
sys.modules["transformers"] = MagicMock()
sys.modules["httpx"] = MagicMock()
```

**Patterns - Decorator Patching:**
```python
@patch("shutil.which")
@patch("subprocess.run")
def test_paste_ctrl_v(self, mock_run, mock_which):
    mock_which.return_value = "/usr/bin/wtype"
    service = PasteService()
    service.paste("ctrl_v")
    mock_run.assert_called_with(['wtype', '-M', 'ctrl', '-k', 'v', '-m', 'ctrl'], check=True)
```

**Patterns - Context Manager Patching:**
```python
with patch("subprocess.run") as mock_run:
    mock_result = MagicMock()
    mock_result.returncode = 0
    mock_result.stdout = "Alacritty"
    mock_run.return_value = mock_result

    detector = WindowDetector(binary_path="/usr/bin/cosmic-active-window")
    app_id = detector.get_active_app_id()
    self.assertEqual(app_id, "Alacritty")
```

**What to Mock:**
- External system commands: `subprocess.run()`, `shutil.which()`
- GTK/GUI libraries (before import to prevent import failures)
- Heavy ML models: `onnx_asr`, `transformers`, `optimum`
- OS environment: `os.path.exists()`, `os.environ`
- Side-effect operations: `pyclip`, clipboard operations

**What NOT to Mock:**
- Pure functions in Reducer class - test directly
- State transitions - test State immutability
- Dataclass instantiation - test directly
- Configuration classes - test directly with real environment variables

## Fixtures and Factories

**Test Data Pattern:**
```python
# Direct object creation in test methods
state = State(copy_method="clipboard", paste_method="auto", auto_paste=True)

# Or using setup
def setUp(self):
    self.mock_clipboard = MagicMock()
    self.mock_paste = MagicMock()
    self.config = AppConfig()
    self.effect = FinalizeEffect(self.mock_clipboard, self.mock_paste, self.mock_glib, self.config)
```

**Location:**
- No separate fixtures file
- Test data created inline in test methods
- Configuration objects (AppConfig, PasteRulesConfig) instantiated directly

## Coverage

**Requirements:** No coverage requirements enforced

**View Coverage:**
```bash
python -m coverage run -m unittest discover tests/
python -m coverage report
python -m coverage html  # Generate HTML report
```

## Test Types

**Unit Tests:**
- Scope: Individual classes and methods (PasteRulesConfig, WindowDetector, ClipboardService)
- Approach: Direct instantiation + method calls, with mocked dependencies
- Example: `test_default_method_when_no_env_vars()` - tests single config method in isolation

**Integration Tests:**
- Scope: Effect classes coordinating multiple services (FinalizeEffect)
- Approach: Create effect with mocked collaborators, verify call sequences
- Example: `test_copy_paste_clipboard_auto()` - tests FinalizeEffect.copy_paste() coordinating clipboard + paste
- Tests verify correct method chain: copy → timeout → paste

**E2E Tests:**
- Framework: Not implemented
- Full integration tests would require actual GTK, X11/Wayland, audio hardware

## Common Patterns

**Async Testing:**
```python
# Mock async task result with action
def test_asr_done_success(self):
    initial_state = State(phase=Phase.PROCESSING)
    action = ASRDone(text="hello world", error=None)

    new_state = Reducer.reduce(initial_state, action)

    self.assertEqual(new_state.phase, Phase.IDLE)
    self.assertEqual(new_state.recognized_text, "hello world")
```

**Error Testing - Exception Handling:**
```python
def test_timeout_returns_none(self):
    """Timeout during subprocess call should return None"""
    with patch("subprocess.run") as mock_run:
        mock_run.side_effect = subprocess.TimeoutExpired("cmd", 0.1)

        detector = WindowDetector(binary_path="/usr/bin/cosmic-active-window")
        app_id = detector.get_active_app_id()

        self.assertIsNone(app_id)
```

**Environment Variable Testing:**
```python
def test_terminal_apps_priority_over_shift_insert(self):
    """Terminal apps should have priority over shift_insert apps"""
    with patch.dict(os.environ, {
        "FSTT_PASTE_TERMINAL_APPS": "vim",
        "FSTT_PASTE_SHIFT_INSERT_APPS": "vim",
    }, clear=False):
        # Clear other PASTE env vars
        for key in list(os.environ.keys()):
            if key.startswith("FSTT_PASTE") and key not in [...]:
                del os.environ[key]

        config = PasteRulesConfig()
        self.assertEqual(config.get_paste_method("vim"), "ctrl_shift_v")
```

**Callback/Lambda Testing:**
```python
def test_copy_paste_clipboard_auto(self):
    state = State(copy_method="clipboard", paste_method="auto", auto_paste=True)
    self.effect.copy_paste(state, "text")

    self.mock_clipboard.copy_standard.assert_called_with("text")
    # Verify the lambda calls paste with "ctrl_v"
    callback = self.mock_glib.timeout_add.call_args[0][1]
    callback()  # Execute the deferred callback
    self.mock_paste.paste.assert_called_with("ctrl_v")
```

## Test Coverage Status

**Currently Tested:**
- `tests/test_paste_rules.py`: PasteRulesConfig, WindowDetector, PasteService integration, FinalizeEffect integration
- `tests/test_clipboard_logic.py`: ClipboardService, PasteService, FinalizeEffect coordination

**Not Tested (Identified in codebase):**
- `Reducer` class methods (state machine logic) - defined but no direct unit tests
- `Store` class (state dispatch/subscription) - no tests
- `MonitorManager` (monitor detection) - no tests
- `SpeechService` (ASR processing) - no tests
- `PostProcessingService` (LLM) - no tests
- `RecognitionWindow` (GTK UI) - no tests due to GUI complexity

**Test Execution Path:**
```bash
cd /home/nikolayseliverstov/Projects/float-speech-to-text
python -m unittest discover tests/ -v
```

---

*Testing analysis: 2026-03-20*
