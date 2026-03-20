# Codebase Concerns

**Analysis Date:** 2026-03-20

## Tech Debt

**Monolithic God File Architecture:**
- Issue: The entire application is implemented as a single 2790-line Python file (`fstt.py`). This violates separation of concerns and makes testing, maintenance, and navigation extremely difficult.
- Files: `fstt.py`
- Impact:
  - Difficult to test individual components without extensive mocking
  - Hard to reuse code components in other projects
  - Navigation and debugging are cumbersome
  - No clear module boundaries or responsibility separation
- Fix approach: Modularize the codebase by extracting logical units into separate files:
  - `redux/` - State management (State, Reducer, Store)
  - `effects/` - Effects (StartRecordingEffect, ASREffect, FinalizeEffect, etc.)
  - `services/` - External services (SpeechService, ClipboardService, PasteService, etc.)
  - `config/` - Configuration (AppSettings, AudioConfig, PasteRulesConfig)
  - `ui/` - UI components (RecognitionWindow)

**LLM Post-Processing Disabled Without Cleanup:**
- Issue: LLMEffect is commented out (line 2361) with TODO comment indicating "model toggle repurposed for ASR selection". The feature is partially disabled but code remains.
- Files: `fstt.py` (lines 243-260, 492-537, 2361)
- Impact:
  - Dead code paths remain in reducer (handle_llm_done) and state
  - Configuration for LLM still exists (LLM_PROMPT_FILE, OPENAI_API_KEY, etc.) but unused
  - Misleading UI toggle labeled "EN/RU" when it actually selects ASR models
  - State has `processed_text` field that's never populated
- Fix approach:
  - Either fully remove LLM feature or restore it properly
  - If removing: Delete handle_llm_done, LLMDone action, LLMEffect class, and LLM-related config
  - Update UI toggle label to reflect actual function (ASR model selection)
  - Clean up State dataclass to remove processed_text field if LLM is abandoned

**Bare `except` Clauses with Silent Pass:**
- Issue: Multiple `except: pass` patterns swallow exceptions without logging (lines 931, 940, 959)
- Files: `fstt.py` (lines 920-969 in monitor name detection)
- Impact: Hard to debug monitor detection failures. Failures silently cascade through multiple fallback strategies without visibility.
- Fix approach: Replace bare `except:` with specific exception types and add logging:
  ```python
  except Exception as e:
      log(f"⚠️ Monitor model check failed: {e}")
  ```

**Unvalidated Environment Variable Conversions:**
- Issue: Env var parsing functions (get_env_int, get_env_float, get_env_bool) have no bounds checking or type validation
- Files: `fstt.py` (lines 1262-1283)
- Impact: Invalid values from .env could cause silent failures or unexpected behavior (e.g., negative sample rates, extreme timeouts)
- Fix approach: Add validation in parsing functions with sensible bounds and warnings

## Known Bugs

**LLM Effect State Machine Inconsistency:**
- Symptoms: The UI toggle switches between ASR models (gigaam vs Whisper), but state field is named `llm_enabled`. This causes confusion about what the toggle actually does.
- Files: `fstt.py` (lines 66-69, 214-216, 475, 519-520)
- Trigger: View UI toggle label in app, read state field name
- Workaround: Rename toggle/state field to `use_alt_asr_model` for clarity
- Priority: High - Affects code maintainability and future developers

**Window Detector 100ms Timeout Too Aggressive:**
- Symptoms: WindowDetector subprocess call has 0.1s timeout (line 1971). On slower systems or when cosmic-active-window binary is slow, this frequently times out, falling back to default paste method.
- Files: `fstt.py` (line 1971)
- Trigger: Use on slower hardware or when cosmic-active-window is busy
- Current mitigation: Timeout causes None return, which triggers fallback to default_method
- Recommendations: Increase timeout to 0.5s or make it configurable via env var

**Recording Buffer Not Cleared After Recognition Failure:**
- Symptoms: If stop_and_recognize fails (e.g., empty recording), the recording buffer is cleared. However, if there's a successful copy/paste, the old recorded audio isn't cleared until the next successful recording.
- Files: `fstt.py` (lines 2069-2084)
- Impact: If ASR fails, a subsequent successful recording might accidentally include fragments of previous failed audio
- Workaround: User must verify audio is being captured correctly
- Fix: Always clear buffer after copying to WAV, regardless of recognition success

**Model Loading Not Thread-Safe:**
- Symptoms: ASREffect runs speech recognition in a background thread. First time it's called, the model is lazy-loaded. If two ASRDone actions arrive simultaneously, model loading could race.
- Files: `fstt.py` (lines 2117-2118, 2143-2154)
- Impact: Potential double-loading of models consuming memory/time
- Fix approach: Add locks around model initialization or ensure models are loaded once during app startup

## Performance Bottlenecks

**Model Loading on First ASR:**
- Problem: Whisper and gigaam models are lazy-loaded on first call to stop_and_recognize(). This causes a multi-second delay on first recognition.
- Files: `fstt.py` (lines 2109-2154)
- Cause: Models (transformers, ONNX) are large and take time to load from disk/network
- Improvement path:
  - Preload models during app initialization (trade startup time for responsiveness)
  - Show loading indicator to user
  - Cache models between runs (already happens with lazy loading, but ensure disk caching works)

**Audio Recording Loop Copies Data Every Callback:**
- Problem: AudioInputStream callback copies audio data into list (line 2024). With 16kHz sampling and 1024-sample chunks, callback fires ~15x per second. Each copy allocates new numpy array.
- Files: `fstt.py` (lines 2016-2024, 2087)
- Cause: Defensively copying to avoid buffer reuse issues, but causes GC pressure
- Improvement path: Use fixed-size ring buffer instead of dynamic list, copy once during concatenation

**Subprocess Overhead for Window Detection:**
- Problem: Every paste operation spawns subprocess to cosmic-active-window binary. With 200ms paste delay (line 625), this adds latency.
- Files: `fstt.py` (lines 1967-1972, 625)
- Cause: Window detection requires external Rust binary call
- Improvement path: Cache app_id for N seconds, only re-detect when focus changes

## Fragile Areas

**FinalizeEffect Copy/Paste Logic:**
- Files: `fstt.py` (lines 594-649)
- Why fragile: Multiple interacting systems (window detection, paste rules, copy methods, GLib timeout). Changes to any require careful testing.
  - Line 615: Logic assumes shift_insert paste method implies primary selection (not always true)
  - Line 628-632: Callback closure captures paste_method variable - if paste_rules changes, stale method might execute
  - Line 625: Hardcoded GLib.timeout_add has no error handling
- Safe modification:
  - Add comprehensive unit tests for each copy_method + paste_method combination
  - Extract copy/paste decision logic to testable function
  - Add validation that paste_method matches copy_method semantics
- Test coverage: Good test coverage exists (`tests/test_paste_rules.py`, `tests/test_clipboard_logic.py`), but integration tests missing

**Store.dispatch() Threading Guarantees:**
- Files: `fstt.py` (lines 385-409)
- Why fragile: Complex sequence of operations with weak ordering guarantees:
  1. Lock taken, reducer runs, state updated, lock released
  2. Subscribers notified via GLib.idle_add (no guarantee of order vs effects)
  3. Effects run synchronously in dispatch thread (can dispatch new actions)
  - Race condition possible: Effect dispatch action before subscriber callback runs
  - GLib.idle_add is not guaranteed FIFO
- Safe modification:
  - Document threading model clearly
  - Consider collecting all subscriber calls before running effects
  - Add comments explaining why GLib.idle_add is used despite ordering issues
- Current testing: Unit tests exist but no concurrency stress tests

**Speech.stop_and_recognize() Error Handling:**
- Files: `fstt.py` (lines 2069-2133)
- Why fragile: Multiple failure modes with unclear recovery:
  - Empty recording buffer returns None without error message (line 2083)
  - np.concatenate fails silently if recording_copy is empty (line 2087)
  - Model loading returns None with generic "failed to load" message
  - WAV file writing has no error handling (line 2101)
- Safe modification:
  - Validate recording buffer not empty before concatenate
  - Catch and log WAV file I/O errors
  - Distinguish between "no audio" (user didn't speak) vs "error" (hardware/model failure)
- Test coverage: Only happy path tested in `test_paste_rules.py`

## Security Considerations

**Unchecked Shell Injection Risk in PasteService:**
- Risk: PasteService directly passes method names to subprocess command (lines 1884-1920). If paste_method comes from untrusted source, could execute arbitrary commands.
- Files: `fstt.py` (lines 1884-1920)
- Current mitigation: paste_method is hardcoded or from env vars, so no injection possible in current implementation
- Recommendations:
  - Add assertion that paste_method is whitelisted value
  - Use subprocess with list args (already done with `check=True`) - correct approach
  - Document that paste_method must be validated before passing to PasteService

**API Key Exposure in Logs:**
- Risk: OPENAI_API_KEY is loaded from env (line 1377) but could be logged if debugging enabled
- Files: `fstt.py` (lines 1377, 2196)
- Current mitigation: API key not directly logged in visible output, httpx should not log auth headers by default
- Recommendations:
  - Ensure debug logging never includes Authorization headers or API key
  - Add sanitization for LLM request/response logging

**Configuration File Permissions Not Enforced:**
- Risk: Settings file written to `~/.config/float-speech-to-text/settings.json` (line 2351). If directory permissions are loose, other users could read/modify settings including clipboard data.
- Files: `fstt.py` (lines 2350-2351, SettingsPersistenceEffect)
- Current mitigation: Default umask should restrict file permissions, but no explicit enforcement
- Recommendations:
  - Explicitly set file permissions to 0o600 when writing settings
  - Warn if .config directory is world-readable

## Missing Critical Features

**No Model Download/Setup Validation:**
- Problem: Application requires downloading gigaam and Whisper models (100+ MB each). If models don't exist, app silently fails on first ASR attempt.
- Files: `fstt.py` (lines 2117-2154)
- Blocks: Users cannot know if app is properly set up without using it
- Fix approach: Add startup check that validates both models exist or are downloadable, show status to user

**No Keyboard Shortcut Configuration:**
- Problem: Paste method is hardcoded to wtype commands. Users with custom keyboard layouts or accessibility needs cannot modify behavior.
- Files: `fstt.py` (lines 1884-1920)
- Blocks: Users with non-standard keyboards (Dvorak, Colemak) cannot paste properly
- Fix approach: Support configuration for custom keyboard commands via env vars

**No Audio Level Monitoring:**
- Problem: Users have no feedback about audio input levels before hitting record button. Silent recordings are only discovered after processing.
- Files: `fstt.py` (SpeechService - no level display)
- Blocks: Quality assurance before recording
- Fix approach: Add audio level indicator in UI, calculate RMS during active listening

## Test Coverage Gaps

**ASREffect and SpeechService Integration Untested:**
- What's not tested: End-to-end recognition with both models (gigaam and Whisper), model switching, error handling in model loading
- Files: `fstt.py` (lines 448-489, 2069-2134)
- Risk: Recognition failures or model loading issues only discovered in production
- Priority: High

**Monitor Manager and Window Persistence Untested:**
- What's not tested: Monitor detection edge cases, multi-monitor setup, window position restoration across sessions
- Files: `fstt.py` (MonitorManager, WindowPersistenceEffect, WindowPositionPersistence)
- Risk: Monitor configuration lost or incorrect on multi-monitor systems
- Priority: Medium

**Store Thread Safety Untested:**
- What's not tested: Concurrent dispatch calls from multiple threads, GLib integration during rapid state changes
- Files: `fstt.py` (lines 335-409)
- Risk: Race conditions or lost updates under high concurrency (e.g., rapid record/stop/record cycles)
- Priority: Medium

**Error Recovery Paths Untested:**
- What's not tested: Subprocess failures in PasteService, timeout in WindowDetector, model loading failures, network errors in PostProcessingService
- Files: `fstt.py` (multiple error paths with generic fallbacks)
- Risk: Silent failures or confusing error messages reach users
- Priority: Medium

---

*Concerns audit: 2026-03-20*
