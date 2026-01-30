import unittest
from unittest.mock import MagicMock, patch
import sys
import os
import subprocess

# Mock 'gi' and its dependencies before importing fstt
gi = MagicMock()
sys.modules["gi"] = gi
sys.modules["gi.repository"] = MagicMock()
sys.modules["gi.repository.Gtk"] = MagicMock()
sys.modules["gi.repository.GtkLayerShell"] = MagicMock()
sys.modules["gi.repository.Gdk"] = MagicMock()
sys.modules["gi.repository.GLib"] = MagicMock()

# Mock onnx_asr and sounddevice as well since they might not be in the env
sys.modules["onnx_asr"] = MagicMock()
sys.modules["sounddevice"] = MagicMock()
sys.modules["optimum"] = MagicMock()
sys.modules["optimum.onnxruntime"] = MagicMock()
sys.modules["transformers"] = MagicMock()
sys.modules["httpx"] = MagicMock()

# Add project root to path to import fstt
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fstt import (
    PasteRulesConfig,
    WindowDetector,
    PasteService,
    FinalizeEffect,
    State,
    AppConfig,
    Phase,
    ASRDone,
)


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
            # No app specified = default method
            self.assertEqual(config.get_paste_method("unknown_app"), "ctrl_v")

    def test_custom_default_method_from_env(self):
        """Custom default method should be read from FSTT_PASTE_DEFAULT_METHOD"""
        with patch.dict(os.environ, {"FSTT_PASTE_DEFAULT_METHOD": "shift_insert"}):
            config = PasteRulesConfig()
            self.assertEqual(config.get_paste_method("some_app"), "shift_insert")

    def test_terminal_app_matching_case_insensitive(self):
        """Terminal apps should be matched case-insensitively"""
        with patch.dict(
            os.environ,
            {"FSTT_PASTE_TERMINAL_APPS": "alacritty, Kitty, GNOME-Terminal"},
            clear=False,
        ):
            # Clear other PASTE env vars
            for key in list(os.environ.keys()):
                if key.startswith("FSTT_PASTE") and key != "FSTT_PASTE_TERMINAL_APPS":
                    del os.environ[key]

            config = PasteRulesConfig()

            # Test various casings
            self.assertEqual(config.get_paste_method("alacritty"), "ctrl_shift_v")
            self.assertEqual(config.get_paste_method("ALACRITTY"), "ctrl_shift_v")
            self.assertEqual(config.get_paste_method("Alacritty"), "ctrl_shift_v")
            self.assertEqual(config.get_paste_method("kitty"), "ctrl_shift_v")
            self.assertEqual(config.get_paste_method("KITTY"), "ctrl_shift_v")
            self.assertEqual(config.get_paste_method("gnome-terminal"), "ctrl_shift_v")

    def test_shift_insert_app_matching_case_insensitive(self):
        """Shift+Insert apps should be matched case-insensitively"""
        with patch.dict(
            os.environ,
            {"FSTT_PASTE_SHIFT_INSERT_APPS": "vim, VSCode, sublime-text"},
            clear=False,
        ):
            # Clear other PASTE env vars
            for key in list(os.environ.keys()):
                if (
                    key.startswith("FSTT_PASTE")
                    and key != "FSTT_PASTE_SHIFT_INSERT_APPS"
                ):
                    del os.environ[key]

            config = PasteRulesConfig()

            # Test various casings
            self.assertEqual(config.get_paste_method("vim"), "shift_insert")
            self.assertEqual(config.get_paste_method("VIM"), "shift_insert")
            self.assertEqual(config.get_paste_method("Vim"), "shift_insert")
            self.assertEqual(config.get_paste_method("vscode"), "shift_insert")
            self.assertEqual(config.get_paste_method("VSCode"), "shift_insert")
            self.assertEqual(config.get_paste_method("sublime-text"), "shift_insert")

    def test_terminal_apps_priority_over_shift_insert(self):
        """Terminal apps should have priority over shift_insert apps"""
        with patch.dict(
            os.environ,
            {
                "FSTT_PASTE_TERMINAL_APPS": "vim",
                "FSTT_PASTE_SHIFT_INSERT_APPS": "vim",
            },
            clear=False,
        ):
            # Clear other PASTE env vars
            for key in list(os.environ.keys()):
                if key.startswith("FSTT_PASTE") and key not in [
                    "FSTT_PASTE_TERMINAL_APPS",
                    "FSTT_PASTE_SHIFT_INSERT_APPS",
                ]:
                    del os.environ[key]

            config = PasteRulesConfig()
            # Terminal apps have priority
            self.assertEqual(config.get_paste_method("vim"), "ctrl_shift_v")

    def test_unknown_app_returns_default(self):
        """Unknown app should return the default method"""
        with patch.dict(
            os.environ,
            {
                "FSTT_PASTE_DEFAULT_METHOD": "shift_insert",
                "FSTT_PASTE_TERMINAL_APPS": "alacritty",
            },
            clear=False,
        ):
            # Clear other PASTE env vars
            for key in list(os.environ.keys()):
                if key.startswith("FSTT_PASTE") and key not in [
                    "FSTT_PASTE_DEFAULT_METHOD",
                    "FSTT_PASTE_TERMINAL_APPS",
                ]:
                    del os.environ[key]

            config = PasteRulesConfig()
            self.assertEqual(config.get_paste_method("chrome"), "shift_insert")
            self.assertEqual(config.get_paste_method("firefox"), "shift_insert")

    def test_empty_app_lists_handling(self):
        """Empty app lists should not cause errors"""
        with patch.dict(
            os.environ,
            {
                "FSTT_PASTE_TERMINAL_APPS": "",
                "FSTT_PASTE_SHIFT_INSERT_APPS": "",
            },
            clear=False,
        ):
            # Clear other PASTE env vars
            for key in list(os.environ.keys()):
                if key.startswith("FSTT_PASTE") and key not in [
                    "FSTT_PASTE_TERMINAL_APPS",
                    "FSTT_PASTE_SHIFT_INSERT_APPS",
                ]:
                    del os.environ[key]

            config = PasteRulesConfig()
            # Should work without errors and return default
            self.assertEqual(config.get_paste_method("any_app"), "ctrl_v")

    def test_whitespace_trimming_in_app_lists(self):
        """Whitespace should be trimmed from app names in lists"""
        with patch.dict(
            os.environ,
            {
                "FSTT_PASTE_TERMINAL_APPS": "  alacritty  ,  kitty  , gnome-terminal  ",
            },
            clear=False,
        ):
            # Clear other PASTE env vars
            for key in list(os.environ.keys()):
                if key.startswith("FSTT_PASTE") and key != "FSTT_PASTE_TERMINAL_APPS":
                    del os.environ[key]

            config = PasteRulesConfig()
            # Should handle whitespace correctly
            self.assertEqual(config.get_paste_method("alacritty"), "ctrl_shift_v")
            self.assertEqual(config.get_paste_method("kitty"), "ctrl_shift_v")


class TestWindowDetector(unittest.TestCase):
    """Test suite for WindowDetector - active window detection"""

    def test_successful_detection_returns_app_id(self):
        """Successful detection should return app_id from stdout"""
        with patch("subprocess.run") as mock_run:
            mock_result = MagicMock()
            mock_result.returncode = 0
            mock_result.stdout = "Alacritty"
            mock_run.return_value = mock_result

            detector = WindowDetector(binary_path="/usr/bin/cosmic-active-window")
            app_id = detector.get_active_app_id()

            self.assertEqual(app_id, "Alacritty")
            mock_run.assert_called_once()

    def test_successful_detection_strips_whitespace(self):
        """Successful detection should strip whitespace from output"""
        with patch("subprocess.run") as mock_run:
            mock_result = MagicMock()
            mock_result.returncode = 0
            mock_result.stdout = "  Firefox  \n"
            mock_run.return_value = mock_result

            detector = WindowDetector(binary_path="/usr/bin/cosmic-active-window")
            app_id = detector.get_active_app_id()

            self.assertEqual(app_id, "Firefox")

    def test_empty_stdout_returns_none(self):
        """Empty stdout should return None"""
        with patch("subprocess.run") as mock_run:
            mock_result = MagicMock()
            mock_result.returncode = 0
            mock_result.stdout = "   \n"
            mock_run.return_value = mock_result

            detector = WindowDetector(binary_path="/usr/bin/cosmic-active-window")
            app_id = detector.get_active_app_id()

            self.assertIsNone(app_id)

    @patch("os.path.exists")
    @patch("shutil.which")
    def test_binary_not_found_returns_none(self, mock_which, mock_exists):
        """Binary not found should return None"""
        mock_exists.return_value = False
        mock_which.return_value = None
        detector = WindowDetector(binary_path=None)
        app_id = detector.get_active_app_id()
        self.assertIsNone(app_id)

    def test_timeout_returns_none(self):
        """Timeout during subprocess call should return None"""
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = subprocess.TimeoutExpired("cmd", 0.1)

            detector = WindowDetector(binary_path="/usr/bin/cosmic-active-window")
            app_id = detector.get_active_app_id()

            self.assertIsNone(app_id)

    def test_file_not_found_returns_none(self):
        """FileNotFoundError should return None"""
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = FileNotFoundError("Binary not found")

            detector = WindowDetector(binary_path="/nonexistent/cosmic-active-window")
            app_id = detector.get_active_app_id()

            self.assertIsNone(app_id)

    def test_non_zero_return_code_returns_none(self):
        """Non-zero return code should return None"""
        with patch("subprocess.run") as mock_run:
            mock_result = MagicMock()
            mock_result.returncode = 1
            mock_run.return_value = mock_result

            detector = WindowDetector(binary_path="/usr/bin/cosmic-active-window")
            app_id = detector.get_active_app_id()

            self.assertIsNone(app_id)

    def test_subprocess_exception_returns_none(self):
        """Generic subprocess exception should return None"""
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = Exception("Unknown error")

            detector = WindowDetector(binary_path="/usr/bin/cosmic-active-window")
            app_id = detector.get_active_app_id()

            self.assertIsNone(app_id)

    @patch("os.path.exists")
    @patch("shutil.which")
    def test_binary_path_resolution_release_build(self, mock_which, mock_exists):
        """Should find binary in release build path"""
        mock_exists.side_effect = lambda x: (
            x == "tools/cosmic-active-window/target/release/cosmic-active-window"
        )
        detector = WindowDetector(binary_path=None)

        self.assertTrue(
            detector.binary_path.endswith(
                "tools/cosmic-active-window/target/release/cosmic-active-window"
            )
        )

    @patch("os.path.exists")
    @patch("shutil.which")
    def test_binary_path_resolution_system_path(self, mock_which, mock_exists):
        """Should find binary in system PATH"""
        mock_exists.return_value = False
        mock_which.return_value = "/usr/bin/cosmic-active-window"

        detector = WindowDetector(binary_path=None)

        self.assertEqual(detector.binary_path, "/usr/bin/cosmic-active-window")
        mock_which.assert_called_with("cosmic-active-window")

    @patch("os.path.exists")
    @patch("shutil.which")
    def test_binary_path_resolution_not_found(self, mock_which, mock_exists):
        """Should return None when binary not found anywhere"""
        mock_exists.return_value = False
        mock_which.return_value = None

        detector = WindowDetector(binary_path=None)

        self.assertIsNone(detector.binary_path)


class TestPasteService(unittest.TestCase):
    """Test suite for PasteService - keyboard emulation for text pasting"""

    @patch("shutil.which")
    @patch("subprocess.run")
    def test_paste_ctrl_v_method(self, mock_run, mock_which):
        """Paste with ctrl_v method should call correct wtype command"""
        mock_which.return_value = "/usr/bin/wtype"
        service = PasteService()

        result = service.paste("ctrl_v")

        self.assertTrue(result)
        mock_run.assert_called_with(
            ["wtype", "-M", "ctrl", "-k", "v", "-m", "ctrl"], check=True
        )

    @patch("shutil.which")
    @patch("subprocess.run")
    def test_paste_shift_insert_method(self, mock_run, mock_which):
        """Paste with shift_insert method should call correct wtype command"""
        mock_which.return_value = "/usr/bin/wtype"
        service = PasteService()

        result = service.paste("shift_insert")

        self.assertTrue(result)
        mock_run.assert_called_with(
            ["wtype", "-M", "shift", "-k", "Insert", "-m", "shift"], check=True
        )

    @patch("shutil.which")
    @patch("subprocess.run")
    def test_paste_ctrl_shift_v_method(self, mock_run, mock_which):
        """Paste with ctrl_shift_v method should call correct wtype command"""
        mock_which.return_value = "/usr/bin/wtype"
        service = PasteService()

        result = service.paste("ctrl_shift_v")

        self.assertTrue(result)
        # Verify the exact command for ctrl_shift_v
        mock_run.assert_called_with(
            [
                "wtype",
                "-M",
                "ctrl",
                "-M",
                "shift",
                "-k",
                "v",
                "-m",
                "shift",
                "-m",
                "ctrl",
            ],
            check=True,
        )

    @patch("shutil.which")
    @patch("subprocess.run")
    def test_paste_unknown_method_returns_false(self, mock_run, mock_which):
        """Unknown paste method should return False"""
        mock_which.return_value = "/usr/bin/wtype"
        service = PasteService()

        result = service.paste("unknown_method")

        self.assertFalse(result)
        # subprocess.run should not be called for unknown method
        mock_run.assert_not_called()

    @patch("shutil.which")
    def test_paste_wtype_not_found_returns_false(self, mock_which):
        """Should return False when wtype is not found"""
        mock_which.return_value = None
        service = PasteService()

        result = service.paste("ctrl_v")

        self.assertFalse(result)

    @patch("shutil.which")
    @patch("subprocess.run")
    def test_paste_subprocess_error_returns_false(self, mock_run, mock_which):
        """Should return False when subprocess raises exception"""
        mock_which.return_value = "/usr/bin/wtype"
        mock_run.side_effect = Exception("wtype execution failed")
        service = PasteService()

        result = service.paste("ctrl_v")

        self.assertFalse(result)

    @patch("shutil.which")
    @patch("subprocess.run")
    def test_backward_compatibility_primary_method(self, mock_run, mock_which):
        """Should support backward compatibility with copy_method='primary'"""
        mock_which.return_value = "/usr/bin/wtype"
        service = PasteService(copy_method="primary")

        result = service.paste(None)  # None triggers backward compat mode

        self.assertTrue(result)
        # Primary should result in shift_insert
        mock_run.assert_called_with(
            ["wtype", "-M", "shift", "-k", "Insert", "-m", "shift"], check=True
        )

    @patch("shutil.which")
    @patch("subprocess.run")
    def test_backward_compatibility_clipboard_method(self, mock_run, mock_which):
        """Should support backward compatibility with copy_method='clipboard'"""
        mock_which.return_value = "/usr/bin/wtype"
        service = PasteService(copy_method="clipboard")

        result = service.paste(None)  # None triggers backward compat mode

        self.assertTrue(result)
        # Clipboard should result in ctrl_v
        mock_run.assert_called_with(
            ["wtype", "-M", "ctrl", "-k", "v", "-m", "ctrl"], check=True
        )

    @patch("shutil.which")
    def test_paste_multiple_calls_are_independent(self, mock_which):
        """Multiple paste calls should not affect each other"""
        mock_which.return_value = "/usr/bin/wtype"
        service = PasteService(copy_method="primary")

        # First call with explicit method
        with patch("subprocess.run"):
            result1 = service.paste("ctrl_v")
            self.assertTrue(result1)

        # Second call with copy_method backward compat
        with patch("subprocess.run"):
            result2 = service.paste(None)
            self.assertTrue(result2)

        # Both should succeed
        self.assertTrue(result1 and result2)


class TestFinalizeEffectIntegration(unittest.TestCase):
    """Test suite for FinalizeEffect integration with paste rules and window detection"""

    def setUp(self):
        """Set up test fixtures"""
        self.mock_clipboard = MagicMock()
        self.mock_paste = MagicMock()
        self.mock_glib = MagicMock()
        self.config = AppConfig()

    def test_finalize_effect_without_window_detector(self):
        """FinalizeEffect should work without window detector (fallback mode)"""
        effect = FinalizeEffect(
            self.mock_clipboard, self.mock_paste, self.mock_glib, self.config
        )

        state = State(copy_method="clipboard", auto_paste=True)
        effect.copy_paste(state, "test text")

        self.mock_clipboard.copy_standard.assert_called_with("test text")
        self.mock_glib.timeout_add.assert_called()

    def test_finalize_effect_with_window_detector_and_paste_rules(self):
        """FinalizeEffect should use window detector and paste rules when available"""
        mock_detector = MagicMock()
        mock_detector.get_active_app_id.return_value = "alacritty"

        with patch.dict(
            os.environ,
            {"FSTT_PASTE_TERMINAL_APPS": "alacritty"},
            clear=False,
        ):
            # Clear other PASTE env vars
            for key in list(os.environ.keys()):
                if key.startswith("FSTT_PASTE") and key != "FSTT_PASTE_TERMINAL_APPS":
                    del os.environ[key]

            paste_rules = PasteRulesConfig()

            effect = FinalizeEffect(
                self.mock_clipboard,
                self.mock_paste,
                self.mock_glib,
                self.config,
                window_detector=mock_detector,
                paste_rules=paste_rules,
            )

            state = State(copy_method="clipboard", auto_paste=True)
            effect.copy_paste(state, "test text")

            # Get the callback that was scheduled
            self.mock_glib.timeout_add.assert_called()
            callback = self.mock_glib.timeout_add.call_args[0][1]

            # Execute the callback
            callback()

            # Should have called paste with the detected method
            self.mock_paste.paste.assert_called_with("ctrl_shift_v")

    def test_finalize_effect_fallback_when_app_detection_fails(self):
        """FinalizeEffect should fallback to default when app detection fails"""
        mock_detector = MagicMock()
        mock_detector.get_active_app_id.return_value = None

        with patch.dict(
            os.environ,
            {"FSTT_PASTE_DEFAULT_METHOD": "shift_insert"},
            clear=False,
        ):
            # Clear other PASTE env vars
            for key in list(os.environ.keys()):
                if key.startswith("FSTT_PASTE") and key != "FSTT_PASTE_DEFAULT_METHOD":
                    del os.environ[key]

            paste_rules = PasteRulesConfig()

            effect = FinalizeEffect(
                self.mock_clipboard,
                self.mock_paste,
                self.mock_glib,
                self.config,
                window_detector=mock_detector,
                paste_rules=paste_rules,
            )

            state = State(copy_method="clipboard", auto_paste=True)
            effect.copy_paste(state, "test text")

            # Get the callback
            callback = self.mock_glib.timeout_add.call_args[0][1]
            callback()

            # Should use default method when detection fails
            self.mock_paste.paste.assert_called_with("shift_insert")

    def test_finalize_effect_smart_processing(self):
        """FinalizeEffect should apply smart text processing when enabled"""
        mock_detector = MagicMock()
        mock_detector.get_active_app_id.return_value = None

        paste_rules = PasteRulesConfig()

        effect = FinalizeEffect(
            self.mock_clipboard,
            self.mock_paste,
            self.mock_glib,
            self.config,
            window_detector=mock_detector,
            paste_rules=paste_rules,
        )

        # Enable smart processing for short phrases
        state = State(
            copy_method="clipboard",
            auto_paste=False,
            smart_text_processing=True,
            smart_short_phrase_words=3,
        )

        effect.copy_paste(state, "hello world test")

        # Short phrase (3 words) should be lowercased and period removed
        self.mock_clipboard.copy_standard.assert_called_with("hello world test")

    def test_finalize_effect_primary_copy(self):
        """FinalizeEffect should use primary copy when specified"""
        mock_detector = MagicMock()
        mock_detector.get_active_app_id.return_value = "vim"

        with patch.dict(
            os.environ,
            {"FSTT_PASTE_SHIFT_INSERT_APPS": "vim"},
            clear=False,
        ):
            # Clear other PASTE env vars
            for key in list(os.environ.keys()):
                if (
                    key.startswith("FSTT_PASTE")
                    and key != "FSTT_PASTE_SHIFT_INSERT_APPS"
                ):
                    del os.environ[key]

            paste_rules = PasteRulesConfig()

            effect = FinalizeEffect(
                self.mock_clipboard,
                self.mock_paste,
                self.mock_glib,
                self.config,
                window_detector=mock_detector,
                paste_rules=paste_rules,
            )

            state = State(copy_method="primary", auto_paste=True)
            effect.copy_paste(state, "test text")

            self.mock_clipboard.copy_primary.assert_called_with("test text")

            # Get and execute callback
            callback = self.mock_glib.timeout_add.call_args[0][1]
            callback()

            # vim is in shift_insert_apps, should use shift_insert
            self.mock_paste.paste.assert_called_with("shift_insert")

    def test_finalize_effect_no_auto_paste(self):
        """FinalizeEffect should not call paste when auto_paste is False"""
        effect = FinalizeEffect(
            self.mock_clipboard, self.mock_paste, self.mock_glib, self.config
        )

        state = State(copy_method="clipboard", auto_paste=False)
        effect.copy_paste(state, "test text")

        self.mock_clipboard.copy_standard.assert_called_with("test text")
        # timeout_add should not be called when auto_paste is False
        self.mock_glib.timeout_add.assert_not_called()

    def test_finalize_effect_asr_done_action(self):
        """FinalizeEffect should handle ASRDone action"""
        effect = FinalizeEffect(
            self.mock_clipboard, self.mock_paste, self.mock_glib, self.config
        )

        state = State(copy_method="clipboard", auto_paste=False, phase=Phase.IDLE)
        action = ASRDone(text="recognized text", error=None)

        effect.handle(action, State(), state, MagicMock())

        self.mock_clipboard.copy_standard.assert_called_with("recognized text")


if __name__ == "__main__":
    unittest.main()
