import unittest
from unittest.mock import MagicMock, patch
import sys
import os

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

# Add project root to path to import fstt
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fstt import ClipboardService, PasteService, FinalizeEffect, State, AppConfig, Phase

class TestClipboardService(unittest.TestCase):
    def test_copy_both(self):
        service = ClipboardService()
        service.copy_standard = MagicMock(return_value=True)
        service.copy_primary = MagicMock(return_value=True)
        
        service.copy_both("test text")
        
        service.copy_standard.assert_called_with("test text")
        service.copy_primary.assert_called_with("test text")

class TestPasteService(unittest.TestCase):
    @patch("shutil.which")
    @patch("subprocess.run")
    def test_paste_ctrl_v(self, mock_run, mock_which):
        mock_which.return_value = "/usr/bin/wtype"
        service = PasteService()
        
        service.paste("ctrl_v")
        
        mock_run.assert_called_with(['wtype', '-M', 'ctrl', '-k', 'v', '-m', 'ctrl'], check=True)

    @patch("shutil.which")
    @patch("subprocess.run")
    def test_paste_shift_insert(self, mock_run, mock_which):
        mock_which.return_value = "/usr/bin/wtype"
        service = PasteService()
        
        service.paste("shift_insert")
        
        mock_run.assert_called_with(['wtype', '-M', 'shift', '-k', 'Insert', '-m', 'shift'], check=True)

    @patch("shutil.which")
    @patch("subprocess.run")
    def test_paste_auto_fallback(self, mock_run, mock_which):
        mock_which.return_value = "/usr/bin/wtype"
        service = PasteService()
        
        # Unknown method should fallback to ctrl_v
        service.paste("unknown_method")
        
        mock_run.assert_called_with(['wtype', '-M', 'ctrl', '-k', 'v', '-m', 'ctrl'], check=True)

class TestFinalizeEffect(unittest.TestCase):
    def setUp(self):
        self.mock_clipboard = MagicMock()
        self.mock_paste = MagicMock()
        self.mock_glib = MagicMock()
        self.config = AppConfig()
        self.effect = FinalizeEffect(self.mock_clipboard, self.mock_paste, self.mock_glib, self.config)

    def test_copy_paste_clipboard_auto(self):
        state = State(copy_method="clipboard", paste_method="auto", auto_paste=True)
        self.effect.copy_paste(state, "text")
        
        self.mock_clipboard.copy_standard.assert_called_with("text")
        # In auto mode, clipboard copy -> ctrl_v paste
        self.mock_glib.timeout_add.assert_called()
        # Verify the lambda calls paste with "ctrl_v"
        callback = self.mock_glib.timeout_add.call_args[0][1]
        callback() 
        self.mock_paste.paste.assert_called_with("ctrl_v")

    def test_copy_paste_primary_auto(self):
        state = State(copy_method="primary", paste_method="auto", auto_paste=True)
        self.effect.copy_paste(state, "text")
        
        self.mock_clipboard.copy_primary.assert_called_with("text")
        # In auto mode, primary copy -> shift_insert paste
        callback = self.mock_glib.timeout_add.call_args[0][1]
        callback()
        self.mock_paste.paste.assert_called_with("shift_insert")

    def test_copy_paste_both_auto(self):
        state = State(copy_method="both", paste_method="auto", auto_paste=True)
        self.effect.copy_paste(state, "text")
        
        self.mock_clipboard.copy_both.assert_called_with("text")
        # In auto mode, both copy -> ctrl_v paste (default preference)
        callback = self.mock_glib.timeout_add.call_args[0][1]
        callback()
        self.mock_paste.paste.assert_called_with("ctrl_v")

    def test_copy_paste_both_shift_insert(self):
        state = State(copy_method="both", paste_method="shift_insert", auto_paste=True)
        self.effect.copy_paste(state, "text")
        
        self.mock_clipboard.copy_both.assert_called_with("text")
        # Explicit override
        callback = self.mock_glib.timeout_add.call_args[0][1]
        callback()
        self.mock_paste.paste.assert_called_with("shift_insert")

if __name__ == "__main__":
    unittest.main()
