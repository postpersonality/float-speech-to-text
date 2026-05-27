import unittest
from unittest.mock import MagicMock, patch
import sys
import os
import json
import tempfile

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

class TestFinalizeEffectReplacementsReload(unittest.TestCase):
    def setUp(self):
        self.config = AppConfig()
        fd, self.path = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        self._write({"ASR": ["асер", "аэсэр"]})

    def tearDown(self):
        if os.path.exists(self.path):
            os.unlink(self.path)

    def _write(self, mapping):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(mapping, f)

    def _effect(self):
        return FinalizeEffect(
            MagicMock(), MagicMock(), MagicMock(), self.config,
            replacements_file=self.path,
        )

    def test_constructor_loads_from_file(self):
        effect = self._effect()
        self.assertEqual(len(effect.word_replacements), 2)

    def test_no_change_is_silent_and_keeps_rules(self):
        effect = self._effect()
        before = effect.word_replacements
        with patch("fstt.log") as mock_log:
            result = effect.reload_replacements_if_changed()
        self.assertTrue(result)
        self.assertIs(effect.word_replacements, before)
        mock_log.assert_not_called()

    def test_changed_content_reloads_and_logs(self):
        effect = self._effect()
        self._write({"ASR": ["асер"], "VAD": ["вад"], "Silero": ["силеро"]})
        with patch("fstt.log") as mock_log:
            effect.reload_replacements_if_changed()
        self.assertEqual(len(effect.word_replacements), 3)
        mock_log.assert_called_once()

    def test_broken_json_keeps_old_rules_silently(self):
        effect = self._effect()
        before = effect.word_replacements
        with open(self.path, "w", encoding="utf-8") as f:
            f.write('{"ASR": ["асер"')  # truncated mid-write
        with patch("fstt.log") as mock_log:
            result = effect.reload_replacements_if_changed()
        self.assertTrue(result)
        self.assertIs(effect.word_replacements, before)
        mock_log.assert_not_called()

    def test_missing_file_keeps_old_rules_silently(self):
        effect = self._effect()
        before = effect.word_replacements
        os.unlink(self.path)
        with patch("fstt.log") as mock_log:
            result = effect.reload_replacements_if_changed()
        self.assertTrue(result)
        self.assertIs(effect.word_replacements, before)
        mock_log.assert_not_called()

    def test_reload_after_broken_then_fixed(self):
        effect = self._effect()
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("{ broken")
        effect.reload_replacements_if_changed()
        self._write({"VAD": ["вад"]})
        with patch("fstt.log") as mock_log:
            effect.reload_replacements_if_changed()
        self.assertEqual(len(effect.word_replacements), 1)
        mock_log.assert_called_once()


if __name__ == "__main__":
    unittest.main()
