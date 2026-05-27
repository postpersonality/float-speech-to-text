"""Unit tests for load_word_replacements and apply_word_replacements."""
import os
import sys
import json
import tempfile
import unittest
from unittest.mock import MagicMock

for m in [
    "gi", "gi.repository", "gi.repository.Gtk", "gi.repository.GtkLayerShell",
    "gi.repository.Gdk", "gi.repository.GLib", "sounddevice", "optimum",
    "optimum.onnxruntime", "transformers", "httpx",
]:
    sys.modules.setdefault(m, MagicMock())
try:
    import onnx_asr  # noqa: F401
except ImportError:
    sys.modules["onnx_asr"] = MagicMock()

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fstt import load_word_replacements, apply_word_replacements


class TestLoadWordReplacements(unittest.TestCase):
    def test_returns_empty_when_file_missing(self):
        rules = load_word_replacements("/nonexistent/path/replacements.json")
        self.assertEqual(rules, [])

    def test_returns_empty_for_non_dict_root(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(["not", "a", "dict"], f)
            path = f.name
        try:
            self.assertEqual(load_word_replacements(path), [])
        finally:
            os.unlink(path)

    def test_loads_valid_mapping(self):
        data = {"ASR": ["асер", "аэсэр"], "VAD": ["вад"]}
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(data, f)
            path = f.name
        try:
            rules = load_word_replacements(path)
        finally:
            os.unlink(path)
        self.assertEqual(len(rules), 3)
        replacements = [r for _, r in rules]
        self.assertEqual(sorted(replacements), ["ASR", "ASR", "VAD"])


class TestApplyWordReplacements(unittest.TestCase):
    def _rules(self, mapping):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(mapping, f)
            path = f.name
        try:
            return load_word_replacements(path)
        finally:
            os.unlink(path)

    def test_noop_on_empty_rules(self):
        self.assertEqual(apply_word_replacements("hello world", []), "hello world")

    def test_noop_on_empty_text(self):
        rules = self._rules({"ASR": ["асер"]})
        self.assertEqual(apply_word_replacements("", rules), "")

    def test_case_insensitive_match(self):
        rules = self._rules({"ASR": ["асер"]})
        self.assertEqual(apply_word_replacements("Асер работает", rules), "ASR работает")
        self.assertEqual(apply_word_replacements("АСЕР работает", rules), "ASR работает")

    def test_word_boundary_does_not_match_inside_word(self):
        """Замена 'вад' не должна затрагивать 'Вадим'."""
        rules = self._rules({"VAD": ["вад"]})
        self.assertEqual(
            apply_word_replacements("Вадим использует вад", rules),
            "Вадим использует VAD",
        )

    def test_multiple_variants_same_canonical(self):
        rules = self._rules({"Silero": ["селера", "силера", "силеро"]})
        self.assertEqual(
            apply_word_replacements("селера и силера и силеро", rules),
            "Silero и Silero и Silero",
        )

    def test_multiple_canonicals(self):
        rules = self._rules({"ASR": ["асер"], "VAD": ["вад"]})
        self.assertEqual(
            apply_word_replacements("асер и вад", rules),
            "ASR и VAD",
        )


if __name__ == "__main__":
    unittest.main()
