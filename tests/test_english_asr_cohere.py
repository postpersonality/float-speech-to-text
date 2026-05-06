import os
import pathlib
import sys
import unittest
from unittest.mock import MagicMock, mock_open, patch

import numpy as np

# Mock external GUI/audio deps before importing fstt
gi = MagicMock()
sys.modules["gi"] = gi
sys.modules["gi.repository"] = MagicMock()
sys.modules["gi.repository.Gtk"] = MagicMock()
sys.modules["gi.repository.GtkLayerShell"] = MagicMock()
sys.modules["gi.repository.Gdk"] = MagicMock()
sys.modules["gi.repository.GLib"] = MagicMock()
sys.modules["onnx_asr"] = MagicMock()
sys.modules["sounddevice"] = MagicMock()
sys.modules["httpx"] = MagicMock()

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fstt import CohereOnnxEnglishRecognizer, SpeechService


class _DummyAudioConfig:
    SAMPLE_RATE = 16000
    CHANNELS = 1
    DTYPE = "int16"
    SAMPLE_WIDTH = 2
    MODEL_NAME = "gigaam-v3-e2e-rnnt"
    ALT_ASR_MODEL = "tristanripke/cohere-transcribe-onnx-int8"
    ALT_ASR_MAX_NEW_TOKENS = 16
    WAV_FILE = "recording.wav"


class _DummySettingsConfig:
    STREAMING_ENABLED = False
    DEDUP_WINDOW_WORDS = 15


class _DummyConfig:
    audio = _DummyAudioConfig
    settings = _DummySettingsConfig


class _FakeEncoderSession:
    def run(self, _output_names, _inputs):
        cross_k = np.zeros((8, 1, 8, 10, 128), dtype=np.float32)
        cross_v = np.zeros((8, 1, 8, 10, 128), dtype=np.float32)
        return cross_k, cross_v


class _FakeDecoderSession:
    def __init__(self, next_tokens):
        self._tokens_iter = iter(next_tokens)

    def run(self, _output_names, inputs):
        next_token = next(self._tokens_iter)
        logits = np.zeros((1, 1, 32), dtype=np.float32)
        logits[0, 0, next_token] = 1.0
        self_k = np.zeros(inputs["in_n_layer_self_k_cache"].shape, dtype=np.float32)
        self_v = np.zeros(inputs["in_n_layer_self_v_cache"].shape, dtype=np.float32)
        return logits, self_k, self_v


class TestCohereOnnxEnglishRecognizer(unittest.TestCase):
    def test_transcribe_decodes_multiple_chunks(self):
        recognizer = CohereOnnxEnglishRecognizer(
            model_ref="model",
            max_new_tokens=8,
        )
        recognizer.encoder_session = _FakeEncoderSession()
        recognizer.decoder_session = _FakeDecoderSession([1, 3, 2, 3])
        recognizer.id_to_token = {
            1: "▁hello",
            2: "▁world",
        }
        recognizer.token_to_id = {
            "<|startofcontext|>": 10,
            "<|startoftranscript|>": 11,
            "<|emo:undefined|>": 12,
            "<|en|>": 13,
            "<|pnc|>": 14,
            "<|noitn|>": 15,
            "<|notimestamp|>": 16,
            "<|nodiarize|>": 17,
            "<|endoftext|>": 3,
        }
        recognizer.prompt_ids = [10, 11, 12, 13, 13, 14, 15, 16, 17]
        recognizer.eos_id = 3

        with patch.object(recognizer, "_ensure_loaded", return_value=None):
            with patch.object(
                CohereOnnxEnglishRecognizer,
                "_load_audio_from_wav",
                return_value=np.zeros(16000, dtype=np.float32),
            ):
                with patch.object(
                    CohereOnnxEnglishRecognizer,
                    "_iter_audio_chunks",
                    return_value=[
                        np.zeros(16000, dtype=np.float32),
                        np.zeros(8000, dtype=np.float32),
                    ],
                ):
                    text = recognizer.transcribe("audio.wav")

        self.assertEqual(text, "hello world")

    def test_build_prompt_ids_uses_language_tokens(self):
        token_to_id = {
            "<|startofcontext|>": 10,
            "<|startoftranscript|>": 11,
            "<|emo:undefined|>": 12,
            "<|en|>": 13,
            "<|pnc|>": 14,
            "<|noitn|>": 15,
            "<|notimestamp|>": 16,
            "<|nodiarize|>": 17,
        }

        prompt_ids = CohereOnnxEnglishRecognizer._build_prompt_ids("en", token_to_id)

        self.assertEqual(prompt_ids, [10, 11, 12, 13, 13, 14, 15, 16, 17])

    def test_detokenize_skips_special_tokens(self):
        recognizer = CohereOnnxEnglishRecognizer(
            model_ref="model",
            max_new_tokens=8,
        )
        recognizer.id_to_token = {
            1: "<|en|>",
            2: "▁hello",
            3: "▁world",
        }

        self.assertEqual(recognizer._detokenize([1, 2, 3]), "hello world")

    def test_iter_audio_chunks_splits_long_audio(self):
        audio = np.zeros(16000 * 65, dtype=np.float32)

        chunks = CohereOnnxEnglishRecognizer._iter_audio_chunks(audio)

        self.assertEqual(len(chunks), 3)
        self.assertEqual(len(chunks[0]), 16000 * 30)
        self.assertEqual(len(chunks[1]), 16000 * 30)
        self.assertEqual(len(chunks[2]), 16000 * 15)

    def test_validate_model_dir_allows_missing_decoder_data(self):
        with patch("pathlib.Path.exists", return_value=True):
            CohereOnnxEnglishRecognizer._validate_model_dir(
                pathlib.Path("/tmp/model"), "model"
            )

    def test_validate_model_dir_requires_encoder_data(self):
        existing = {
            "cohere-encoder.int8.onnx",
            "cohere-decoder.int8.onnx",
            "tokens.txt",
        }

        def fake_exists(path_self):
            return path_self.name in existing

        with patch("pathlib.Path.exists", fake_exists):
            with self.assertRaises(RuntimeError) as cm:
                CohereOnnxEnglishRecognizer._validate_model_dir(
                    pathlib.Path("/tmp/model"), "model"
                )

        self.assertIn("cohere-encoder.int8.onnx.data", str(cm.exception))

    def test_load_tokens_parses_token_ids(self):
        tokens_content = "<|endoftext|> 3\n▁hello 5\n"

        with patch("pathlib.Path.open", mock_open(read_data=tokens_content)):
            id_to_token, token_to_id = CohereOnnxEnglishRecognizer._load_tokens(
                pathlib.Path("tokens.txt")
            )

        self.assertEqual(id_to_token[3], "<|endoftext|>")
        self.assertEqual(token_to_id["▁hello"], 5)


class TestSpeechServiceEnglishModel(unittest.TestCase):
    @patch.object(SpeechService, "_init_stream", return_value=None)
    @patch("fstt.CohereOnnxEnglishRecognizer")
    def test_load_english_model_uses_cohere_runner(
        self, mock_recognizer_class, _mock_init_stream
    ):
        service = SpeechService(_DummyConfig)

        service._load_english_model()

        mock_recognizer_class.assert_called_once_with(
            model_ref=_DummyAudioConfig.ALT_ASR_MODEL,
            max_new_tokens=_DummyAudioConfig.ALT_ASR_MAX_NEW_TOKENS,
        )
        mock_recognizer_class.return_value._ensure_loaded.assert_called_once_with()

    @patch.object(SpeechService, "_init_stream", return_value=None)
    def test_alt_recognition_path_uses_english_model(self, _mock_init_stream):
        service = SpeechService(_DummyConfig)

        with patch.object(
            service, "_recognize_english_model", return_value="recognized english"
        ) as mock_english:
            text = service._recognize(use_alt_model=True)

        self.assertEqual(text, "recognized english")
        mock_english.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
