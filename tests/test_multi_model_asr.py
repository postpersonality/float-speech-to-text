import json
import os
import re
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, call, patch

import numpy as np


for module_name in (
    "gi",
    "gi.repository",
    "gi.repository.Gtk",
    "gi.repository.GtkLayerShell",
    "gi.repository.Gdk",
    "gi.repository.GLib",
    "onnx_asr",
    "sounddevice",
    "httpx",
):
    sys.modules[module_name] = MagicMock()

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fstt import (
    ASRDone,
    AppConfig,
    AppSettings,
    AudioConfig,
    FinalizeEffect,
    Phase,
    SpeechService,
    State,
    get_env_list,
    log,
    log_json,
)


class SlowStream:
    def __init__(self):
        self.chars = []

    def write(self, value):
        for char in value:
            self.chars.append(char)
            time.sleep(0.0001)

    def flush(self):
        pass

    def getvalue(self):
        return "".join(self.chars)


class TestMultiModelAsrConfig(unittest.TestCase):
    def test_get_env_list_parses_comma_separated_values(self):
        with patch.dict(
            os.environ,
            {"FSTT_ONNX_ASR_MODELS": " gigaam-v3-e2e-rnnt, , nemo-parakeet-tdt-0.6b-v3 "},
            clear=True,
        ):
            self.assertEqual(
                get_env_list("FSTT_ONNX_ASR_MODELS"),
                ["gigaam-v3-e2e-rnnt", "nemo-parakeet-tdt-0.6b-v3"],
            )

    def test_get_env_list_returns_empty_for_missing_variable(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(get_env_list("FSTT_ONNX_ASR_MODELS"), [])


class TestMultiModelAsr(unittest.TestCase):
    def setUp(self):
        self.config = AppConfig()
        self.init_stream = patch.object(SpeechService, "_init_stream", return_value=None)
        self.init_stream.start()
        self.addCleanup(self.init_stream.stop)

    def test_models_run_concurrently_and_first_configured_result_wins(self):
        barrier = threading.Barrier(2)

        def recognize_first(path):
            self.assertEqual(path, "/tmp/shared.wav")
            barrier.wait(timeout=1)
            time.sleep(0.02)
            return "first text"

        def recognize_second(path):
            self.assertEqual(path, "/tmp/shared.wav")
            barrier.wait(timeout=1)
            return "second text"

        models = {
            "first-model": MagicMock(recognize=recognize_first),
            "second-model": MagicMock(recognize=recognize_second),
        }
        with (
            patch.object(AudioConfig, "MODEL_NAMES", list(models)),
            patch("fstt.onnx_asr.load_model", side_effect=models.get),
            patch("fstt.log_json") as log_json,
        ):
            result = SpeechService(self.config)._recognize_ru_models(
                [("/tmp/shared.wav", 1.25)]
            )

        self.assertEqual(result, "first text")
        self.assertCountEqual(
            [call.kwargs for call in log_json.call_args_list],
            [
                {"stage": "raw", "model": "first-model", "text": "first text"},
                {"stage": "raw", "model": "second-model", "text": "second text"},
            ],
        )

    def test_recognize_uses_multi_model_path_for_configured_models(self):
        with (
            patch.object(AudioConfig, "MODEL_NAMES", ["first-model"]),
            patch.object(
                SpeechService, "_recognize_ru_models", return_value="first text"
            ) as recognize_russian,
        ):
            result = SpeechService(self.config)._recognize(use_alt_model=False)

        self.assertEqual(result, "first text")
        recognize_russian.assert_called_once_with([(AudioConfig.WAV_FILE, 0.0)])

    def test_recognize_keeps_single_model_path_without_model_names(self):
        model = MagicMock()
        model.recognize.return_value = "single text"
        with (
            patch.object(AudioConfig, "MODEL_NAMES", []),
            patch.object(SpeechService, "_recognize_ru_models") as recognize_russian,
        ):
            service = SpeechService(self.config)
            service.model = model
            result = service._recognize(use_alt_model=False)

        self.assertEqual(result, "single text")
        model.recognize.assert_called_once_with(AudioConfig.WAV_FILE)
        recognize_russian.assert_not_called()

    def test_secondary_model_error_does_not_replace_first_result(self):
        first = MagicMock()
        first.recognize.return_value = "first text"
        second = MagicMock()
        second.recognize.side_effect = RuntimeError("secondary failed")
        with (
            patch.object(AudioConfig, "MODEL_NAMES", ["first-model", "second-model"]),
            patch(
                "fstt.onnx_asr.load_model",
                side_effect=lambda name: {
                    "first-model": first,
                    "second-model": second,
                }[name],
            ),
        ):
            result = SpeechService(self.config)._recognize_ru_models(
                [("/tmp/shared.wav", 1.25)]
            )

        self.assertEqual(result, "first text")

    def test_first_model_error_is_not_replaced_by_secondary_result(self):
        first = MagicMock()
        first.recognize.side_effect = RuntimeError("first failed")
        second = MagicMock()
        second.recognize.return_value = "second text"
        with (
            patch.object(AudioConfig, "MODEL_NAMES", ["first-model", "second-model"]),
            patch(
                "fstt.onnx_asr.load_model",
                side_effect=lambda name: {
                    "first-model": first,
                    "second-model": second,
                }[name],
            ),
        ):
            result = SpeechService(self.config)._recognize_ru_models(
                [("/tmp/shared.wav", 1.25)]
            )

        self.assertIsNone(result)

    def test_empty_first_model_result_returns_none(self):
        for text in (None, "", "   "):
            with self.subTest(text=text):
                first = MagicMock()
                first.recognize.return_value = text
                second = MagicMock()
                second.recognize.return_value = "second text"
                with (
                    patch.object(
                        AudioConfig, "MODEL_NAMES", ["first-model", "second-model"]
                    ),
                    patch(
                        "fstt.onnx_asr.load_model",
                        side_effect=lambda name: {
                            "first-model": first,
                            "second-model": second,
                        }[name],
                    ),
                ):
                    result = SpeechService(self.config)._recognize_ru_models(
                        [("/tmp/shared.wav", 1.25)]
                    )

                self.assertIsNone(result)

    def test_segmented_none_result_returns_none(self):
        model = MagicMock()
        model.recognize.return_value = None
        with (
            patch.object(AudioConfig, "MODEL_NAMES", ["first-model"]),
            patch("fstt.onnx_asr.load_model", return_value=model),
            patch("fstt.log_json") as log_json,
        ):
            result = SpeechService(self.config)._recognize_ru_models(
                [("/tmp/shared.wav", 1.25)], segmented=True
            )

        self.assertIsNone(result)
        log_json.assert_called_once_with(
            stage="raw", model="first-model", text="", segment=0
        )

    def test_models_are_loaded_once_and_reused(self):
        model = MagicMock()
        model.recognize.return_value = "text"
        with (
            patch.object(AudioConfig, "MODEL_NAMES", ["first-model"]),
            patch("fstt.onnx_asr.load_model", return_value=model) as load_model,
        ):
            service = SpeechService(self.config)
            service._recognize_ru_models([("/tmp/shared.wav", 1.25)])
            service._recognize_ru_models([("/tmp/shared.wav", 1.25)])

        load_model.assert_called_once_with("first-model")
        self.assertEqual(model.recognize.call_count, 2)

    def test_duplicate_model_name_is_loaded_once_in_parallel(self):
        model = MagicMock()
        model.recognize.return_value = "text"

        def load_model(_name):
            time.sleep(0.02)
            return model

        with (
            patch.object(AudioConfig, "MODEL_NAMES", ["same-model", "same-model"]),
            patch("fstt.onnx_asr.load_model", side_effect=load_model) as model_loader,
            patch("fstt.log_json"),
        ):
            SpeechService(self.config)._recognize_ru_models(
                [("/tmp/shared.wav", 1.25)]
            )

        model_loader.assert_called_once_with("same-model")

    def test_parakeet_model_name_is_passed_to_onnx_asr(self):
        model = MagicMock()
        model.recognize.return_value = "text"
        with (
            patch.object(AudioConfig, "MODEL_NAMES", ["nemo-parakeet-tdt-0.6b-v3"]),
            patch("fstt.onnx_asr.load_model", return_value=model) as load_model,
        ):
            SpeechService(self.config)._recognize_ru_models(
                [("/tmp/shared.wav", 1.25)]
            )

        load_model.assert_called_once_with("nemo-parakeet-tdt-0.6b-v3")

    def test_alt_model_uses_english_without_running_russian_models(self):
        with (
            patch.object(AudioConfig, "MODEL_NAMES", ["first-model"]),
            patch.object(
                SpeechService, "_recognize_english_model", return_value="english"
            ) as recognize_english,
            patch.object(SpeechService, "_recognize_ru_models") as recognize_russian,
        ):
            result = SpeechService(self.config)._recognize(use_alt_model=True)

        self.assertEqual(result, "english")
        recognize_english.assert_called_once_with()
        recognize_russian.assert_not_called()

    def test_streaming_recognizes_saved_segments_with_all_models(self):
        first = MagicMock()
        first.recognize.side_effect = ["hello world", "world again"]
        second = MagicMock()
        second.recognize.side_effect = ["secondary one", "secondary two"]

        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch("fstt._silero_model_available", return_value=False),
                patch.object(AppSettings, "STREAMING_ENABLED", True),
                patch.object(AppSettings, "RECORDINGS_DIR", tmpdir),
                patch.object(
                    AudioConfig,
                    "MODEL_NAMES",
                    ["first-model", "second-model"],
                ),
                patch(
                    "fstt.onnx_asr.load_model",
                    side_effect=lambda name: {
                        "first-model": first,
                        "second-model": second,
                    }[name],
                ),
                patch("fstt.log_json") as log_json,
            ):
                service = SpeechService(self.config)
                service.start()
                try:
                    session = service._session
                    self.assertIsNone(service._asr_worker)
                    service._on_segment_ready(
                        np.zeros(16000, dtype=np.int16).tobytes(),
                        1.0,
                        "silence",
                        0,
                    )
                    service._on_segment_ready(
                        np.zeros(16000, dtype=np.int16).tobytes(),
                        1.0,
                        "stop",
                        1,
                    )

                    result = service.stop_and_recognize(False)

                    first.recognize.assert_has_calls(
                        [call(session.seg_wav_path(0)), call(session.seg_wav_path(1))]
                    )
                    second.recognize.assert_has_calls(
                        [call(session.seg_wav_path(0)), call(session.seg_wav_path(1))]
                    )
                    self.assertEqual(result, "hello world again")
                    self.assertEqual(log_json.call_count, 4)
                    self.assertTrue(
                        all(
                            item.kwargs.get("stage") == "raw"
                            for item in log_json.call_args_list
                        )
                    )
                    self.assertFalse(os.path.exists(session.jsonl_path))
                    self.assertFalse(os.path.exists(session.final_path))
                finally:
                    if service._asr_worker is not None:
                        service._asr_worker.stop()

    def test_streaming_whitespace_from_first_model_returns_none(self):
        first = MagicMock()
        first.recognize.return_value = "   "
        second = MagicMock()
        second.recognize.return_value = "secondary text"

        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch("fstt._silero_model_available", return_value=False),
                patch.object(AppSettings, "STREAMING_ENABLED", True),
                patch.object(AppSettings, "RECORDINGS_DIR", tmpdir),
                patch.object(
                    AudioConfig,
                    "MODEL_NAMES",
                    ["first-model", "second-model"],
                ),
                patch(
                    "fstt.onnx_asr.load_model",
                    side_effect=lambda name: {
                        "first-model": first,
                        "second-model": second,
                    }[name],
                ),
                patch("fstt.log_json"),
            ):
                service = SpeechService(self.config)
                service.start()
                session = service._session
                service._on_segment_ready(
                    np.zeros(16000, dtype=np.int16).tobytes(),
                    1.0,
                    "stop",
                    0,
                )

                result = service.stop_and_recognize(False)

        self.assertIsNone(result)
        first.recognize.assert_called_once_with(session.seg_wav_path(0))
        second.recognize.assert_called_once_with(session.seg_wav_path(0))


class TestMultiModelFinalize(unittest.TestCase):
    def test_replacement_is_logged_once_as_final_for_first_model(self):
        clipboard = MagicMock()
        effect = FinalizeEffect(
            clipboard,
            MagicMock(),
            MagicMock(),
            AppConfig(),
            word_replacements=[(re.compile(r"\braw\b"), "final")],
        )
        prev = State(phase=Phase.PROCESSING, llm_enabled=False, auto_paste=False)
        next_state = State(phase=Phase.IDLE, llm_enabled=False, auto_paste=False)

        with (
            patch.object(AudioConfig, "MODEL_NAMES", ["first-model", "second-model"]),
            patch("fstt.log_json") as log_json,
        ):
            effect.handle(ASRDone(text="raw."), prev, next_state, MagicMock())

        clipboard.copy_standard.assert_called_once_with("final.")
        log_json.assert_called_once_with(
            stage="final", model="first-model", text="final.", app=None
        )


class TestJsonLogging(unittest.TestCase):
    def test_parallel_calls_write_complete_json_lines(self):
        count = 8
        barrier = threading.Barrier(count)
        stream = SlowStream()

        def write(index):
            barrier.wait(timeout=1)
            log_json(worker=index, text="x" * 50)

        with patch("fstt.sys.stderr", stream):
            threads = [
                threading.Thread(target=write, args=(index,))
                for index in range(count)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=2)

        records = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual({record["worker"] for record in records}, set(range(count)))

    def test_debug_and_json_calls_write_separate_lines(self):
        barrier = threading.Barrier(2)
        stream = SlowStream()
        debug_message = "debug " * 50

        def write_json():
            barrier.wait(timeout=1)
            log_json(event="test", text="x" * 50)

        def write_debug():
            barrier.wait(timeout=1)
            log(debug_message)

        with patch("fstt.FSTT_DEBUG", True), patch("fstt.sys.stderr", stream):
            threads = [
                threading.Thread(target=write_json),
                threading.Thread(target=write_debug),
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=2)

        lines = stream.getvalue().splitlines()
        self.assertIn(debug_message, lines)
        json_lines = [line for line in lines if line != debug_message]
        self.assertEqual(len(json_lines), 1)
        self.assertEqual(json.loads(json_lines[0])["event"], "test")


if __name__ == "__main__":
    unittest.main()
