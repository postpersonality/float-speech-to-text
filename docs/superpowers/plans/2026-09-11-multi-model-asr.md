# Multi-Model ASR Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (- [ ]) syntax for tracking.

**Goal:** Добавить параллельное распознавание одной RU-записи несколькими моделями, включая Parakeet TDT v3, с сырыми записями журнала для всех моделей и обычной финализацией результата первой модели.

**Architecture:** Новая переменная окружения задаёт упорядоченный список RU-моделей. Для полной записи одна задача на модель обрабатывает общий WAV; для потоковой записи одна задача на модель последовательно обрабатывает одинаковый набор VAD-сегментов. Только первая модель возвращает текст в существующий путь ASRDone → FinalizeEffect.

**Tech Stack:** Python 3.12, concurrent.futures.ThreadPoolExecutor, onnx_asr, unittest/pytest, GTK Redux effects.

---

Коммиты исключены из шагов: AGENTS.md разрешает commit только по отдельной команде пользователя.

## Структура изменений

- Modify: fstt.py — разбор списка моделей, параллельный RU-ASR, потоковая сборка в памяти, сырые и финальные записи журнала.
- Create: tests/test_multi_model_asr.py — проверки конфигурации, параллельности, маршрутизации RU/EN, журналирования и потоковых сегментов.
- Modify: README.md — документировать Parakeet TDT v3 и FSTT_ONNX_ASR_MODELS.
- Unchanged: requirements.txt — onnx-asr==0.10.0 уже поддерживает nemo-parakeet-tdt-0.6b-v3.

### Task 1: Разбор списка RU-моделей

**Files:**
- Create: tests/test_multi_model_asr.py
- Modify: fstt.py:1359-1381
- Modify: fstt.py:1434-1446

- [x] **Step 1: Создать падающие тесты разбора**

Создать tests/test_multi_model_asr.py:

    import os
    import re
    import sys
    import tempfile
    import threading
    import time
    import unittest
    from unittest.mock import MagicMock, call, patch

    import numpy as np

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

    from fstt import get_env_list


    class TestModelListConfig(unittest.TestCase):
        def test_comma_separated_models_are_trimmed(self):
            with patch.dict(
                os.environ,
                {"FSTT_ONNX_ASR_MODELS": " gigaam-v3-e2e-rnnt, nemo-parakeet-tdt-0.6b-v3 ,, "},
            ):
                self.assertEqual(
                    get_env_list("FSTT_ONNX_ASR_MODELS"),
                    ["gigaam-v3-e2e-rnnt", "nemo-parakeet-tdt-0.6b-v3"],
                )

        def test_missing_model_list_is_empty(self):
            with patch.dict(os.environ, {}, clear=True):
                self.assertEqual(get_env_list("FSTT_ONNX_ASR_MODELS"), [])


    if __name__ == "__main__":
        unittest.main()

- [x] **Step 2: Проверить правильное падение**

Run:

    python3 -m pytest tests/test_multi_model_asr.py -q

Expected: сборка тестов падает с ImportError для get_env_list.

- [x] **Step 3: Добавить минимальный разбор и настройку**

После get_env_float в fstt.py добавить:

    def get_env_list(name: str) -> list[str]:
        return [
            value.strip()
            for value in os.environ.get(name, "").split(",")
            if value.strip()
        ]

В AudioConfig после MODEL_NAME добавить:

    MODEL_NAMES = get_env_list("FSTT_ONNX_ASR_MODELS")

- [x] **Step 4: Проверить зелёную фазу**

Run:

    python3 -m pytest tests/test_multi_model_asr.py -q

Expected: 2 passed, 0 failed.

### Task 2: Параллельный RU-ASR и два этапа журналирования

**Files:**
- Modify: tests/test_multi_model_asr.py
- Modify: fstt.py:1-40
- Modify: fstt.py:670-688
- Modify: fstt.py:3239-3574

- [x] **Step 1: Добавить падающие тесты параллельности, порядка, ошибок и EN-маршрута**

Расширить импорт из fstt:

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
    )

Добавить:

    class TestParallelRuModels(unittest.TestCase):
        def setUp(self):
            self.model_names = patch.object(
                AudioConfig, "MODEL_NAMES", ["first-model", "second-model"]
            )
            self.streaming = patch.object(AppSettings, "STREAMING_ENABLED", False)
            self.wav_file = patch.object(AudioConfig, "WAV_FILE", "/tmp/shared.wav")
            self.no_stream = patch.object(
                SpeechService, "_init_stream", return_value=None
            )
            self.model_names.start()
            self.streaming.start()
            self.wav_file.start()
            self.no_stream.start()

        def tearDown(self):
            self.no_stream.stop()
            self.wav_file.stop()
            self.streaming.stop()
            self.model_names.stop()

        def test_models_run_concurrently_on_same_wav_and_first_result_wins(self):
            barrier = threading.Barrier(2)
            models = {}

            def load_model(name):
                model = MagicMock()

                def recognize(path):
                    barrier.wait(timeout=2)
                    if name == "first-model":
                        time.sleep(0.05)
                    return name + " raw"

                model.recognize.side_effect = recognize
                models[name] = model
                return model

            service = SpeechService(AppConfig())
            with patch("fstt.onnx_asr.load_model", side_effect=load_model), patch(
                "fstt.log_json"
            ) as log_json:
                result = service._recognize(use_alt_model=False)

            self.assertEqual(result, "first-model raw")
            models["first-model"].recognize.assert_called_once_with("/tmp/shared.wav")
            models["second-model"].recognize.assert_called_once_with("/tmp/shared.wav")
            log_json.assert_has_calls(
                [
                    call(stage="raw", model="first-model", text="first-model raw"),
                    call(stage="raw", model="second-model", text="second-model raw"),
                ],
                any_order=True,
            )

        def test_secondary_failure_does_not_replace_first_result(self):
            first = MagicMock()
            first.recognize.return_value = "first raw"
            second = MagicMock()
            second.recognize.side_effect = RuntimeError("second failed")

            service = SpeechService(AppConfig())
            with patch(
                "fstt.onnx_asr.load_model",
                side_effect=lambda name: {
                    "first-model": first,
                    "second-model": second,
                }[name],
            ), patch("fstt.log_json"):
                result = service._recognize(use_alt_model=False)

            self.assertEqual(result, "first raw")

        def test_first_failure_is_not_replaced_by_secondary_result(self):
            first = MagicMock()
            first.recognize.side_effect = RuntimeError("first failed")
            second = MagicMock()
            second.recognize.return_value = "second raw"

            service = SpeechService(AppConfig())
            with patch(
                "fstt.onnx_asr.load_model",
                side_effect=lambda name: {
                    "first-model": first,
                    "second-model": second,
                }[name],
            ), patch("fstt.log_json"):
                result = service._recognize(use_alt_model=False)

            self.assertIsNone(result)

        def test_models_are_loaded_once_and_reused(self):
            models = {
                "first-model": MagicMock(),
                "second-model": MagicMock(),
            }
            for name, model in models.items():
                model.recognize.return_value = name

            service = SpeechService(AppConfig())
            with patch(
                "fstt.onnx_asr.load_model",
                side_effect=lambda name: models[name],
            ) as load_model, patch("fstt.log_json"):
                service._recognize(use_alt_model=False)
                service._recognize(use_alt_model=False)

            self.assertEqual(load_model.call_count, 2)

        def test_parakeet_identifier_is_passed_to_onnx_asr(self):
            with patch.object(
                AudioConfig,
                "MODEL_NAMES",
                ["nemo-parakeet-tdt-0.6b-v3"],
            ):
                model = MagicMock()
                model.recognize.return_value = "parakeet raw"
                service = SpeechService(AppConfig())
                with patch(
                    "fstt.onnx_asr.load_model", return_value=model
                ) as load_model, patch("fstt.log_json"):
                    result = service._recognize(use_alt_model=False)

            self.assertEqual(result, "parakeet raw")
            load_model.assert_called_once_with("nemo-parakeet-tdt-0.6b-v3")

        def test_english_mode_ignores_ru_model_list(self):
            service = SpeechService(AppConfig())
            with patch.object(
                service,
                "_recognize_english_model",
                return_value="english raw",
            ) as english, patch.object(service, "_recognize_ru_models") as russian:
                result = service._recognize(use_alt_model=True)

            self.assertEqual(result, "english raw")
            english.assert_called_once_with()
            russian.assert_not_called()


    class TestMultiModelFinalizeLog(unittest.TestCase):
        def test_first_model_is_transformed_and_logged_as_final(self):
            clipboard = MagicMock()
            effect = FinalizeEffect(
                clipboard,
                MagicMock(),
                MagicMock(),
                AppConfig(),
                word_replacements=[(re.compile(r"\braw\b"), "final")],
            )
            state = State(
                phase=Phase.IDLE,
                llm_enabled=False,
                auto_paste=False,
                copy_method="clipboard",
            )

            with patch.object(
                AudioConfig,
                "MODEL_NAMES",
                ["first-model", "second-model"],
            ), patch("fstt.log_json") as log_json:
                effect.handle(
                    ASRDone(text="raw.", error=None),
                    State(),
                    state,
                    MagicMock(),
                )

            clipboard.copy_standard.assert_called_once_with("final.")
            log_json.assert_called_once_with(
                stage="final",
                model="first-model",
                text="final.",
                app=None,
            )

- [x] **Step 2: Проверить правильное падение**

Run:

    python3 -m pytest tests/test_multi_model_asr.py -q

Expected: тесты падают, потому что SpeechService выбирает одну модель, не запускает задачи параллельно и не пишет stage/model.

- [x] **Step 3: Реализовать параллельный путь без новых классов**

В начало fstt.py добавить:

    from concurrent.futures import ThreadPoolExecutor

В SpeechService.__init__ после self.model добавить:

    self.models = {}

В SpeechService перед _recognize добавить:

    def _recognize_ru_model(self, model_name, wavs, segmented):
        model = self.models.get(model_name)
        if model is None:
            model = onnx_asr.load_model(model_name)
            self.models[model_name] = model

        records = []
        for index, (wav_path, duration_s) in enumerate(wavs):
            try:
                text = model.recognize(wav_path) or ""
                fields = {
                    "stage": "raw",
                    "model": model_name,
                    "text": text,
                }
                if segmented:
                    fields["segment"] = index
                log_json(**fields)
                records.append(
                    {"type": "segment", "index": index, "text": text}
                )
            except Exception as e:
                log(
                    "ASR failed for %s segment %s: %s"
                    % (model_name, index, e)
                )
                records.append(
                    {
                        "type": "error",
                        "index": index,
                        "duration_s": duration_s,
                    }
                )
        return records

    def _recognize_ru_models(self, wavs, segmented=False):
        model_names = self.config.audio.MODEL_NAMES
        with ThreadPoolExecutor(max_workers=len(model_names)) as executor:
            futures = [
                executor.submit(
                    self._recognize_ru_model,
                    model_name,
                    wavs,
                    segmented,
                )
                for model_name in model_names
            ]
            results = []
            for model_name, future in zip(model_names, futures):
                try:
                    results.append(future.result())
                except Exception as e:
                    log("Failed to load ASR model %s: %s" % (model_name, e))
                    results.append([])

        first = results[0]
        if segmented:
            text = self._assembler.assemble_records(first)
            return text or None
        if not first or first[0]["type"] != "segment":
            return None
        return first[0]["text"] or None

В _recognize сразу после существующего возврата из EN-ветки добавить:

    if self.config.audio.MODEL_NAMES:
        return self._recognize_ru_models(
            [(self.config.audio.WAV_FILE, 0.0)]
        )

В FinalizeEffect.copy_paste заменить единственный вызов log_json:

    if not state.llm_enabled and self.config.audio.MODEL_NAMES:
        log_json(
            stage="final",
            model=self.config.audio.MODEL_NAMES[0],
            text=text,
            app=app_id,
        )
    else:
        log_json(text=text, app=app_id)

FinalizeEffect.handle не менять: только первая модель возвращается из _recognize, поэтому только она создаёт ASRDone и проходит apply_replacements/smart_process.

- [x] **Step 4: Проверить зелёную фазу и старый EN-путь**

Run:

    python3 -m pytest tests/test_multi_model_asr.py tests/test_english_asr_cohere.py tests/test_paste_rules.py -q

Expected: все тесты проходят, 0 failed.

### Task 3: Потоковые сегменты без сохранения распознанного текста

**Files:**
- Modify: tests/test_multi_model_asr.py
- Modify: fstt.py:2238-2265
- Modify: fstt.py:3330-3508

- [x] **Step 1: Добавить падающий потоковый тест**

Добавить в tests/test_multi_model_asr.py:

    class TestStreamingParallelRuModels(unittest.TestCase):
        @patch.object(SpeechService, "_init_stream", return_value=None)
        def test_same_segments_go_to_all_models_without_text_files(
            self, _init_stream
        ):
            with tempfile.TemporaryDirectory() as recordings_dir, patch.object(
                AppSettings, "STREAMING_ENABLED", True
            ), patch.object(
                AppSettings, "RECORDINGS_DIR", recordings_dir
            ), patch.object(
                AudioConfig,
                "MODEL_NAMES",
                ["first-model", "second-model"],
            ), patch(
                "fstt._silero_model_available", return_value=False
            ):
                service = SpeechService(AppConfig())
                service.start()
                session = service._session
                self.assertIsNone(service._asr_worker)

                service._endpoint_detector = MagicMock()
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

                first = MagicMock()
                first.recognize.side_effect = [
                    "hello world",
                    "world again",
                ]
                second = MagicMock()
                second.recognize.side_effect = [
                    "secondary one",
                    "secondary two",
                ]

                with patch(
                    "fstt.onnx_asr.load_model",
                    side_effect=lambda name: {
                        "first-model": first,
                        "second-model": second,
                    }[name],
                ), patch("fstt.log_json") as log_json:
                    result = service.stop_and_recognize(
                        use_alt_model=False
                    )

                paths = [
                    session.seg_wav_path(0),
                    session.seg_wav_path(1),
                ]
                first.recognize.assert_has_calls(
                    [call(paths[0]), call(paths[1])]
                )
                second.recognize.assert_has_calls(
                    [call(paths[0]), call(paths[1])]
                )
                self.assertEqual(result, "hello world again")
                self.assertEqual(
                    len(
                        [
                            item
                            for item in log_json.call_args_list
                            if item.kwargs["stage"] == "raw"
                        ]
                    ),
                    4,
                )
                self.assertFalse(os.path.exists(session.jsonl_path))
                self.assertFalse(os.path.exists(session.final_path))

- [x] **Step 2: Проверить правильное падение**

Run:

    python3 -m pytest tests/test_multi_model_asr.py::TestStreamingParallelRuModels -q

Expected: тест падает, потому что start создаёт одиночный StreamingAsrWorker, а результаты пишутся в transcript.jsonl/final.txt.

- [x] **Step 3: Разрешить TranscriptAssembler собирать записи из памяти**

Заменить начало TranscriptAssembler:

    class TranscriptAssembler:
        def __init__(self, dedup_window_words: int = 15):
            self._window = dedup_window_words

        def assemble(self, jsonl_path: str) -> str:
            return self.assemble_records(self._load_jsonl(jsonl_path))

        def assemble_records(self, records: list[dict]) -> str:
            records = sorted(records, key=lambda record: record["index"])
            parts = []
            for index, record in enumerate(records):
                if record["type"] == "error":
                    parts.append(self._error_marker(record))
                else:
                    text = record["text"]
                    if (
                        index > 0
                        and records[index - 1]["type"] == "segment"
                    ):
                        text = self._dedup(
                            records[index - 1]["text"],
                            text,
                        )
                    parts.append(text)
            return " ".join(parts)

Остальные методы TranscriptAssembler оставить без изменений.

- [x] **Step 4: Собирать многомодельные сегменты в памяти**

В SpeechService.start после создания StreamingSession ветвить создание worker:

    if self.config.audio.MODEL_NAMES:
        self._asr_worker = None
    else:
        def _model_factory():
            if not self.model:
                self.model = onnx_asr.load_model(
                    self.config.audio.MODEL_NAME
                )
            return self.model

        self._asr_worker = StreamingAsrWorker(
            model=self.model,
            session=self._session,
            sample_rate=self.config.audio.SAMPLE_RATE,
            max_attempts=self.config.settings.ASR_MAX_ATTEMPTS,
            reinit_model_on_retry=(
                self.config.settings.ASR_RETRY_REINIT_MODEL
            ),
            is_session_active=(
                lambda sid, self=self:
                sid == self._active_session_id
            ),
            model_factory=_model_factory,
        )

В _on_segment_ready после создания SegmentReady добавить:

    if self.config.audio.MODEL_NAMES:
        self._segments.append(segment)
        log(
            "Segment %s collected for %s RU models"
            % (segment_index, len(self.config.audio.MODEL_NAMES))
        )
        return

Перед _save_wav добавить:

    def _save_segment_wav(self, path, audio_data):
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.config.audio.SAMPLE_RATE)
            wf.writeframes(audio_data)

В потоковой ветке stop_and_recognize после EN-ветки и до проверки worker/session добавить:

    if self.config.audio.MODEL_NAMES:
        session = self._session
        if session is None:
            log("Streaming stop called without an active session")
            return None

        wavs = []
        for segment in sorted(
            self._segments,
            key=lambda item: item.segment_index,
        ):
            wav_path = session.seg_wav_path(segment.segment_index)
            self._save_segment_wav(wav_path, segment.audio_data)
            wavs.append((wav_path, segment.duration_s))

        self._active_session_id = None
        self._session = None
        return self._recognize_ru_models(wavs, segmented=True)

Этот путь не вызывает StreamingAsrWorker._append_record и не записывает session.jsonl_path/session.final_path.

- [x] **Step 5: Проверить потоковый и одиночный режимы**

Run:

    python3 -m pytest tests/test_multi_model_asr.py tests/test_streaming_session.py tests/test_vad_segmentation.py -q

Expected: все тесты проходят, 0 failed.

### Task 4: Документация и полная проверка

**Files:**
- Modify: README.md:75-100

- [x] **Step 1: Документировать конфигурацию**

В раздел «Модель распознавания» добавить:

    Для параллельного распознавания в RU-режиме задайте модели
    через запятую:

        FSTT_ONNX_ASR_MODELS=gigaam-v3-e2e-rnnt,nemo-parakeet-tdt-0.6b-v3

    Все модели получают один WAV или одинаковые VAD-сегменты.
    В основном журнале сохраняется сырой результат каждой модели.
    Результат первой модели дополнительно проходит словарь замен и
    умную обработку, журналируется как финальный, копируется и
    вставляется. Переключатель EN/RU продолжает работать; EN использует
    одиночную Cohere-модель из FSTT_ONNX_ASR_MODEL_ALT.

- [x] **Step 2: Проверить синтаксис и целевые тесты**

Run:

    python3 -m py_compile fstt.py
    python3 -m pytest tests/test_multi_model_asr.py tests/test_english_asr_cohere.py tests/test_streaming_session.py tests/test_vad_segmentation.py tests/test_paste_rules.py -q

Expected: py_compile завершается с кодом 0; все тесты проходят, 0 failed.

- [x] **Step 3: Выполнить полный регрессионный прогон**

Run:

    python3 -m pytest -q

Expected: 0 failed.

Фактический результат: `python3 -m pytest -q` в текущем окружении останавливается
при сборе внешнего игнорируемого каталога `flatpak-build/var/run/host/.../test_calque_morph.py`,
который завершает импорт через `SystemExit(0)`. Полный набор тестов проекта без этого
каталога (`python3 -m pytest -q --ignore=flatpak-build`) — `193 passed`.

- [x] **Step 4: Проверить итоговый diff**

Run:

    git diff --check
    git diff -- fstt.py README.md
    git diff --no-index /dev/null tests/test_multi_model_asr.py || test $? -eq 1

Expected: git diff --check не выводит ошибок; две команды diff показывают конфигурацию моделей, параллельный RU-ASR, журналирование, потоковую сборку, тесты и README. Пользовательские изменения configs/word_replacements.json не затронуты.
