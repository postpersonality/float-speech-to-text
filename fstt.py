#!/usr/bin/python3
"""
Плавающее окно для записи и распознавания речи с микрофона.

Архитектура приложения специально осознанно выбрана как God-file
"""

from __future__ import annotations
import sys
import wave
import time
import numpy as np
import sounddevice as sd
import onnx_asr
import threading
import queue
import onnxruntime as ort
import signal
import json
import os
import re
import hashlib
import subprocess
import shutil
import shlex
import pathlib
import datetime
import random
import httpx
import gi
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv

# Загружаем переменные из .env файла, если он существует
load_dotenv()

from enum import Enum
from typing import Callable, Optional, Protocol, Union, List
from dataclasses import dataclass, replace

gi.require_version("Gtk", "3.0")
gi.require_version("GtkLayerShell", "0.1")
gi.require_version("Gdk", "3.0")
from gi.repository import Gtk, GtkLayerShell, GLib, Gdk

# Каталог скрипта: дефолтные пути привязаны к нему, а не к cwd, чтобы запуск
# из ярлыка (cwd=$HOME, COSMIC игнорирует Path=) находил конфиги и словарь.
_APP_DIR = os.path.dirname(os.path.abspath(__file__))


# ============================================================================
# REDUX АРХИТЕКТУРА - УПРАВЛЕНИЕ СОСТОЯНИЕМ
# ============================================================================


class Phase(Enum):
    """Фазы приложения"""

    IDLE = "idle"
    RECORDING = "recording"
    PROCESSING = "processing"
    POST_PROCESSING = "post_processing"
    RESTARTING = "restarting"


@dataclass(frozen=True)
class State:
    """
    Неизменяемое состояние приложения.

    Все изменения состояния проходят через reducer, который возвращает новый экземпляр State.
    Это обеспечивает предсказуемые переходы состояний и устраняет race conditions.
    """

    # Текущая фаза
    phase: Phase = Phase.IDLE

    # Настройки (изменяемые в runtime)
    llm_enabled: bool = True  # Use alternative English ASR model instead of gigaam
    auto_paste: bool = True
    copy_method: str = "clipboard"  # "clipboard" | "primary"
    smart_text_processing: bool = False
    smart_short_phrase_words: int = 3

    # Данные
    recognized_text: Optional[str] = None
    processed_text: Optional[str] = None
    error: Optional[str] = None

    # Связанное с интерфейсом
    current_monitor_name: Optional[str] = None
    rel_x: float = 0.5  # Относительная позиция центра (0.0 - 1.0)
    rel_y: float = 0.1  # Относительная позиция центра (0.0 - 1.0)


# --- UI события ---
@dataclass(frozen=True)
class UIStart:
    """Пользователь нажал кнопку старт/запись"""

    pass


@dataclass(frozen=True)
class UIStop:
    """Пользователь нажал кнопку стоп"""

    pass


@dataclass(frozen=True)
class UIRestart:
    """Пользователь нажал кнопку перезапуска во время записи"""

    pass


@dataclass(frozen=True)
class UIToggleAltModel:
    """Пользователь переключил альтернативную ASR модель"""

    pass


# --- Результаты async операций ---
@dataclass(frozen=True)
class ASRDone:
    """ASR (распознавание речи) завершено"""

    text: Optional[str]
    error: Optional[str] = None


@dataclass(frozen=True)
class LLMDone:
    """LLM пост-обработка завершена"""

    text: Optional[str]
    error: Optional[str] = None


@dataclass(frozen=True)
class RestartDone:
    """Перезапуск записи завершён"""

    success: bool
    error: Optional[str] = None


# --- Системные события ---
@dataclass(frozen=True)
class MonitorChanged:
    """Конфигурация монитора изменилась или окно перемещено на новый монитор"""

    monitor_name: Optional[str]
    rel_x: Optional[float] = None
    rel_y: Optional[float] = None


@dataclass(frozen=True)
class WindowPositionChanged:
    """Относительная позиция окна изменилась"""

    rel_x: float
    rel_y: float
    is_manual: bool = False


@dataclass(frozen=True)
class SegmentReady:
    """A VAD-detected audio segment is ready for recognition."""

    audio_data: bytes  # raw int16 bytes
    duration_s: float  # segment duration for logging
    close_reason: str  # "silence" | "soft_max" | "hard_max" | "stop"
    segment_index: int


# Union тип для всех действий
Action = Union[
    UIStart,
    UIStop,
    UIRestart,
    UIToggleAltModel,
    ASRDone,
    LLMDone,
    RestartDone,
    MonitorChanged,
    WindowPositionChanged,
    SegmentReady,
]


class Reducer:
    """
    Чистый reducer - обрабатывает переходы состояний без побочных эффектов.

    Каждый обработчик:
    1. Проверяет, разрешён ли переход
    2. Возвращает новый State (или тот же state, если переход невалиден)
    3. Никогда не выполняет I/O или async операции
    """

    @staticmethod
    def handle_ui_start(state: State, action: UIStart) -> State:
        """Пользователь хочет начать запись"""
        if state.phase != Phase.IDLE:
            return state

        return replace(
            state,
            phase=Phase.RECORDING,
            error=None,
            recognized_text=None,
            processed_text=None,
        )

    @staticmethod
    def handle_ui_stop(state: State, action: UIStop) -> State:
        """Пользователь хочет остановить запись и распознать"""
        if state.phase != Phase.RECORDING:
            return state

        return replace(state, phase=Phase.PROCESSING, error=None)

    @staticmethod
    def handle_ui_restart(state: State, action: UIRestart) -> State:
        """Пользователь хочет перезапустить запись"""
        if state.phase != Phase.RECORDING:
            return state

        return replace(state, phase=Phase.RESTARTING, error=None)

    @staticmethod
    def handle_ui_toggle_alt_model(state: State, action: UIToggleAltModel) -> State:
        """Пользователь переключил альтернативную ASR модель"""
        return replace(state, llm_enabled=not state.llm_enabled)

    @staticmethod
    def handle_asr_done(state: State, action: ASRDone) -> State:
        """ASR завершено с текстом или ошибкой"""
        # Игнорируем результаты, если мы уже не в фазе PROCESSING
        if state.phase != Phase.PROCESSING:
            return state

        # Обрабатываем ошибку или пустой текст
        if action.error or not action.text:
            return replace(
                state,
                phase=Phase.IDLE,
                error=action.error or "empty asr",
                recognized_text=None,
            )

        # Успех - переходим в IDLE (POST_PROCESSING phase removed)
        return replace(
            state,
            recognized_text=action.text,
            phase=Phase.IDLE,
            error=None,
        )

    @staticmethod
    def handle_llm_done(state: State, action: LLMDone) -> State:
        """LLM пост-обработка завершена"""
        # Игнорируем результаты, если мы уже не в фазе POST_PROCESSING
        if state.phase != Phase.POST_PROCESSING:
            return state

        # Обрабатываем ошибку или пустой текст
        if action.error or not action.text:
            # Можно вернуться к recognized_text, но пока просто ошибка
            return replace(
                state,
                phase=Phase.IDLE,
                error=action.error or "empty llm",
                processed_text=None,
            )

        # Успех
        return replace(state, processed_text=action.text, phase=Phase.IDLE, error=None)

    @staticmethod
    def handle_restart_done(state: State, action: RestartDone) -> State:
        """Перезапуск записи завершён"""
        # Игнорируем результаты, если мы уже не в фазе RESTARTING
        if state.phase != Phase.RESTARTING:
            return state

        if action.success:
            return replace(
                state,
                phase=Phase.RECORDING,
                error=None,
                recognized_text=None,
                processed_text=None,
            )

        return replace(state, phase=Phase.IDLE, error=action.error or "restart failed")

    @staticmethod
    def handle_monitor_changed(state: State, action: MonitorChanged) -> State:
        """Конфигурация монитора изменилась"""
        if action.monitor_name == state.current_monitor_name:
            if action.rel_x is not None and action.rel_y is not None:
                return replace(state, rel_x=action.rel_x, rel_y=action.rel_y)
            return state

        # Если при смене монитора переданы координаты - применяем их сразу
        if action.rel_x is not None and action.rel_y is not None:
            return replace(
                state,
                current_monitor_name=action.monitor_name,
                rel_x=action.rel_x,
                rel_y=action.rel_y,
            )

        return replace(state, current_monitor_name=action.monitor_name)

    @staticmethod
    def handle_window_position_changed(
        state: State, action: WindowPositionChanged
    ) -> State:
        """Позиция окна изменилась"""
        return replace(state, rel_x=action.rel_x, rel_y=action.rel_y)

    @staticmethod
    def reduce(state: State, action: Action) -> State:
        """
        Главный dispatcher reducer'а.

        Перенаправляет действия соответствующим обработчикам и возвращает новое состояние.
        """
        if isinstance(action, UIStart):
            return Reducer.handle_ui_start(state, action)
        elif isinstance(action, UIStop):
            return Reducer.handle_ui_stop(state, action)
        elif isinstance(action, UIRestart):
            return Reducer.handle_ui_restart(state, action)
        elif isinstance(action, UIToggleAltModel):
            return Reducer.handle_ui_toggle_alt_model(state, action)
        elif isinstance(action, ASRDone):
            return Reducer.handle_asr_done(state, action)
        elif isinstance(action, LLMDone):
            return Reducer.handle_llm_done(state, action)
        elif isinstance(action, RestartDone):
            return Reducer.handle_restart_done(state, action)
        elif isinstance(action, MonitorChanged):
            return Reducer.handle_monitor_changed(state, action)
        elif isinstance(action, WindowPositionChanged):
            return Reducer.handle_window_position_changed(state, action)

        return state


class Store:
    """
    Центральное хранилище состояния с dispatch и подпиской.

    Ответственность:
    - Хранить текущее состояние
    - Разрешать изменения состояния через dispatch(action)
    - Уведомлять подписчиков об изменениях состояния
    - Координировать эффекты
    """

    def __init__(
        self, initial: State, reducer: Callable[[State, Action], State], effects: List
    ):
        """
        Инициализация хранилища.

        Args:
            initial: Начальное состояние
            reducer: Чистая функция (State, Action) -> State
            effects: Список обработчиков эффектов
        """
        self._state = initial
        self._reducer = reducer
        self._effects = effects
        self._subs = []
        self._lock = threading.Lock()

    @property
    def state(self) -> State:
        """Получить текущее состояние (потокобезопасное чтение)"""
        with self._lock:
            return self._state

    def subscribe(self, fn: Callable[[State], None]) -> Callable[[], None]:
        """
        Подписаться на изменения состояния.

        Args:
            fn: Callback функция, которая получает новое состояние

        Returns:
            Функция отписки
        """
        self._subs.append(fn)
        # Сразу вызываем с текущим состоянием
        fn(self._state)
        # Возвращаем функцию отписки
        return lambda: self._subs.remove(fn) if fn in self._subs else None

    def dispatch(self, action: Action) -> None:
        """
        Отправить действие для обновления состояния и запуска эффектов.

        Это ЕДИНСТВЕННЫЙ способ изменить состояние. Поток выполнения:
        1. Запустить reducer для получения нового состояния (синхронно, чисто)
        2. Уведомить подписчиков в главном потоке GTK
        3. Запустить эффекты (могут отправить больше действий)

        Args:
            action: Действие для отправки
        """
        # Шаг 1: Запустить reducer (потокобезопасно)
        with self._lock:
            prev = self._state
            next_state = self._reducer(prev, action)
            self._state = next_state

        # Шаг 2: Уведомить подписчиков в главном потоке GTK
        for fn in list(self._subs):
            GLib.idle_add(fn, next_state)

        # Шаг 3: Запустить эффекты (они могут отправить больше действий)
        for eff in self._effects:
            eff.handle(action, prev, next_state, self.dispatch)


# ============================================================================
# REDUX АРХИТЕКТУРА - ЭФФЕКТЫ (ПОБОЧНЫЕ ЭФФЕКТЫ)
# ============================================================================


class StartRecordingEffect:
    """
    Начинает запись когда пользователь нажимает кнопку старт.

    Срабатывает на: UIStart действие при переходе IDLE -> RECORDING
    Побочный эффект: Вызов speech.start()
    При ошибке: Отправляет ASRDone с ошибкой
    """

    def __init__(self, speech):
        """
        Args:
            speech: Реализация SpeechProtocol
        """
        self.speech = speech

    def handle(
        self, action: Action, prev: State, next: State, dispatch: Callable
    ) -> None:
        """Обработка UIStart действия"""
        if (
            isinstance(action, UIStart)
            and prev.phase == Phase.IDLE
            and next.phase == Phase.RECORDING
        ):
            ok = self.speech.start()
            if not ok:
                log("❌ Не удалось запустить запись")
                dispatch(ASRDone(text=None, error="failed to start recording"))


class ASREffect:
    """
    Выполняет распознавание речи когда пользователь останавливает запись.

    Срабатывает на: UIStop действие при переходе RECORDING -> PROCESSING
    Побочный эффект: Запуск speech.stop_and_recognize() async
    Результат: Отправляет ASRDone с текстом или ошибкой
    """

    def __init__(self, speech, async_runner):
        """
        Args:
            speech: Реализация SpeechProtocol
            async_runner: Класс AsyncTaskRunner
        """
        self.speech = speech
        self.async_runner = async_runner

    def handle(
        self, action: Action, prev: State, next: State, dispatch: Callable
    ) -> None:
        """Обработка UIStop действия"""
        if (
            isinstance(action, UIStop)
            and prev.phase == Phase.RECORDING
            and next.phase == Phase.PROCESSING
        ):
            use_alt_model = next.llm_enabled

            def task():
                try:
                    text = self.speech.stop_and_recognize(use_alt_model=use_alt_model)
                    return (text, None)
                except Exception as e:
                    log(f"❌ Ошибка ASR: {e}")
                    return (None, str(e))

            def done(result):
                text, err = result
                dispatch(ASRDone(text=text, error=err))

            self.async_runner.run_async(task, done)


class LLMEffect:
    """
    Выполняет LLM пост-обработку распознанного текста.

    Срабатывает на: ASRDone действие когда llm_enabled=True
    Побочный эффект: Запуск post_processing.process() async
    Результат: Отправляет LLMDone с обработанным текстом или ошибкой
    """

    def __init__(self, post_processing, async_runner):
        """
        Args:
            post_processing: Реализация PostProcessingProtocol
            async_runner: Класс AsyncTaskRunner
        """
        self.pp = post_processing
        self.async_runner = async_runner

    def handle(
        self, action: Action, prev: State, next: State, dispatch: Callable
    ) -> None:
        """Обработка ASRDone действия"""
        # Срабатываем только на ASRDone
        if not isinstance(action, ASRDone):
            return

        # Только если LLM включён и есть текст
        if not next.llm_enabled:
            return
        if not action.text:
            return

        def task():
            try:
                processed = self.pp.process(action.text)
                return (processed, None)
            except Exception as e:
                log(f"❌ Ошибка LLM: {e}")
                return (None, str(e))

        def done(result):
            text, err = result
            dispatch(LLMDone(text=text, error=err))

        self.async_runner.run_async(task, done)


class FinalizeEffect:
    """
    Финализирует обработку текста копированием и вставкой.

    Это КРИТИЧЕСКИЙ эффект, который исправляет баг двойного copy/paste.
    Он обеспечивает ровно ОДНУ финализацию на сессию.

    Срабатывает на:
    1. ASRDone когда llm_enabled=False (копирует распознанный текст)
    2. LLMDone (копирует обработанный текст, или fallback на распознанный)

    Побочные эффекты:
    - Применяет умную обработку текста
    - Копирует в clipboard/primary
    - Автовставка если включена
    """

    def __init__(
        self,
        clipboard,
        paste,
        glib_module,
        config,
        window_detector=None,
        paste_rules=None,
        word_replacements=None,
        replacements_file=None,
    ):
        """
        Args:
            clipboard: Реализация ClipboardProtocol
            paste: Реализация PasteProtocol
            glib_module: Модуль GLib для timeout_add
            config: AppConfig для задержек
            window_detector: Реализация WindowDetectorProtocol для определения активного окна
            paste_rules: PasteRulesConfig для выбора метода вставки
            word_replacements: Список (compiled_regex, замена), если правила инжектятся напрямую
            replacements_file: Путь к JSON-словарю; если задан, эффект грузит и перезагружает его сам
        """
        self.clipboard = clipboard
        self.paste = paste
        self.GLib = glib_module
        self.config = config
        self.window_detector = window_detector
        self.paste_rules = paste_rules
        self.replacements_file = replacements_file
        self._replacements_hash = None
        if replacements_file:
            rules, digest = self._load_replacements(replacements_file)
            self.word_replacements = rules if rules is not None else (word_replacements or [])
            self._replacements_hash = digest
        else:
            self.word_replacements = word_replacements or []
        if self.word_replacements:
            log(f"📖 Словарь замен загружен: {len(self.word_replacements)} правил")

    @staticmethod
    def _load_replacements(path):
        """Читает файл словаря: (rules, hash) или (None, None) при ошибке/битом JSON. Тихо."""
        try:
            with open(path, "rb") as f:
                raw = f.read()
        except OSError:
            return None, None
        try:
            data = json.loads(raw)
        except ValueError:
            return None, None
        if not isinstance(data, dict):
            return None, None
        return compile_word_replacements(data), hashlib.md5(raw).hexdigest()

    def reload_replacements_if_changed(self) -> bool:
        """Тихо проверяет файл словаря; при изменении содержимого перезагружает и логирует.

        Возвращает True всегда, чтобы GLib-таймер продолжал работу. Если файл недоступен
        (нет/занят записью) или JSON битый — старые правила сохраняются, без лога.
        """
        if not self.replacements_file:
            return True
        rules, digest = self._load_replacements(self.replacements_file)
        if digest is None or digest == self._replacements_hash:
            return True
        old = len(self.word_replacements)
        self.word_replacements = rules
        self._replacements_hash = digest
        log(f"🔁 Словарь замен обновлён: {old}→{len(rules)} правил")
        return True

    def apply_replacements(self, text: str) -> str:
        """Применить словарь замен. Логирует diff если что-то изменилось."""
        if not text or not self.word_replacements:
            return text
        corrected = apply_word_replacements(text, self.word_replacements)
        if corrected != text:
            log(f"🔁 После замен: {corrected}")
        return corrected

    def smart_process(self, state: State, text: str) -> str:
        """Применить умную обработку текста если включена"""
        if not state.smart_text_processing:
            return text

        words = len(text.split())
        if words <= state.smart_short_phrase_words:
            # Короткая фраза: lowercase, убрать точку в конце
            return text.lower().rstrip(".")
        else:
            # Длинная фраза: добавить перевод строки
            return text + " \n"

    def copy_paste(self, state: State, text: str) -> None:
        """Копировать текст и опционально вставить"""
        # Определить метод вставки на основе активного окна (нужно ДО копирования)
        paste_method = None
        app_id = None
        if state.auto_paste and self.window_detector and self.paste_rules:
            log("🪟 FinalizeEffect: Определяем активное окно...")
            app_id = self.window_detector.get_active_app_id()
            if app_id:
                paste_method = self.paste_rules.get_paste_method(app_id)
                log(
                    f"✅ FinalizeEffect: Выбран метод вставки '{paste_method}' для '{app_id}'"
                )
            else:
                paste_method = self.paste_rules.default_method
                log(
                    f"ℹ️  FinalizeEffect: Активное окно не определено, используем метод по умолчанию '{paste_method}'"
                )
        if not state.llm_enabled and self.config.audio.MODEL_NAMES:
            log_json(
                stage="final",
                model=self.config.audio.MODEL_NAMES[0],
                text=text,
                app=app_id,
            )
        else:
            log_json(text=text, app=app_id)

        # Копировать в соответствующий буфер обмена
        # shift_insert требует primary selection, остальные — clipboard
        if paste_method == "shift_insert":
            self.clipboard.copy_primary(text)
            log("📋 Скопировано в primary selection (для shift_insert)")
        elif state.copy_method == "clipboard":
            self.clipboard.copy_standard(text)
        else:
            self.clipboard.copy_primary(text)

        # Автовставка если включена
        if state.auto_paste:
            delay_ms = self.config.settings.PASTE_DELAY_MS

            # Передать метод вставки в callback
            def paste_callback():
                if paste_method:
                    self.paste.paste(paste_method)
                else:
                    self.paste.paste()
                return False

            self.GLib.timeout_add(delay_ms, paste_callback)
            log(f"⌨️  Авто-вставка запланирована ({delay_ms}ms)")

    def handle(
        self, action: Action, prev: State, next: State, dispatch: Callable
    ) -> None:
        """Обработка триггеров финализации"""

        # Случай 1: ASRDone => финализировать распознанным текстом (LLM feature removed)
        if isinstance(action, ASRDone):
            if action.text and next.phase == Phase.IDLE:
                log("✅ Финализация после ASR")
                text = self.apply_replacements(action.text)
                text = self.smart_process(next, text)
                self.copy_paste(next, text)
            return

        # Случай 2: LLMDone => финализировать обработанным текстом (или fallback)
        if isinstance(action, LLMDone):
            if next.phase == Phase.IDLE:
                # Использовать обработанный текст если доступен, иначе fallback на распознанный
                base = action.text or next.recognized_text
                if base:
                    log("✅ Финализация после LLM")
                    text = self.apply_replacements(base)
                    text = self.smart_process(next, text)
                    self.copy_paste(next, text)
                else:
                    log("⚠️  Нет текста для финализации")


class RestartEffect:
    """
    Перезапускает запись остановкой, ожиданием и повторным запуском.

    Срабатывает на: UIRestart действие при переходе RECORDING -> RESTARTING
    Побочные эффекты:
    1. Остановка записи (без распознавания)
    2. Ожидание (задержка)
    3. Повторный запуск записи
    Результат: Отправляет RestartDone с успехом/ошибкой
    """

    def __init__(self, speech, async_runner, restart_delay_sec: float):
        """
        Args:
            speech: Реализация SpeechProtocol
            async_runner: Класс AsyncTaskRunner
            restart_delay_sec: Задержка между остановкой и запуском
        """
        self.speech = speech
        self.async_runner = async_runner
        self.delay = restart_delay_sec

    def handle(
        self, action: Action, prev: State, next: State, dispatch: Callable
    ) -> None:
        """Обработка UIRestart действия"""
        if (
            isinstance(action, UIRestart)
            and prev.phase == Phase.RECORDING
            and next.phase == Phase.RESTARTING
        ):
            log("🔄 Перезапуск записи...")

            def task():
                try:
                    # Остановка без распознавания
                    self.speech.stop()
                    log(f"⏸️  Запись остановлена, ожидание {self.delay}s...")

                    # Задержка
                    time.sleep(self.delay)

                    # Запуск снова
                    ok = self.speech.start()
                    return (ok, None)
                except Exception as e:
                    log(f"❌ Ошибка перезапуска: {e}")
                    return (False, str(e))

            def done(result):
                ok, err = result
                dispatch(RestartDone(success=ok, error=err))

            self.async_runner.run_async(task, done)


class SettingsPersistenceEffect:
    """
    Сохраняет настройки пользователя в JSON файл при их изменении.

    Срабатывает на: UIToggleAltModel и другие actions, меняющие настройки
    Побочный эффект: Запись settings.json в ~/.config/float-speech-to-text/
    """

    def __init__(self, settings_file: str):
        """
        Args:
            settings_file: Путь к файлу настроек (JSON)
        """
        self.settings_file = settings_file
        # Создаём директорию если не существует
        os.makedirs(os.path.dirname(settings_file), exist_ok=True)

    def handle(
        self, action: Action, prev: State, next: State, dispatch: Callable
    ) -> None:
        """Обработка изменений настроек"""
        # Сохраняем только при изменении llm_enabled (переключатель модели EN/RU)
        if prev.llm_enabled != next.llm_enabled:
            self._save_settings(next)

    def _save_settings(self, state: State) -> None:
        """Сохраняет настройки в JSON файл"""
        try:
            # Сохраняем только динамические настройки UI (переключатель модели EN/RU)
            # Остальные настройки читаются из .env при каждом запуске
            settings = {
                "llm_enabled": state.llm_enabled,
            }

            with open(self.settings_file, "w", encoding="utf-8") as f:
                json.dump(settings, f, indent=2, ensure_ascii=False)

            log(f"💾 Настройки сохранены в {self.settings_file}")
        except Exception as e:
            log(f"❌ Ошибка сохранения настроек: {e}")

    @staticmethod
    def load_settings(settings_file: str) -> dict:
        """Загружает настройки из JSON файла"""
        try:
            if os.path.exists(settings_file):
                with open(settings_file, "r", encoding="utf-8") as f:
                    settings = json.load(f)
                log(f"📂 Настройки загружены из {settings_file}")
                return settings
        except Exception as e:
            log(f"❌ Ошибка загрузки настроек: {e}")

        return {}


class WindowPersistenceEffect:
    """
    Управляет загрузкой и сохранением позиции окна через Redux.

    Срабатывает на:
    1. MonitorChanged: Загружает позицию для нового монитора и отправляет WindowPositionChanged
    2. WindowPositionChanged: Сохраняет новую позицию для текущего монитора
    """

    def __init__(self, monitor_manager, window_persistence, config):
        """
        Args:
            monitor_manager: MonitorManager для расчётов позиций
            window_persistence: WindowPositionPersistence для I/O
            config: AppConfig
        """
        self.mm = monitor_manager
        self.wp = window_persistence
        self.config = config

    def handle(
        self, action: Action, prev: State, next: State, dispatch: Callable
    ) -> None:
        """Обработка событий монитора и позиции"""

        # Сохраняем позицию только если она была изменена вручную (перетаскивание)
        if isinstance(action, WindowPositionChanged) and action.is_manual:
            if next.current_monitor_name:
                self.wp.save_position(
                    next.current_monitor_name, action.rel_x, action.rel_y
                )
                self.wp.save_last_monitor(next.current_monitor_name)


# ============================================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================================


FSTT_DEBUG = os.environ.get("FSTT_DEBUG", "").lower() in ("1", "true", "yes")
_LOG_LOCK = threading.Lock()


def log(message):
    """Отладочный лог в stderr; печатается только при FSTT_DEBUG=1"""
    if FSTT_DEBUG:
        with _LOG_LOCK:
            print(message, file=sys.stderr)


_JOURNAL = None  # fstt.log при запуске без терминала, иначе журнал идёт в stderr


def log_json(**fields):
    """Основной лог: одна JSON-строка в журнал, ts добавляется автоматически"""
    payload = {"ts": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", **fields}
    with _LOG_LOCK:
        print(json.dumps(payload, ensure_ascii=False), file=_JOURNAL or sys.stderr)


def load_prompt_from_file(file_path: str, default_prompt: str) -> str:
    """Загружает текст промпта из файла"""
    try:
        if os.path.exists(file_path):
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read().strip()
        else:
            log(f"⚠️  Файл с промптом не найден: {file_path}")
    except Exception as e:
        log(f"❌ Ошибка загрузки промпта из файла: {e}")
    return default_prompt


class MonitorManager:
    """Управление состоянием мониторов и относительным позиционированием окна"""

    def __init__(self, config: Optional[AppConfig] = None):
        self.config = config
        self.display = None
        self.monitors_available = True
        self.on_stable_change = None

        # Состояние ретраев для "не готовых" мониторов
        self.retry_id = None
        self.retry_count = 0

    def get_monitor_at_cursor(self) -> Optional[Gdk.Monitor]:
        """Возвращает монитор, на котором находится курсор мыши, или первый доступный"""
        if not self.display:
            self.display = Gdk.Display.get_default()

        if not self.display:
            log("⚠️  Не удалось получить display")
            return None

        try:
            # Получаем устройство указателя
            seat = self.display.get_default_seat()
            if not seat:
                log("⚠️  Не удалось получить seat, используем первый монитор")
                return self.get_first_monitor()

            pointer = seat.get_pointer()
            if not pointer:
                log("⚠️  Не удалось получить pointer, используем первый монитор")
                return self.get_first_monitor()

            # Получаем позицию курсора
            screen, x, y = pointer.get_position()

            # Находим монитор по координатам курсора
            monitor = self.display.get_monitor_at_point(int(x), int(y))

            if monitor:
                log(f"📺 Монитор с курсором: {self.get_monitor_identifier(monitor)}")
                return monitor
            else:
                # Курсор не на мониторе (может быть между мониторами или монитор только включился)
                log("⚠️  Курсор не на мониторе, используем первый доступный монитор")
                return self.get_first_monitor()
        except Exception as e:
            log(
                f"⚠️  Ошибка определения монитора по курсору: {e}, используем первый монитор"
            )
            return self.get_first_monitor()

    def get_first_monitor(self) -> Optional[Gdk.Monitor]:
        """Возвращает первый доступный монитор"""
        if not self.display:
            self.display = Gdk.Display.get_default()

        if not self.display:
            log("⚠️  Display не доступен в get_first_monitor")
            return None

        n_monitors = self.display.get_n_monitors()
        log(f"🔍 get_first_monitor: найдено {n_monitors} мониторов")

        if n_monitors > 0:
            monitor = self.display.get_monitor(0)
            if monitor:
                model = self.get_monitor_identifier(monitor)
                log(f"📺 Используется первый монитор: {model}")
                return monitor
            else:
                log("⚠️  Монитор с индексом 0 вернул None")
        else:
            log("⚠️  Нет доступных мониторов")

        return None

    def get_monitor_identifier(self, monitor: Gdk.Monitor) -> Optional[str]:
        """
        Получает идентификатор монитора.
        Возвращает None, если монитор еще не инициализирован (0x0 geometry и нет модели).
        """
        if not monitor:
            return None

        # 1. Проверяем геометрию - если 0x0, то монитор скорее всего не готов
        try:
            geom = monitor.get_geometry()
            if geom.width <= 1 or geom.height <= 1:
                # Если размеры почти нулевые, проверяем модель. Если и её нет - монитор не готов.
                if not hasattr(monitor, "get_model") or not monitor.get_model():
                    log(
                        f"⚠️  Монитор имеет нулевую геометрию и нет модели - он не готов"
                    )
                    return None
        except Exception:
            pass

        # 2. Пробуем get_model()
        try:
            if hasattr(monitor, "get_model"):
                model = monitor.get_model()
                if model:
                    return model
        except Exception:
            pass

        # 3. Пробуем manufacturer + connector
        try:
            manufacturer = None
            if hasattr(monitor, "get_manufacturer"):
                manufacturer = monitor.get_manufacturer()

            connector = None
            if hasattr(monitor, "get_connector"):
                connector = monitor.get_connector()

            if manufacturer and connector:
                return f"{manufacturer}_{connector}"
            elif connector:
                return connector
            elif manufacturer:
                return manufacturer
        except Exception:
            pass

        # 4. Fallback на геометрию
        try:
            geom = monitor.get_geometry()
            # Если дошли сюда с 0x0, все методы выше не сработали.
            if geom.width <= 1 or geom.height <= 1:
                return None
            return f"Monitor_{geom.width}x{geom.height}_{geom.x}x{geom.y}"
        except Exception as e:
            log(f"⚠️  Ошибка получения идентификатора монитора: {e}")
            return None

    def get_monitor_by_name(self, monitor_name: str) -> Optional[Gdk.Monitor]:
        """Находит монитор по его имени/модели"""
        if not self.display:
            self.display = Gdk.Display.get_default()

        if not self.display:
            return None

        n_monitors = self.display.get_n_monitors()
        for i in range(n_monitors):
            monitor = self.display.get_monitor(i)
            if monitor and self.get_monitor_identifier(monitor) == monitor_name:
                return monitor

        return None

    def get_monitor_geometry(self, monitor: Gdk.Monitor) -> dict:
        """Возвращает геометрию монитора (ширина, высота, позиция)"""
        geometry = monitor.get_geometry()
        return {
            "x": geometry.x,
            "y": geometry.y,
            "width": geometry.width,
            "height": geometry.height,
        }

    def calculate_relative_position(
        self,
        margin_right: int,
        margin_top: int,
        window_width: int,
        window_height: int,
        monitor: Gdk.Monitor,
    ) -> tuple[float, float]:
        """
        Вычисляет относительную позицию центра окна (в процентах) от размера монитора

        Args:
            margin_right, margin_top: Абсолютные отступы от правого/верхнего края (GtkLayerShell margins)
            window_width, window_height: Размеры окна в пикселях
            monitor: Монитор для расчета

        Returns:
            (rel_center_x, rel_center_y): Относительные координаты центра окна от 0.0 до 1.0
        """
        geometry = self.get_monitor_geometry(monitor)
        monitor_width = geometry["width"]
        monitor_height = geometry["height"]

        # Вычисляем абсолютную позицию центра окна
        # margin_right - это расстояние от правого края монитора до правого края окна
        # Следовательно, правый край окна находится на (monitor_width - margin_right)
        # А центр окна на (monitor_width - margin_right - window_width / 2)
        center_x_abs = monitor_width - margin_right - window_width / 2.0

        # margin_top - это расстояние от верхнего края монитора до верхнего края окна
        # Центр окна на (margin_top + window_height / 2)
        center_y_abs = margin_top + window_height / 2.0

        # Преобразуем в относительные координаты (0.0 - 1.0)
        rel_center_x = center_x_abs / monitor_width if monitor_width > 0 else 0.5
        rel_center_y = center_y_abs / monitor_height if monitor_height > 0 else 0.5

        # Ограничиваем значения диапазоном [0.0, 1.0]
        rel_center_x = max(0.0, min(1.0, rel_center_x))
        rel_center_y = max(0.0, min(1.0, rel_center_y))

        log(
            f"🧮 Относительная позиция центра: ({rel_center_x:.3f}, {rel_center_y:.3f})"
        )

        return (rel_center_x, rel_center_y)

    def calculate_absolute_position(
        self,
        rel_center_x: float,
        rel_center_y: float,
        window_width: int,
        window_height: int,
        monitor: Gdk.Monitor,
    ) -> tuple[int, int]:
        """
        Вычисляет абсолютную позицию (margins) из относительной позиции центра окна

        Args:
            rel_center_x, rel_center_y: Относительные координаты центра окна (0.0-1.0)
            window_width, window_height: Размеры окна в пикселях
            monitor: Монитор для расчета

        Returns:
            (margin_right, margin_top): Абсолютные отступы для GtkLayerShell (TOP + RIGHT anchors)
        """
        geometry = self.get_monitor_geometry(monitor)
        monitor_width = geometry["width"]
        monitor_height = geometry["height"]

        # Вычисляем абсолютную позицию центра окна
        center_x_abs = rel_center_x * monitor_width
        center_y_abs = rel_center_y * monitor_height

        # Вычисляем позицию правого верхнего угла окна
        # Правый край окна: center_x + window_width / 2
        # margin_right = monitor_width - (center_x + window_width / 2)
        margin_right = monitor_width - (center_x_abs + window_width / 2.0)

        # Верхний край окна: center_y - window_height / 2
        # margin_top = center_y - window_height / 2
        margin_top = center_y_abs - window_height / 2.0

        # Ограничиваем значения, чтобы окно не выходило за пределы монитора
        margin_right = max(0, min(monitor_width - window_width, margin_right))
        margin_top = max(0, min(monitor_height - window_height, margin_top))

        return (int(margin_right), int(margin_top))

    def start_monitoring(self, display: Gdk.Display, on_stable_change: Callable):
        """
        Запускает мониторинг изменений дисплеев.
        Колбэк on_stable_change будет вызван только когда монитор определен и готов.
        """
        self.display = display
        self.on_stable_change = on_stable_change

        # Подписываемся на изменения конфигурации мониторов
        display.connect("monitor-added", self._handle_monitor_event)
        display.connect("monitor-removed", self._handle_monitor_event)

        log("👀 Мониторинг дисплеев запущен")

    def _handle_monitor_event(self, display, monitor=None):
        """Внутренний обработчик событий монитора с логикой ретраев"""
        log("📺 Обнаружено изменение конфигурации мониторов (MonitorManager)")

        # Отменяем текущий ретрай если есть
        if self.retry_id:
            GLib.source_remove(self.retry_id)
            self.retry_id = None

        if not self.check_monitors_available():
            log("⚠️  Все мониторы отключены")
            if self.on_stable_change:
                self.on_stable_change(None)
            self.retry_count = 0
            return

        # Пытаемся найти активный монитор
        active_monitor = self.find_active_monitor()

        if active_monitor:
            monitor_name = self.get_monitor_identifier(active_monitor)
            if monitor_name:
                log(f"✅ Монитор готов: {monitor_name}")
                self.retry_count = 0
                if self.on_stable_change:
                    self.on_stable_change(active_monitor)
                return

        # Если мониторы есть, но не готовы - планируем ретрай
        self._schedule_retry(display, monitor)

    def _schedule_retry(self, display, monitor):
        """Планирует повторную проверку мониторов"""
        if self.retry_count < 15:  # 15 * 200ms = 3 сек
            self.retry_count += 1
            log(
                f"⏳ Мониторы не готовы. Повтор через 200мс (попытка {self.retry_count})"
            )
            self.retry_id = GLib.timeout_add(
                200, lambda: (self._handle_monitor_event(display, monitor), False)[1]
            )
        else:
            log("⚠️  Не удалось найти готовый монитор после всех попыток")
            self.retry_count = 0
            # Если так и не нашли ничего за 3 секунды, уведомляем о потере
            if self.on_stable_change:
                self.on_stable_change(None)

    def find_active_monitor(self) -> Optional[Gdk.Monitor]:
        """
        Стратегия поиска лучшего монитора для размещения окна:
        1. Пробуем монитор с курсором
        2. Пробуем последний использованный монитор (если config доступен)
        3. Берем первый попавшийся
        """
        try:
            # 1. По курсору
            monitor = self.get_monitor_at_cursor()
            if monitor:
                name = self.get_monitor_identifier(monitor)
                if name:
                    return monitor

            # 2. По конфигу (последний известный)
            if self.config:
                last_name = self.config.window.get_last_monitor()
                if last_name:
                    monitor = self.get_monitor_by_name(last_name)
                    if monitor and self.get_monitor_identifier(monitor):
                        return monitor

            # 3. Fallback: Первый попавшийся
            return self.get_first_monitor()
        except Exception as e:
            log(f"❌ Ошибка при поиске монитора: {e}")
            return None

    def check_monitors_available(self) -> bool:
        """Проверяет наличие активных мониторов"""
        if not self.display:
            self.display = Gdk.Display.get_default()

        if not self.display:
            self.monitors_available = False
            return False

        n_monitors = self.display.get_n_monitors()
        self.monitors_available = n_monitors > 0

        log(f"📺 Доступно мониторов: {n_monitors}")

        return self.monitors_available


# ============================================================================
# ПРОТОКОЛЫ (АБСТРАКЦИИ)
# ============================================================================


class ClipboardProtocol(Protocol):
    """Протокол для сервиса работы с буфером обмена"""

    def copy_standard(self, text: str) -> bool:
        """Копирует текст в стандартный буфер обмена (Ctrl+V)"""
        ...

    def copy_primary(self, text: str) -> bool:
        """Копирует текст в primary selection (средняя кнопка мыши)"""
        ...


class PasteProtocol(Protocol):
    """Протокол для сервиса вставки текста"""

    def paste(self) -> bool:
        """Эмулирует вставку текста в зависимости от настройки"""
        ...


class WindowDetectorProtocol(Protocol):
    """Протокол для сервиса определения активного окна"""

    def get_active_app_id(self) -> Optional[str]:
        """Возвращает ID активного приложения или None при ошибке"""
        ...


class SpeechProtocol(Protocol):
    """Протокол для сервиса записи и распознавания речи"""

    @property
    def is_recording(self) -> bool:
        """Возвращает True, если идёт запись"""
        ...

    def start(self) -> bool:
        """Начинает запись аудио"""
        ...

    def stop(self) -> None:
        """Останавливает запись БЕЗ распознавания"""
        ...

    def stop_and_recognize(self) -> Optional[str]:
        """Останавливает запись и распознаёт речь"""
        ...


class PostProcessingProtocol(Protocol):
    """Протокол для сервиса пост-обработки текста"""

    def process(self, text: str) -> str:
        """Обрабатывает текст с помощью LLM"""
        ...


class VadProtocol(Protocol):
    """Протокол для VAD бэкенда (определение речевых сегментов)"""

    def detect(self, audio_int16: np.ndarray, sample_rate: int) -> list[tuple[int, int]]:
        """Return list of (start_sample, end_sample) speech segments."""
        ...


# ============================================================================
# КОНФИГУРАЦИЯ И КОНСТАНТЫ
# ============================================================================


def get_env_bool(name: str, default: bool) -> bool:
    """Получает булево значение из переменной окружения"""
    val = os.environ.get(name)
    if val is None:
        return default
    return val.lower() in ("true", "1", "yes", "on")


def get_env_int(name: str, default: int) -> int:
    """Получает целое число из переменной окружения"""
    try:
        return int(os.environ.get(name, default))
    except (ValueError, TypeError):
        return default


def get_env_float(name: str, default: float) -> float:
    """Получает число с плавающей точкой из переменной окружения"""
    try:
        return float(os.environ.get(name, default))
    except (ValueError, TypeError):
        return default


def get_env_list(name: str) -> list[str]:
    """Получает список строк из переменной окружения, разделённых запятыми"""
    value = os.environ.get(name)
    if value is None:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def load_word_replacements(path: str) -> list:
    """Загружает словарь замен из JSON и компилирует в список (regex, замена).

    Формат файла:
        { "правильное_слово": ["вариант1", "вариант2", ...] }

    Поиск case-insensitive с границами слов (\\b). Если файла нет — пустой список.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return []
    except Exception as e:
        log(f"⚠️  Не удалось загрузить словарь замен из {path}: {e}")
        return []
    if not isinstance(data, dict):
        log(f"⚠️  Словарь замен {path} должен быть JSON-объектом")
        return []
    return compile_word_replacements(data)


def compile_word_replacements(data: dict) -> list:
    """Компилирует dict {канон: [варианты]} в список (regex, замена)."""
    rules = []
    for canonical, variants in data.items():
        if not isinstance(canonical, str) or not isinstance(variants, list):
            continue
        for variant in variants:
            if not isinstance(variant, str) or not variant.strip():
                continue
            # \b на краю варианта ставим только когда край — словесный символ.
            # Хвостовая \b после небуквенного знака (?, точка, запятая) требует букву
            # сразу за ним, которой в ASR-выводе нет (после знака идёт пробел или
            # конец строки) — такой паттерн стал бы мёртвым и никогда не совпал.
            left = r"\b" if re.match(r"\w", variant[0]) else ""
            right = r"\b" if re.match(r"\w", variant[-1]) else ""
            pattern = re.compile(left + re.escape(variant) + right, re.IGNORECASE)
            rules.append((pattern, canonical))
    return rules


def apply_word_replacements(text: str, rules: list) -> str:
    """Применяет правила замены к тексту. No-op если правил или текста нет."""
    if not text or not rules:
        return text
    for pattern, replacement in rules:
        text = pattern.sub(replacement, text)
    return text


class AudioConfig:
    """Настройки для аудио записи и распознавания"""

    SAMPLE_RATE = get_env_int("FSTT_WAV_SAMPLE_RATE", 16000)
    CHANNELS = get_env_int("FSTT_WAV_CHANNELS", 1)
    DTYPE = "int16"
    SAMPLE_WIDTH = 2
    MODEL_NAME = os.environ.get("FSTT_ONNX_ASR_MODEL", "gigaam-v3-e2e-rnnt")
    MODEL_NAMES = get_env_list("FSTT_ONNX_ASR_MODELS")
    ALT_ASR_MODEL = os.environ.get(
        "FSTT_ONNX_ASR_MODEL_ALT", "tristanripke/cohere-transcribe-onnx-int8"
    )
    ALT_ASR_MAX_NEW_TOKENS = get_env_int("FSTT_ONNX_ASR_MODEL_ALT_MAX_NEW_TOKENS", 256)
    WAV_FILE = "recording.wav"


class UIConfig:
    """Настройки для пользовательского интерфейса"""

    DEFAULT_WINDOW_X = 20
    DEFAULT_WINDOW_Y = 20
    ICON_RECORD = "●"
    ICON_STOP = "■"
    ICON_PROCESSING = "⋯"
    ICON_CLOSE = "✕"
    ICON_RESTART = "↻"
    ICON_ALT_MODEL_ON = "EN"  # Cohere (English model)
    ICON_ALT_MODEL_OFF = "RU"  # Gigaam (Russian model)
    BOX_SPACING = 5
    BOX_MARGIN = 10
    MOUSE_BUTTON_LEFT = 1

    CSS_STYLES = b"""
window {
    background-color: rgba(0, 0, 0, 0.1);
    border-radius: 10px;
}
button {
    background-color: rgba(0, 0, 0, 0.3);
    color: rgba(255, 255, 255, 0.5);
    border-radius: 5px;
    border: none;
    font-size: 20px;
    padding: 5px 0px;
    min-width: 35px;
}
button:hover {
    background-color: rgba(60, 60, 60, 0.3);
}
button:disabled {
    background-color: rgba(0, 0, 0, 0.3);
    color: rgba(120, 120, 120, 0.5);
}
.record-button label {
    margin-top: -2px;
    margin-bottom: 2px;
}
.restart-button label {
    margin-top: 1px;
    margin-bottom: -1px;
}
.close-button label {
    margin-top: 0px;
    margin-bottom: 0px;
}
.autopaste-button label {
    margin-top: 0px;
    margin-bottom: 0px;
}
"""


class AppSettings:
    """Настройки поведения приложения"""

    APP_ID = "com.example.voice_recognition"
    COPY_METHOD = os.environ.get(
        "FSTT_CLIPBOARD_COPY_METHOD", "clipboard"
    )  # Варианты: "primary", "clipboard"
    AUTO_PASTE = get_env_bool("FSTT_CLIPBOARD_PASTE_ENABLED", True)
    LLM_ENABLED = get_env_bool("FSTT_LLM_ENABLED", True)
    LLM_PROMPT_FILE = os.environ.get(
        "FSTT_LLM_PROMPT_FILE", os.path.join(_APP_DIR, "prompt.md")
    )
    LLM_TEMPERATURE = get_env_float("FSTT_LLM_TEMPERATURE", 1.0)
    LLM_MAX_RETRIES = get_env_int("FSTT_LLM_MAX_RETRIES", 2)
    LLM_TIMEOUT_SEC = get_env_int("FSTT_LLM_TIMEOUT_SEC", 60)
    SMART_TEXT_PROCESSING = get_env_bool(
        "FSTT_POSTPROCESSING_ENABLED", False
    )  # Включает умную обработку текста (короткие/длинные фразы)
    SMART_TEXT_SHORT_PHRASE = get_env_int(
        "FSTT_POSTPROCESSING_WORD_THRESHOLD", 3
    )  # Максимальное количество слов для постобработки обработки коротких фраз

    # Настройки OpenAI из переменных окружения
    OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
    OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

    # Таймауты и задержки
    PASTE_DELAY_MS = get_env_int("FSTT_CLIPBOARD_PASTE_DELAY_MS", 200)
    RESTART_DELAY_SEC = get_env_float("FSTT_RECORD_RESTART_DELAY_SEC", 0.1)

    # Streaming ASR feature flag
    STREAMING_ENABLED = get_env_bool("FSTT_STREAMING_ENABLED", False)

    # VAD segmentation parameters
    VAD_END_SILENCE_MS = get_env_int("FSTT_VAD_END_SILENCE_MS", 1200)
    VAD_MIN_SEGMENT_S = get_env_float("FSTT_VAD_MIN_SEGMENT_S", 10.0)
    VAD_SOFT_MAX_SEGMENT_S = get_env_float("FSTT_VAD_SOFT_MAX_SEGMENT_S", 30.0)
    VAD_HARD_MAX_SEGMENT_S = get_env_float("FSTT_VAD_HARD_MAX_SEGMENT_S", 60.0)
    VAD_START_THRESHOLD = get_env_float("FSTT_VAD_START_THRESHOLD", 0.55)
    VAD_NEG_THRESHOLD = get_env_float("FSTT_VAD_NEG_THRESHOLD", 0.40)
    VAD_SPEECH_PAD_MS = get_env_int("FSTT_VAD_SPEECH_PAD_MS", 200)
    VAD_ENERGY_RMS_THRESHOLD = get_env_float("FSTT_VAD_ENERGY_RMS_THRESHOLD", 0.006)

    # Streaming session storage (Phase 2)
    RECORDINGS_DIR = os.environ.get(
        "FSTT_RECORDINGS_DIR", os.path.join(_APP_DIR, "recordings")
    )
    RECORDINGS_KEEP_LAST = get_env_int("FSTT_RECORDINGS_KEEP_LAST", 10)
    ASR_MAX_ATTEMPTS = get_env_int("FSTT_ASR_MAX_ATTEMPTS", 2)
    ASR_RETRY_REINIT_MODEL = get_env_bool("FSTT_ASR_RETRY_REINIT_MODEL", False)
    DEDUP_WINDOW_WORDS = get_env_int("FSTT_DEDUP_WINDOW_WORDS", 15)

    # Словарь замен для коррекции распознавания
    REPLACEMENTS_FILE = os.environ.get(
        "FSTT_REPLACEMENTS_FILE", os.path.join(_APP_DIR, "configs/word_replacements.json")
    )
    # Период тихой проверки файла словаря на изменения (сек)
    REPLACEMENTS_RELOAD_SEC = get_env_int("FSTT_REPLACEMENTS_RELOAD_SEC", 60)


class PasteRulesConfig:
    """Настройки правил вставки текста для разных приложений"""

    def __init__(self):
        """Инициализирует конфиг правил вставки из переменных окружения"""
        self.default_method = os.environ.get("FSTT_PASTE_DEFAULT_METHOD", "ctrl_v")

        # Парсим comma-separated list для terminal apps
        terminal_apps_str = os.environ.get("FSTT_PASTE_TERMINAL_APPS", "")
        self.terminal_apps = [
            app.strip().lower() for app in terminal_apps_str.split(",") if app.strip()
        ]

        # Парсим comma-separated list для shift_insert apps
        shift_insert_apps_str = os.environ.get("FSTT_PASTE_SHIFT_INSERT_APPS", "")
        self.shift_insert_apps = [
            app.strip().lower()
            for app in shift_insert_apps_str.split(",")
            if app.strip()
        ]

        # Логирование конфигурации
        log(f"📋 PasteRulesConfig: Метод по умолчанию = '{self.default_method}'")
        log(f"📋 PasteRulesConfig: Терминалы = {self.terminal_apps}")
        if self.shift_insert_apps:
            log(
                f"📋 PasteRulesConfig: Shift+Insert приложения = {self.shift_insert_apps}"
            )

    def get_paste_method(self, app_id: str) -> str:
        """
        Определяет метод вставки для указанного приложения

        Args:
            app_id: Идентификатор приложения (case-insensitive)

        Returns:
            Метод вставки: 'ctrl_v', 'ctrl_shift_v', или 'shift_insert'
        """
        app_id_lower = app_id.lower()
        log(
            f"🎯 PasteRulesConfig: Определяем метод для app_id='{app_id}' (normalized: '{app_id_lower}')"
        )

        # Проверяем терминальные приложения (priority 1)
        if app_id_lower in self.terminal_apps:
            log(
                f"✅ PasteRulesConfig: '{app_id}' найден в терминалах → метод 'ctrl_shift_v'"
            )
            return "ctrl_shift_v"

        # Проверяем приложения с shift_insert (priority 2)
        if app_id_lower in self.shift_insert_apps:
            log(
                f"✅ PasteRulesConfig: '{app_id}' найден в shift_insert → метод 'shift_insert'"
            )
            return "shift_insert"

        # Возвращаем метод по умолчанию
        log(
            f"ℹ️  PasteRulesConfig: '{app_id}' не найден в списках → метод по умолчанию '{self.default_method}'"
        )
        return self.default_method


class WindowPositionPersistence:
    """Управление сохранением и загрузкой позиции окна для каждого монитора отдельно"""

    CONFIG_FILE = os.path.expanduser("~/.config/voice-recognition-window.json")
    DEFAULT_CENTER_X = 0.5  # Центр по горизонтали
    DEFAULT_CENTER_Y = 0.1  # 10% от верха

    @classmethod
    def load_position(cls, monitor_name: str) -> tuple[float, float]:
        """
        Загружает сохранённую относительную позицию центра окна для указанного монитора

        Args:
            monitor_name: Имя/модель монитора

        Returns:
            (center_x, center_y): Относительные координаты центра окна (0.0-1.0)
        """
        try:
            if os.path.exists(cls.CONFIG_FILE):
                with open(cls.CONFIG_FILE, "r") as f:
                    config = json.load(f)
                    monitors = config.get("monitors", {})
                    monitor_config = monitors.get(monitor_name, {})

                    center_x = monitor_config.get("center_x", cls.DEFAULT_CENTER_X)
                    center_y = monitor_config.get("center_y", cls.DEFAULT_CENTER_Y)

                    log(
                        f"📂 Загружена позиция для монитора {monitor_name}: center=({center_x:.3f}, {center_y:.3f})"
                    )
                    return (center_x, center_y)
        except Exception as e:
            log(f"⚠️  Ошибка загрузки конфига: {e}")

        log(f"📂 Используется дефолтная позиция для монитора {monitor_name}")
        return (cls.DEFAULT_CENTER_X, cls.DEFAULT_CENTER_Y)

    @classmethod
    def save_position(cls, monitor_name: str, center_x: float, center_y: float) -> None:
        """
        Сохраняет относительную позицию центра окна для указанного монитора

        Args:
            monitor_name: Имя/модель монитора
            center_x, center_y: Относительные координаты центра окна (0.0-1.0)
        """
        try:
            config_dir = os.path.dirname(cls.CONFIG_FILE)
            if config_dir and not os.path.exists(config_dir):
                os.makedirs(config_dir)

            # Загружаем существующий конфиг
            config = {}
            if os.path.exists(cls.CONFIG_FILE):
                with open(cls.CONFIG_FILE, "r") as f:
                    config = json.load(f)

            # Обновляем позицию для монитора
            if "monitors" not in config:
                config["monitors"] = {}

            config["monitors"][monitor_name] = {
                "center_x": center_x,
                "center_y": center_y,
            }

            # Сохраняем
            with open(cls.CONFIG_FILE, "w") as f:
                json.dump(config, f, indent=2)

            log(
                f"💾 Сохранена позиция для монитора {monitor_name}: center=({center_x:.3f}, {center_y:.3f})"
            )
        except Exception as e:
            log(f"⚠️  Ошибка сохранения конфига: {e}")

    @classmethod
    def get_last_monitor(cls) -> Optional[str]:
        """Возвращает имя последнего активного монитора"""
        try:
            if os.path.exists(cls.CONFIG_FILE):
                with open(cls.CONFIG_FILE, "r") as f:
                    config = json.load(f)
                    last_monitor = config.get("last_monitor")
                    if last_monitor:
                        log(f"📂 Последний монитор: {last_monitor}")
                    return last_monitor
        except Exception as e:
            log(f"⚠️  Ошибка загрузки конфига: {e}")

        return None

    @classmethod
    def save_last_monitor(cls, monitor_name: str) -> None:
        """Сохраняет имя последнего активного монитора"""
        try:
            config_dir = os.path.dirname(cls.CONFIG_FILE)
            if config_dir and not os.path.exists(config_dir):
                os.makedirs(config_dir)

            # Загружаем существующий конфиг
            config = {}
            if os.path.exists(cls.CONFIG_FILE):
                with open(cls.CONFIG_FILE, "r") as f:
                    config = json.load(f)

            config["last_monitor"] = monitor_name

            # Сохраняем
            with open(cls.CONFIG_FILE, "w") as f:
                json.dump(config, f, indent=2)

            log(f"💾 Сохранён последний монитор: {monitor_name}")
        except Exception as e:
            log(f"⚠️  Ошибка сохранения конфига: {e}")

    @classmethod
    def load(cls) -> tuple[int, int]:
        """
        Устаревший метод для обратной совместимости
        Возвращает дефолтные значения
        """
        return (int(UIConfig.DEFAULT_WINDOW_X), int(UIConfig.DEFAULT_WINDOW_Y))


class AppConfig:
    """
    Объединённая конфигурация приложения.

    Предоставляет единую точку доступа ко всем настройкам через ссылки на под-конфиги.

    Использование:
        config = AppConfig()
        config.audio.SAMPLE_RATE  # Аудио настройки
        config.ui.ICON_RECORD     # UI настройки
        config.settings.AUTO_PASTE # Настройки поведения
        config.window.load()      # Работа с позицией окна
    """

    # Ссылки на под-конфиги
    audio = AudioConfig
    ui = UIConfig
    settings = AppSettings
    window = WindowPositionPersistence


# ============================================================================
# VAD BACKENDS
# ============================================================================


@dataclass
class VadConfig:
    """Configuration for VAD backends, populated from AppSettings."""

    end_silence_ms: int = 1200
    min_segment_s: float = 10.0
    soft_max_segment_s: float = 30.0
    hard_max_segment_s: float = 60.0
    start_threshold: float = 0.55
    neg_threshold: float = 0.40
    speech_pad_ms: int = 200
    energy_rms_threshold: float = 0.006


def _silero_model_available() -> bool:
    """Check if silero-vad model.onnx is present in HF cache (no network call)."""
    cache_base = pathlib.Path(
        "~/.cache/huggingface/hub/models--onnx-community--silero-vad"
    ).expanduser()
    if not cache_base.exists():
        return False
    return any(cache_base.rglob("model.onnx"))


class SileroVadBackend:
    """VAD backend using onnx_asr Silero model. Primary backend."""

    def __init__(self, vad_config: VadConfig):
        self._vad = onnx_asr.load_vad("silero")
        self._config = vad_config

    def detect(self, audio_int16: np.ndarray, sample_rate: int) -> list[tuple[int, int]]:
        """Detect speech segments in int16 audio. Returns list of (start_sample, end_sample)."""
        audio_f32 = audio_int16.astype(np.float32) / 32768.0
        waveforms = audio_f32.reshape(1, -1)
        waveforms_len = np.array([audio_f32.shape[0]], dtype=np.int64)
        segments_iter = next(
            self._vad.segment_batch(
                waveforms,
                waveforms_len,
                sample_rate,
                threshold=float(self._config.start_threshold),
                neg_threshold=float(self._config.neg_threshold),
                min_speech_duration_ms=float(self._config.min_segment_s * 1000),
                min_silence_duration_ms=float(self._config.end_silence_ms),
                max_speech_duration_s=float(self._config.hard_max_segment_s),
                speech_pad_ms=float(self._config.speech_pad_ms),
            )
        )
        return list(segments_iter)


class EnergyVadBackend:
    """Pure-numpy energy VAD. Fallback when Silero model absent on disk."""

    def __init__(self, vad_config: VadConfig):
        self._threshold = vad_config.energy_rms_threshold
        self._frame_ms = 20
        self._noise_floor: Optional[float] = None

    def calibrate_noise(self, audio_int16: np.ndarray, sample_rate: int) -> None:
        """Calibrate noise floor from initial audio (first ~300ms)."""
        samples_300ms = int(sample_rate * 0.3)
        noise_chunk = audio_int16[:samples_300ms].astype(np.float32) / 32768.0
        if len(noise_chunk) == 0:
            return
        frame_samples = int(sample_rate * self._frame_ms / 1000)
        frames = np.array_split(noise_chunk, max(1, len(noise_chunk) // frame_samples))
        rms_values = sorted([np.sqrt(np.mean(f**2)) for f in frames if len(f) > 0])
        if rms_values:
            # P90 RMS * 3.0 multiplier
            p90_idx = int(len(rms_values) * 0.9)
            self._noise_floor = rms_values[min(p90_idx, len(rms_values) - 1)] * 3.0
            self._threshold = max(self._threshold, self._noise_floor)

    def detect(self, audio_int16: np.ndarray, sample_rate: int) -> list[tuple[int, int]]:
        """Detect speech segments using energy RMS. Returns list of (start_sample, end_sample)."""
        audio_f32 = audio_int16.astype(np.float32) / 32768.0
        frame_samples = int(sample_rate * self._frame_ms / 1000)
        frames = np.array_split(audio_f32, max(1, len(audio_f32) // frame_samples))
        rms_values = [np.sqrt(np.mean(f**2)) for f in frames if len(f) > 0]

        segments = []
        in_speech = False
        start = 0
        for i, rms in enumerate(rms_values):
            sample_pos = i * frame_samples
            if not in_speech and rms > self._threshold:
                in_speech = True
                start = sample_pos
            elif in_speech and rms <= self._threshold:
                in_speech = False
                segments.append((start, sample_pos))
        if in_speech:
            segments.append((start, len(audio_f32)))
        return segments


def create_vad_backend(vad_config: VadConfig) -> VadProtocol:
    """Create VAD backend: Silero if model on disk, energy fallback otherwise."""
    if _silero_model_available():
        log("Silero VAD model found, using Silero VAD")
        return SileroVadBackend(vad_config)
    else:
        log("Silero VAD unavailable, using energy VAD")
        return EnergyVadBackend(vad_config)


class ResilientVadBackend:
    """
    Wraps a primary VAD (Silero) with runtime failure recovery.

    Startup behavior (per CONTEXT.md "Fallback trigger" locked decision):
    - If primary_available=True: construct SileroVadBackend directly (NO try/except).
      Load errors propagate as visible failures — they are NOT fallback triggers.
    - If primary_available=False (model file absent): use EnergyVadBackend.

    Runtime behavior (detect() failures):
    - On first detect() failure: permanently fall back to EnergyVadBackend.
      Silero reinit is NOT attempted in the callback thread because load_vad()
      may hang (network access to HuggingFace), which would block the
      sounddevice callback and cause audio loss.
    """

    def __init__(self, vad_config: VadConfig, primary_available: bool):
        self._config = vad_config
        self._primary_available = primary_available
        self._primary: Optional[SileroVadBackend] = None
        self._fallback: Optional[EnergyVadBackend] = None

        if primary_available:
            # NO try/except here — per CONTEXT.md locked decision:
            # "Other Silero errors (load failure, timeout) are NOT fallback
            # triggers at startup." If the model file is present but loading
            # fails, the user must see the error.
            self._primary = SileroVadBackend(vad_config)
            log("Silero VAD model loaded")
        else:
            self._fallback = EnergyVadBackend(vad_config)
            log("Silero VAD unavailable (model not found), using energy VAD")

    def detect(self, audio_int16: np.ndarray, sample_rate: int) -> list[tuple[int, int]]:
        if self._primary is not None:
            try:
                return self._primary.detect(audio_int16, sample_rate)
            except Exception as e:
                # Permanent fallback: don't retry Silero reinit in the callback
                # thread — load_vad() may hang on network access, blocking audio.
                log(f"Silero VAD inference failed: {e}, permanently switching to energy VAD")
                self._primary = None
                if self._fallback is None:
                    self._fallback = EnergyVadBackend(self._config)
                return self._fallback.detect(audio_int16, sample_rate)
        # Primary not available, use fallback
        if self._fallback is None:
            self._fallback = EnergyVadBackend(self._config)
        return self._fallback.detect(audio_int16, sample_rate)


# ============================================================================
# ENDPOINT DETECTOR (FSM SEGMENTATION)
# ============================================================================


class _DetectorState(Enum):
    WAITING_FOR_SPEECH = "waiting_for_speech"
    IN_SPEECH = "in_speech"
    TRAILING_SILENCE = "trailing_silence"


class EndpointDetector:
    """
    FSM-based audio endpoint detector. Consumes audio chunks, detects speech
    segments via VadProtocol, enforces min/max duration constraints.

    States: WAITING_FOR_SPEECH -> IN_SPEECH -> TRAILING_SILENCE -> ...

    The detector accumulates audio chunks in a buffer and periodically calls
    self._vad.detect() on the full buffer (every _VAD_INTERVAL_S seconds of
    new audio). Hard-max check runs on every chunk (cheap comparison).
    """

    # Silence threshold in ms when in soft-max micro-pause mode.
    # Lowered from default end_silence_ms to aggressively find short pauses.
    _SOFT_MAX_SILENCE_MS = 650

    # Minimum interval between VAD calls, in seconds of new audio.
    # Controls the tradeoff between latency and CPU usage.
    # 0 = run VAD on every feed_audio (for tests with MockVad).
    # Production: pass vad_interval_s=0.5 to run VAD ~2x/sec.
    _VAD_INTERVAL_S = 0.0

    # Minimum buffer size before first VAD call (avoids Silero "window shape" errors).
    # 0 = no minimum (for tests). Production: pass min_vad_buffer_s=1.0.
    _MIN_VAD_BUFFER_S = 0.0

    # Sliding window size for VAD calls, in seconds.
    # Only the last N seconds of audio are passed to VAD.detect().
    # This keeps each VAD call O(1) instead of O(buffer_size).
    # 0 = use full buffer (for tests). Production: pass vad_window_s=5.0.
    _VAD_WINDOW_S = 0.0

    def __init__(
        self,
        vad: VadProtocol,
        config: VadConfig,
        on_segment: Callable,  # (bytes, float, str, int) -> None
        sample_rate: int = 16000,
        vad_interval_s: Optional[float] = None,
        vad_window_s: Optional[float] = None,
        min_vad_buffer_s: Optional[float] = None,
    ):
        self._vad = vad
        self._config = config
        self._on_segment = on_segment
        self._sample_rate = sample_rate

        self._state = _DetectorState.WAITING_FOR_SPEECH
        self._audio_buffer: list[np.ndarray] = []  # accumulated int16 chunks
        self._total_samples: int = 0               # total samples in current segment buffer
        self._segment_index: int = 0
        self._silence_start_sample: int = 0
        self._in_soft_max_mode: bool = False
        self._prev_segment_tail: Optional[np.ndarray] = None  # for stop-flush merge
        self._prev_segment_duration_s: float = 0.0
        self._samples_since_last_vad: int = 0  # new audio since last VAD call

        interval = vad_interval_s if vad_interval_s is not None else self._VAD_INTERVAL_S
        window = vad_window_s if vad_window_s is not None else self._VAD_WINDOW_S
        min_buf = min_vad_buffer_s if min_vad_buffer_s is not None else self._MIN_VAD_BUFFER_S
        self._vad_interval_samples: int = int(interval * sample_rate)
        self._min_vad_buffer_samples: int = int(min_buf * sample_rate)
        self._vad_window_samples: int = int(window * sample_rate)  # 0 = full buffer

    @property
    def state(self) -> _DetectorState:
        return self._state

    def feed_audio(self, chunk_int16: np.ndarray) -> None:
        """Consume an audio chunk, periodically run VAD, drive FSM."""
        self._audio_buffer.append(chunk_int16)
        self._total_samples += len(chunk_int16)
        self._samples_since_last_vad += len(chunk_int16)

        accumulated_s = self._total_samples / self._sample_rate

        # Check hard max unconditionally — cheap comparison, no VAD needed
        if accumulated_s >= self._config.hard_max_segment_s:
            self._emit_segment("hard_max", keep_overlap=True)
            return

        # Throttle VAD calls: skip if not enough new audio since last call
        # or buffer too small for reliable VAD (avoids Silero "window shape" errors)
        if (self._total_samples < self._min_vad_buffer_samples
                or self._samples_since_last_vad < self._vad_interval_samples):
            return

        self._samples_since_last_vad = 0

        # Run VAD. If vad_window_samples > 0, use a sliding window (O(1) per call).
        # Otherwise use full buffer (for tests / short recordings).
        full_audio = np.concatenate(self._audio_buffer)
        if self._vad_window_samples > 0 and len(full_audio) > self._vad_window_samples:
            window_start = len(full_audio) - self._vad_window_samples
            window = full_audio[window_start:]
            raw_segments = self._vad.detect(window, self._sample_rate)
            segments = [(s + window_start, e + window_start) for s, e in raw_segments]
        else:
            segments = self._vad.detect(full_audio, self._sample_rate)

        # Determine if speech reaches the end of the window
        window_end = len(full_audio)
        speech_at_end = bool(segments) and segments[-1][1] >= window_end

        if self._state == _DetectorState.WAITING_FOR_SPEECH:
            if segments:
                self._state = _DetectorState.IN_SPEECH

        elif self._state == _DetectorState.IN_SPEECH:
            if speech_at_end:
                # Speech continues to end of buffer — check soft_max
                if (accumulated_s >= self._config.soft_max_segment_s
                        and not self._in_soft_max_mode):
                    self._in_soft_max_mode = True
                    log("EndpointDetector: soft_max reached, entering micro-pause mode")
            elif segments:
                # Last segment ends before buffer end → trailing silence
                self._silence_start_sample = segments[-1][1]
                self._state = _DetectorState.TRAILING_SILENCE
                self._check_trailing_silence()
            else:
                # No segments in window — silence
                self._silence_start_sample = window_start
                self._state = _DetectorState.TRAILING_SILENCE
                self._check_trailing_silence()

        elif self._state == _DetectorState.TRAILING_SILENCE:
            if speech_at_end:
                # Speech detected again up to end of buffer
                self._state = _DetectorState.IN_SPEECH
                # Re-check soft max now that we're back in speech
                if (accumulated_s >= self._config.soft_max_segment_s
                        and not self._in_soft_max_mode):
                    self._in_soft_max_mode = True
                    log("EndpointDetector: soft_max reached, entering micro-pause mode")
            elif segments:
                # Still trailing silence at end
                self._silence_start_sample = segments[-1][1]
                self._check_trailing_silence()
            else:
                # No segments — silence covers entire window
                self._silence_start_sample = window_start
                self._check_trailing_silence()

    def _check_trailing_silence(self) -> None:
        """Check if silence duration exceeds threshold and emit or merge accordingly."""
        silence_samples = self._total_samples - self._silence_start_sample
        silence_ms = silence_samples / self._sample_rate * 1000.0

        effective_threshold_ms = (
            self._SOFT_MAX_SILENCE_MS if self._in_soft_max_mode
            else self._config.end_silence_ms
        )

        if silence_ms >= effective_threshold_ms:
            segment_duration_s = self._total_samples / self._sample_rate
            if segment_duration_s >= self._config.min_segment_s:
                reason = "soft_max" if self._in_soft_max_mode else "silence"
                self._emit_segment(reason, keep_overlap=False)
            else:
                # Segment too short — merge into next (keep buffer, reset state)
                self._state = _DetectorState.WAITING_FOR_SPEECH
                self._in_soft_max_mode = False

    def _emit_segment(self, close_reason: str, keep_overlap: bool = False) -> None:
        """Concatenate buffer, emit callback, reset state. Optionally keep overlap tail."""
        if not self._audio_buffer:
            return

        audio = np.concatenate(self._audio_buffer)
        duration_s = len(audio) / self._sample_rate

        # Store tail for stop-flush merge
        overlap_samples = int(0.3 * self._sample_rate)
        self._prev_segment_tail = audio[-overlap_samples:] if len(audio) >= overlap_samples else audio.copy()
        self._prev_segment_duration_s = duration_s

        # Invoke callback
        self._on_segment(audio.tobytes(), duration_s, close_reason, self._segment_index)
        self._segment_index += 1

        # Reset buffer
        if keep_overlap and len(audio) >= overlap_samples:
            overlap = audio[-overlap_samples:]
            self._audio_buffer = [overlap]
            self._total_samples = len(overlap)
        else:
            self._audio_buffer = []
            self._total_samples = 0

        self._state = _DetectorState.WAITING_FOR_SPEECH
        self._in_soft_max_mode = False
        self._silence_start_sample = 0

    def flush_stop(self) -> None:
        """Flush remaining buffer on Stop. Implements stop-while-buffering merge logic."""
        if not self._audio_buffer or self._total_samples == 0:
            return

        buf_duration_s = self._total_samples / self._sample_rate

        if buf_duration_s >= self._config.min_segment_s:
            # Normal emit
            self._emit_segment("stop", keep_overlap=False)
        else:
            # Short buffer — attempt merge with previous segment
            if self._prev_segment_tail is not None:
                combined_s = self._prev_segment_duration_s + buf_duration_s
                if combined_s <= self._config.hard_max_segment_s:
                    # Merge: prepend previous tail to current buffer
                    current = np.concatenate(self._audio_buffer)
                    merged = np.concatenate([self._prev_segment_tail, current])
                    self._audio_buffer = [merged]
                    self._total_samples = len(merged)
                    self._emit_segment("stop", keep_overlap=False)
                else:
                    # Merge would exceed hard max — emit short buffer as-is
                    self._emit_segment("stop", keep_overlap=False)
            else:
                # No previous segment — emit as-is
                self._emit_segment("stop", keep_overlap=False)


# ============================================================================
# STREAMING SESSION
# ============================================================================


class StreamingSession:
    """Per-recording session paths and lifecycle.

    Holds the session id, the on-disk session directory, and helpers to
    derive segment WAV paths. Cleanup of old sessions is implemented as a
    static method so it can be invoked at recording start before any
    session instance exists for the new recording.
    """

    def __init__(self, recordings_dir: str, session_id: str):
        self.session_id = session_id
        self.session_dir = os.path.join(recordings_dir, session_id)
        self.jsonl_path = os.path.join(self.session_dir, "transcript.jsonl")
        self.final_path = os.path.join(self.session_dir, "final.txt")

    @staticmethod
    def make_session_id() -> str:
        """UTC timestamp + 4-char hex suffix, e.g. 20260507-143022-a3f7."""
        ts = datetime.datetime.now(datetime.UTC).strftime("%Y%m%d-%H%M%S")
        suffix = "%04x" % random.randint(0, 0xFFFF)
        return f"{ts}-{suffix}"

    def create_dirs(self) -> None:
        """Create the per-session directory; idempotent."""
        os.makedirs(self.session_dir, exist_ok=True)

    def seg_wav_path(self, index: int) -> str:
        """Path for segment WAV with zero-padded index (3 digits)."""
        return os.path.join(self.session_dir, f"seg-{index:03d}.wav")

    @staticmethod
    def cleanup_old_sessions(recordings_dir: str, keep_last: int) -> None:
        """Delete all but the keep_last most recently mtime-modified subdirs.

        Operates only on subdirectories (regular files are ignored). Errors
        on individual deletions are logged and do not stop the loop. A
        missing recordings_dir is treated as a no-op. The function never
        raises.
        """
        try:
            if not os.path.isdir(recordings_dir):
                return
            dirs = [d for d in os.scandir(recordings_dir) if d.is_dir()]
            dirs.sort(key=lambda d: d.stat().st_mtime)
            to_delete = dirs[:-keep_last] if keep_last > 0 else list(dirs)
            if keep_last > 0 and len(dirs) <= keep_last:
                to_delete = []
            for d in to_delete:
                try:
                    shutil.rmtree(d.path)
                    log(f"Cleaned up old session: {d.name}")
                except Exception as e:
                    log(f"Failed to delete {d.path}: {e}")
        except Exception as e:
            log(f"Session cleanup error: {e}")


class TranscriptAssembler:
    """Reads transcript.jsonl, sorts records by index, applies word-level
    boundary dedup between adjacent segment records, inserts visible
    markers for error records, returns space-joined final text.

    Dedup uses normalization (lowercase + trailing punctuation strip) for
    matching ONLY; the original tokens of segment N+1 are preserved in
    the output. Error records always break the dedup chain — adjacent
    pairs separated by an error are never deduped against each other.
    """

    def __init__(self, dedup_window_words: int = 15):
        self._window = dedup_window_words

    def assemble(self, jsonl_path: str) -> str:
        records = self._load_jsonl(jsonl_path)
        return self.assemble_records(records)

    def assemble_records(self, records: list[dict]) -> str:
        records.sort(key=lambda r: r["index"])
        parts: list[str] = []
        for i, rec in enumerate(records):
            if rec["type"] == "error":
                parts.append(self._error_marker(rec))
            else:
                text = rec["text"]
                if i > 0 and records[i - 1]["type"] == "segment":
                    text = self._dedup(records[i - 1]["text"], text)
                parts.append(text)
        return " ".join(parts)

    @staticmethod
    def _load_jsonl(path: str) -> list[dict]:
        records: list[dict] = []
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))
        except FileNotFoundError:
            pass
        return records

    @staticmethod
    def _error_marker(rec: dict) -> str:
        idx = rec["index"]
        dur = float(rec.get("duration_s", 0.0))
        return f"[!! сегмент {idx} не распознан, ~{dur:.0f}с утрачено]"

    def _dedup(self, prev_text: str, next_text: str) -> str:
        prev_words = prev_text.split()
        next_words = next_text.split()
        if not prev_words or not next_words:
            return next_text
        prev_tail = prev_words[-self._window:]
        next_head = next_words[:self._window]
        max_k = min(len(prev_tail), len(next_head))
        for k in range(max_k, 0, -1):
            if self._norm(prev_tail[-k:]) == self._norm(next_head[:k]):
                return " ".join(next_words[k:])
        return next_text

    @staticmethod
    def _norm(tokens: list[str]) -> list[str]:
        return [t.lower().rstrip(".,!?;:").strip() for t in tokens]


class StreamingAsrWorker:
    """Background ASR worker. Single thread, FIFO queue, atomic JSONL appends.

    Captures session_id at construction; consults is_session_active(sid)
    before every disk write so stale results from a previous recording
    cannot bleed into a newer session's files.
    """

    _SENTINEL = object()

    def __init__(
        self,
        model,
        session: "StreamingSession",
        sample_rate: int,
        max_attempts: int = 2,
        reinit_model_on_retry: bool = False,
        is_session_active: Optional[Callable[[str], bool]] = None,
        model_factory: Optional[Callable[[], object]] = None,
    ):
        self._model = model
        self._session = session
        self._session_id = session.session_id
        self._sample_rate = int(sample_rate)
        self._max_attempts = max(1, int(max_attempts))
        self._reinit_model = bool(reinit_model_on_retry)
        self._is_session_active = is_session_active or (lambda sid: True)
        self._model_factory = model_factory
        self._queue: "queue.Queue" = queue.Queue()
        self._thread = threading.Thread(
            target=self._run,
            name=f"StreamingAsrWorker-{self._session_id}",
            daemon=True,
        )
        self._thread.start()

    def enqueue(self, seg: SegmentReady) -> None:
        """Called from the audio callback thread; returns immediately."""
        self._queue.put(seg)

    def drain(self) -> None:
        """Block until every enqueued segment has been processed."""
        self._queue.join()

    def stop(self) -> None:
        """Send sentinel and wait for the worker thread to terminate."""
        self._queue.put(self._SENTINEL)
        self._thread.join()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is self._SENTINEL:
                    return
                self._process(item)
            except Exception as e:
                log(f"StreamingAsrWorker unexpected error: {e}")
            finally:
                self._queue.task_done()

    def _ensure_model(self):
        """Lazily load the model via factory on first use.

        Runs on the worker thread, so model loading does not block record-start.
        """
        if self._model is None and self._model_factory is not None:
            self._model = self._model_factory()
        return self._model

    def _process(self, seg: SegmentReady) -> None:
        wav_path = self._session.seg_wav_path(seg.segment_index)
        try:
            self._write_seg_wav(wav_path, seg.audio_data)
        except Exception as e:
            log(f"Worker WAV write failed for seg {seg.segment_index}: {e}")
            self._append_record(self._make_error_record(
                seg, attempts=0,
                exc_type=type(e).__name__, reason=str(e)))
            return

        try:
            self._ensure_model()
        except Exception as e:
            log(f"Worker model load failed for seg {seg.segment_index}: "
                f"{type(e).__name__}: {e}")
            self._append_record(self._make_error_record(
                seg, attempts=0,
                exc_type=type(e).__name__, reason=str(e)))
            return

        last_exc: Optional[BaseException] = None
        attempts = 0
        for attempt in range(1, self._max_attempts + 1):
            attempts = attempt
            try:
                text = self._model.recognize(wav_path)
                if text:
                    log(f"📝 Распознано (сегмент {seg.segment_index}): {text}")
                self._append_record(self._make_segment_record(
                    seg, text=text or "", attempts=attempts))
                return
            except Exception as e:
                last_exc = e
                log(
                    f"Worker ASR attempt {attempt}/{self._max_attempts} "
                    f"failed for seg {seg.segment_index}: "
                    f"{type(e).__name__}: {e}"
                )
                if (
                    attempt < self._max_attempts
                    and self._reinit_model
                    and self._model_factory is not None
                ):
                    try:
                        self._model = self._model_factory()
                    except Exception as fe:
                        log(f"Worker model_factory failed: {fe}")

        self._append_record(self._make_error_record(
            seg,
            attempts=attempts,
            exc_type=type(last_exc).__name__ if last_exc else "Unknown",
            reason=str(last_exc) if last_exc else "",
        ))

    def _write_seg_wav(self, path: str, audio_data: bytes) -> None:
        audio_int16 = np.frombuffer(audio_data, dtype=np.int16)
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self._sample_rate)
            wf.writeframes(audio_int16.tobytes())

    def _make_segment_record(
        self, seg: SegmentReady, text: str, attempts: int
    ) -> dict:
        return {
            "type": "segment",
            "index": seg.segment_index,
            "text": text,
            "close_reason": seg.close_reason,
            "duration_s": round(seg.duration_s, 3),
            "samples": len(seg.audio_data) // 2,
            "wav": f"seg-{seg.segment_index:03d}.wav",
            "attempts": attempts,
            "timestamp": datetime.datetime.now(datetime.UTC).isoformat().replace("+00:00", "Z"),
        }

    def _make_error_record(
        self,
        seg: SegmentReady,
        attempts: int,
        exc_type: str,
        reason: str,
    ) -> dict:
        return {
            "type": "error",
            "index": seg.segment_index,
            "close_reason": seg.close_reason,
            "duration_s": round(seg.duration_s, 3),
            "samples": len(seg.audio_data) // 2,
            "wav": f"seg-{seg.segment_index:03d}.wav",
            "attempts": attempts,
            "exception_type": exc_type,
            "reason": reason,
            "timestamp": datetime.datetime.now(datetime.UTC).isoformat().replace("+00:00", "Z"),
        }

    def _append_record(self, record: dict) -> None:
        if not self._is_session_active(self._session_id):
            log(
                f"Worker dropping stale record (session {self._session_id} "
                f"no longer active)"
            )
            return
        try:
            with open(self._session.jsonl_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as e:
            log(f"Worker JSONL append failed: {e}")


# ============================================================================
# ФАБРИКА СЕРВИСОВ
# ============================================================================


class ServiceFactory:
    """
    Фабрика для создания сервисов с их зависимостями.

    Поддерживает Dependency Injection через конструктор для легкой замены реализаций.
    """

    def __init__(
        self,
        clipboard_class: type = None,
        paste_class: type = None,
        speech_class: type = None,
        post_processing_class: type = None,
    ):
        """
        Инициализирует фабрику с возможностью внедрения зависимостей.

        Args:
            clipboard_class: Класс для создания сервиса буфера обмена (по умолчанию ClipboardService)
            paste_class: Класс для создания сервиса вставки (по умолчанию PasteService)
            speech_class: Класс для создания сервиса распознавания речи (по умолчанию SpeechService)
            post_processing_class: Класс для создания сервиса пост-обработки (по умолчанию PostProcessingService)
        """
        # Используем отложенную инициализацию дефолтных классов, чтобы избежать circular dependencies
        self._clipboard_class = clipboard_class
        self._paste_class = paste_class
        self._speech_class = speech_class
        self._post_processing_class = post_processing_class

    @property
    def clipboard_class(self):
        """Возвращает класс сервиса буфера обмена (ленивая инициализация)"""
        if self._clipboard_class is None:
            return ClipboardService
        return self._clipboard_class

    @property
    def paste_class(self):
        """Возвращает класс сервиса вставки (ленивая инициализация)"""
        if self._paste_class is None:
            return PasteService
        return self._paste_class

    @property
    def speech_class(self):
        """Возвращает класс сервиса распознавания речи (ленивая инициализация)"""
        if self._speech_class is None:
            return SpeechService
        return self._speech_class

    @property
    def post_processing_class(self):
        """Возвращает класс сервиса пост-обработки (ленивая инициализация)"""
        if self._post_processing_class is None:
            return PostProcessingService
        return self._post_processing_class

    def create_clipboard(self) -> ClipboardProtocol:
        """Создаёт сервис буфера обмена"""
        return self.clipboard_class()

    def create_paste(self, copy_method: str) -> PasteProtocol:
        """Создаёт сервис вставки текста"""
        return self.paste_class(copy_method)

    def create_speech(self, config: "AppConfig") -> SpeechProtocol:
        """Создаёт сервис распознавания речи"""
        return self.speech_class(config)

    def create_post_processing(self, config: "AppConfig") -> PostProcessingProtocol:
        """Создаёт сервис пост-обработки"""
        return self.post_processing_class(config)

    def create_window_detector(
        self, binary_path: Optional[str] = None
    ) -> WindowDetectorProtocol:
        """Создаёт сервис определения активного окна"""
        return WindowDetector(binary_path)

    def create_all_services(
        self, config: "AppConfig"
    ) -> tuple[
        SpeechProtocol, ClipboardProtocol, PasteProtocol, PostProcessingProtocol
    ]:
        """Создаёт все необходимые сервисы"""
        speech = self.create_speech(config)
        clipboard = self.create_clipboard()
        paste = self.create_paste(config.settings.COPY_METHOD)
        post_processing = self.create_post_processing(config)
        return speech, clipboard, paste, post_processing


# ============================================================================
# СЕРВИСЫ
# ============================================================================


class ClipboardService:
    """Сервис для работы с буфером обмена (clipboard и primary selection)"""

    def copy_standard(self, text):
        """Копирует текст в стандартный буфер обмена (Ctrl+V)"""
        if shutil.which("wl-copy"):
            return self._copy_standard_wl(text)

        if shutil.which("xsel"):
            return self._copy_standard_xsel(text)

        if shutil.which("xclip"):
            return self._copy_standard_xclip(text)

        log("⚠️  Системные команды не найдены, пробую GTK Clipboard API...")
        log("💡 Установите wl-clipboard для Wayland: sudo pacman -S wl-clipboard")
        log("💡 Или установите xsel для X11: sudo pacman -S xsel")
        return self._copy_standard_gtk(text)

    def copy_primary(self, text):
        """Копирует текст в primary selection (средняя кнопка мыши)"""
        if shutil.which("wl-copy"):
            return self._copy_primary_wl(text)

        if shutil.which("xsel"):
            return self._copy_primary_xsel(text)

        if shutil.which("xclip"):
            return self._copy_primary_xclip(text)

        log("⚠️  Системные команды не найдены, пробую GTK Clipboard API...")
        log("💡 Установите wl-clipboard для Wayland: sudo pacman -S wl-clipboard")
        log("💡 Или установите xsel для X11: sudo pacman -S xsel")
        return self._copy_primary_gtk(text)

    def _copy_standard_wl(self, text):
        """Копирует через wl-copy (Wayland)"""
        try:
            escaped_text = shlex.quote(text)
            subprocess.Popen(
                f"printf %s {escaped_text} | wl-copy &",
                shell=True,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            log("📋 Скопировано в буфер обмена через wl-copy")
            return True
        except Exception as e:
            log(f"❌ Ошибка при использовании wl-copy: {e}")
            return False

    def _copy_standard_xsel(self, text):
        """Копирует через xsel (X11)"""
        try:
            process = subprocess.Popen(
                ["xsel", "--clipboard", "--input"],
                stdin=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            stdout, stderr = process.communicate(input=text.encode("utf-8"))

            if process.returncode == 0:
                log("📋 Скопировано в буфер обмена через xsel")
                return True
            else:
                log(
                    f"⚠️  xsel вернул код {process.returncode}: {stderr.decode('utf-8', errors='ignore')}"
                )
                return False
        except Exception as e:
            log(f"❌ Ошибка при использовании xsel: {e}")
            return False

    def _copy_standard_xclip(self, text):
        """Копирует через xclip (X11)"""
        try:
            process = subprocess.Popen(
                ["xclip", "-selection", "clipboard"],
                stdin=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            stdout, stderr = process.communicate(input=text.encode("utf-8"))

            if process.returncode == 0:
                log("📋 Скопировано в буфер обмена через xclip")
                return True
            else:
                log(
                    f"⚠️  xclip вернул код {process.returncode}: {stderr.decode('utf-8', errors='ignore')}"
                )
                return False
        except Exception as e:
            log(f"❌ Ошибка при использовании xclip: {e}")
            return False

    def _copy_standard_gtk(self, text):
        """Копирует через GTK Clipboard API"""
        try:
            clipboard = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)
            clipboard.set_text(text, -1)
            clipboard.store()
            log("📋 Скопировано в буфер обмена через GTK")
            return True
        except Exception as e:
            log(f"❌ Ошибка копирования в буфер обмена через GTK: {e}")
            return False

    def _copy_primary_wl(self, text):
        """Копирует через wl-copy (Wayland)"""
        try:
            escaped_text = shlex.quote(text)
            subprocess.Popen(
                f"printf %s {escaped_text} | wl-copy --primary &",
                shell=True,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            log("🖱️  Скопировано в primary selection через wl-copy")
            return True
        except Exception as e:
            log(f"❌ Ошибка при использовании wl-copy: {e}")
            return False

    def _copy_primary_xsel(self, text):
        """Копирует через xsel (X11)"""
        try:
            process = subprocess.Popen(
                ["xsel", "--primary", "--input"],
                stdin=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            stdout, stderr = process.communicate(input=text.encode("utf-8"))

            if process.returncode == 0:
                log("🖱️  Скопировано в primary selection через xsel")
                return True
            else:
                log(
                    f"⚠️  xsel вернул код {process.returncode}: {stderr.decode('utf-8', errors='ignore')}"
                )
                return False
        except Exception as e:
            log(f"❌ Ошибка при использовании xsel: {e}")
            return False

    def _copy_primary_xclip(self, text):
        """Копирует через xclip (X11)"""
        try:
            process = subprocess.Popen(
                ["xclip", "-selection", "primary"],
                stdin=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            stdout, stderr = process.communicate(input=text.encode("utf-8"))

            if process.returncode == 0:
                log("🖱️  Скопировано в primary selection через xclip")
                return True
            else:
                log(
                    f"⚠️  xclip вернул код {process.returncode}: {stderr.decode('utf-8', errors='ignore')}"
                )
                return False
        except Exception as e:
            log(f"❌ Ошибка при использовании xclip: {e}")
            return False

    def _copy_primary_gtk(self, text):
        """Копирует через GTK Clipboard API"""
        try:
            clipboard = Gtk.Clipboard.get(Gdk.SELECTION_PRIMARY)
            clipboard.set_text(text, -1)
            clipboard.store()
            log("🖱️  Скопировано в primary selection через GTK")
            return True
        except Exception as e:
            log(f"❌ Ошибка копирования в primary selection через GTK: {e}")
            return False

class PasteService:
    """Сервис для вставки текста через эмуляцию клавиатуры (tools/paste-keys)"""

    def __init__(self, copy_method: str = None, binary_path: Optional[str] = None):
        """
        Инициализация сервиса вставки

        Args:
            copy_method: Метод копирования ("clipboard", "primary") - опционально для обратной совместимости
            binary_path: Путь к paste-keys; по умолчанию ищется рядом с fstt.py, затем в PATH
        """
        self.copy_method = copy_method
        self.binary_path = binary_path or self._resolve_binary_path()

    def _resolve_binary_path(self) -> Optional[str]:
        """Ищет бинарник paste-keys по приоритету"""
        release_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "tools/paste-keys/target/release/paste-keys",
        )
        if os.path.exists(release_path):
            return release_path
        return shutil.which("paste-keys")

    def paste(self, method: str = None) -> bool:
        """
        Эмулирует вставку текста с выбором метода

        Args:
            method: Метод вставки ("ctrl_v", "ctrl_shift_v", "shift_insert")
                   Если None, используется self.copy_method для обратной совместимости

        Returns:
            bool: True если вставка прошла успешно, иначе False
        """
        if method is None:
            # Обратная совместимость - используем copy_method
            if self.copy_method == "primary":
                return self._paste_primary()
            elif self.copy_method == "clipboard":
                return self._paste_clipboard()
            else:
                log(f"⚠️  Неизвестный метод копирования: {self.copy_method}")
                return self._paste_clipboard()
        else:
            # Новый подход с явным выбором метода
            if method == "ctrl_v":
                return self._paste_clipboard()
            elif method == "ctrl_shift_v":
                return self._paste_ctrl_shift_v()
            elif method == "shift_insert":
                return self._paste_primary()
            else:
                log(f"⚠️  Неизвестный метод вставки: {method}")
                return False

    def _paste_clipboard(self):
        """Эмулирует нажатие Ctrl+V для вставки из стандартного буфера обмена"""
        return self._press(["ctrl", "v"], "из clipboard (Ctrl+V)")

    def _paste_ctrl_shift_v(self):
        """Эмулирует нажатие Ctrl+Shift+V для вставки текста в некоторые приложения"""
        return self._press(["ctrl", "shift", "v"], "Ctrl+Shift+V")

    def _paste_primary(self):
        """Эмулирует нажатие Shift+Insert для вставки из primary selection"""
        return self._press(["shift", "insert"], "из primary selection (Shift+Insert)")

    def _press(self, keys: list, label: str) -> bool:
        """Нажимает сочетание клавиш через paste-keys.

        wtype -M на cosmic-comp 1.11 теряет Ctrl и Shift: композитор берёт модификаторы
        из нажатых клавиш виртуальной клавиатуры, а не из её запроса modifiers.
        """
        # shortcut: обход cosmic-comp 1.11, который не применяет запрос modifiers; когда в терминале
        # herdr-app `wtype -M ctrl -M shift -k v -m shift -m ctrl` вставит буфер, а не напечатает `v`,
        # вернуть вызовы wtype (git log -- tools/paste-keys) и удалить tools/paste-keys.
        if not self.binary_path:
            log(
                "⚠️  paste-keys не найден. Соберите: "
                "cargo build --release --manifest-path tools/paste-keys/Cargo.toml"
            )
            return False

        try:
            subprocess.run([self.binary_path, *keys], check=True)
            log(f"⌨️  Выполнена вставка {label} через paste-keys")
            return True
        except Exception as e:
            log(f"❌ Ошибка при выполнении paste-keys: {e}")
            return False


class WindowDetector:
    """Сервис для определения активного окна через cosmic-active-window"""

    def __init__(self, binary_path: Optional[str] = None):
        """
        Инициализация детектора активного окна

        Args:
            binary_path: Явный путь к бинарнику, или None для автопоиска
        """
        self.binary_path = binary_path or self._resolve_binary_path()

    def _resolve_binary_path(self) -> Optional[str]:
        """Ищет бинарник cosmic-active-window по приоритету"""
        # 1. Проверяем tools/cosmic-active-window/target/release/cosmic-active-window
        release_path = "tools/cosmic-active-window/target/release/cosmic-active-window"
        if os.path.exists(release_path):
            abs_path = os.path.abspath(release_path)
            log(f"🔍 WindowDetector: Найден бинарник по пути: {abs_path}")
            return abs_path

        # 2. Проверяем в PATH
        which_result = shutil.which("cosmic-active-window")
        if which_result:
            log(f"🔍 WindowDetector: Найден бинарник в PATH: {which_result}")
            return which_result

        log("⚠️  WindowDetector: Бинарник cosmic-active-window не найден")
        return None

    def get_active_app_id(self) -> Optional[str]:
        """
        Получает ID активного приложения

        Returns:
            str: ID приложения (напр. 'Alacritty')
            None: При ошибке выполнения, таймауте или отсутствии бинарника
        """
        if not self.binary_path:
            log("⚠️  WindowDetector: Бинарник не найден, пропускаем определение окна")
            return None

        try:
            log(f"🔍 WindowDetector: Запускаем {self.binary_path}...")
            result = subprocess.run(
                [self.binary_path],
                capture_output=True,
                text=True,
                timeout=0.1,
            )
            if result.returncode == 0:
                app_id = result.stdout.strip()
                if app_id:
                    log(f"✅ WindowDetector: Получен app_id = '{app_id}'")
                    return app_id
                else:
                    log("⚠️  WindowDetector: Бинарник вернул пустой вывод")
                    return None
            else:
                log(f"⚠️  WindowDetector: Бинарник вернул код {result.returncode}")
                if result.stderr:
                    log(f"   Stderr: {result.stderr.strip()}")
                return None
        except subprocess.TimeoutExpired:
            log("⚠️  WindowDetector: Таймаут при выполнении бинарника")
            return None
        except FileNotFoundError:
            log("⚠️  WindowDetector: Файл бинарника не найден")
            return None
        except Exception as e:
            log(f"⚠️  WindowDetector: Ошибка выполнения: {e}")
            return None


class CohereOnnxEnglishRecognizer:
    """English ASR runner for self-contained Cohere ONNX exports."""

    ENCODER_FILE = "cohere-encoder.int8.onnx"
    ENCODER_DATA_FILE = "cohere-encoder.int8.onnx.data"
    DECODER_FILE = "cohere-decoder.int8.onnx"
    DECODER_DATA_FILE = "cohere-decoder.int8.onnx.data"
    TOKENS_FILE = "tokens.txt"

    N_LAYERS = 8
    HEADS = 8
    HEAD_DIM = 128
    MAX_CTX = 1024
    CACHE_SHAPE = (N_LAYERS, 1, HEADS, MAX_CTX, HEAD_DIM)
    CHUNK_SECONDS = 30
    OVERLAP_SECONDS = 5

    def __init__(self, model_ref: str, max_new_tokens: int, language: str = "en"):
        self.model_ref = model_ref
        self.max_new_tokens = max_new_tokens
        self.language = language

        self.model_dir: Optional[pathlib.Path] = None
        self.encoder_session = None
        self.decoder_session = None
        self.id_to_token: dict[int, str] = {}
        self.token_to_id: dict[str, int] = {}
        self.prompt_ids: list[int] = []
        self.eos_id: Optional[int] = None

    def transcribe(self, wav_path: str) -> Optional[str]:
        """Runs English ASR against a WAV file."""
        self._ensure_loaded()

        audio = self._load_audio_from_wav(wav_path)
        chunks = self._iter_audio_chunks(audio)
        if len(chunks) > 1:
            log(
                f"ℹ️  English ONNX audio is longer than {self.CHUNK_SECONDS}s, "
                f"splitting into {len(chunks)} chunks"
            )
        texts = []
        for idx, chunk_audio in enumerate(chunks, start=1):
            log(
                f"🔍 English ONNX: transcribing chunk {idx}/{len(chunks)} "
                f"({len(chunk_audio) / 16000:.1f}s)"
            )
            token_ids = self._decode_chunk(chunk_audio)
            chunk_text = self._detokenize(token_ids)
            if chunk_text:
                texts.append(chunk_text)

        text = " ".join(texts).strip()
        return text or None

    def _ensure_loaded(self) -> None:
        if (
            self.model_dir is not None
            and self.encoder_session is not None
            and self.decoder_session is not None
            and self.prompt_ids
            and self.eos_id is not None
        ):
            return

        self.model_dir = self._resolve_model_dir()
        self._validate_model_dir(self.model_dir, self.model_ref)
        self.id_to_token, self.token_to_id = self._load_tokens(
            self.model_dir / self.TOKENS_FILE
        )
        self.prompt_ids = self._build_prompt_ids(self.language, self.token_to_id)
        self.eos_id = self.token_to_id["<|endoftext|>"]

        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = self._get_execution_providers()

        self.encoder_session = ort.InferenceSession(
            str(self.model_dir / self.ENCODER_FILE),
            sess_options=session_options,
            providers=providers,
        )
        self.decoder_session = ort.InferenceSession(
            str(self.model_dir / self.DECODER_FILE),
            sess_options=session_options,
            providers=providers,
        )
        log(f"✅ Cohere English model loaded from {self.model_dir}")

    def _resolve_model_dir(self) -> pathlib.Path:
        local_dir = pathlib.Path(self.model_ref).expanduser()
        if local_dir.is_dir():
            return local_dir

        try:
            from huggingface_hub import snapshot_download
        except ImportError as e:
            raise RuntimeError(
                "huggingface_hub is required to download the English Cohere model"
            ) from e

        download_kwargs = {
            "repo_id": self.model_ref,
            "allow_patterns": [
                self.ENCODER_FILE,
                self.ENCODER_DATA_FILE,
                self.DECODER_FILE,
                self.DECODER_DATA_FILE,
                self.TOKENS_FILE,
            ],
        }

        try:
            cached_path = pathlib.Path(
                snapshot_download(local_files_only=True, **download_kwargs)
            )
            self._validate_model_dir(cached_path, self.model_ref)
            log(f"📦 Использую локальный кэш EN-модели: {cached_path}")
            return cached_path
        except Exception:
            pass

        try:
            return pathlib.Path(snapshot_download(**download_kwargs))
        except Exception as e:
            raise RuntimeError(
                "failed to download self-contained Cohere ONNX model"
            ) from e

    def _decode_chunk(self, audio_chunk: np.ndarray) -> list[int]:
        """Greedy decoder over a single mel chunk."""
        encoder_outputs = self.encoder_session.run(
            None,
            {"audio": audio_chunk.reshape(1, -1).astype(np.float32)},
        )
        cross_k, cross_v = encoder_outputs[:2]
        self_k = np.zeros(self.CACHE_SHAPE, dtype=np.float32)
        self_v = np.zeros(self.CACHE_SHAPE, dtype=np.float32)
        current = np.array([self.prompt_ids], dtype=np.int64)
        offset = np.array(0, dtype=np.int64)
        generated: list[int] = []

        for _ in range(self.max_new_tokens):
            decoder_outputs = self.decoder_session.run(
                None,
                {
                    "tokens": current,
                    "in_n_layer_self_k_cache": self_k,
                    "in_n_layer_self_v_cache": self_v,
                    "n_layer_cross_k": cross_k,
                    "n_layer_cross_v": cross_v,
                    "offset": offset,
                },
            )
            logits, self_k, self_v = decoder_outputs[:3]
            next_token = int(np.argmax(logits[0, -1, :]))
            if next_token == self.eos_id:
                break
            generated.append(next_token)
            offset = np.array(int(offset) + current.shape[1], dtype=np.int64)
            current = np.array([[next_token]], dtype=np.int64)

        return generated

    def _detokenize(self, token_ids: list[int]) -> str:
        pieces = []
        for token_id in token_ids:
            token = self.id_to_token.get(token_id, "")
            if token.startswith("<|") and token.endswith("|>"):
                continue
            pieces.append(token)
        return "".join(pieces).replace("▁", " ").strip()

    @classmethod
    def _validate_model_dir(
        cls, model_dir: pathlib.Path, model_ref: Optional[str] = None
    ) -> None:
        missing = [
            file_name
            for file_name in [
                cls.ENCODER_FILE,
                cls.ENCODER_DATA_FILE,
                cls.DECODER_FILE,
                cls.TOKENS_FILE,
            ]
            if not (model_dir / file_name).exists()
        ]
        if missing:
            hint = ""
            if model_ref:
                hint = (
                    f" Configured EN model '{model_ref}' is not a compatible Cohere ONNX export. "
                    "Set FSTT_ONNX_ASR_MODEL_ALT=tristanripke/cohere-transcribe-onnx-int8."
                )
            raise RuntimeError(
                f"Cohere ONNX model directory is missing files: {', '.join(missing)}.{hint}"
            )

    @staticmethod
    def _load_tokens(tokens_path: pathlib.Path) -> tuple[dict[int, str], dict[str, int]]:
        id_to_token: dict[int, str] = {}
        with tokens_path.open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").rsplit(" ", 1)
                if len(parts) != 2:
                    continue
                token, token_id = parts
                id_to_token[int(token_id)] = token
        token_to_id = {token: token_id for token_id, token in id_to_token.items()}
        return id_to_token, token_to_id

    @staticmethod
    def _build_prompt_ids(language: str, token_to_id: dict[str, int]) -> list[int]:
        prompt_tokens = [
            "<|startofcontext|>",
            "<|startoftranscript|>",
            "<|emo:undefined|>",
            f"<|{language}|>",
            f"<|{language}|>",
            "<|pnc|>",
            "<|noitn|>",
            "<|notimestamp|>",
            "<|nodiarize|>",
        ]
        missing = [token for token in prompt_tokens if token not in token_to_id]
        if missing:
            raise RuntimeError(f"token(s) not found in vocabulary: {', '.join(missing)}")
        return [token_to_id[token] for token in prompt_tokens]

    @classmethod
    def _iter_audio_chunks(cls, audio: np.ndarray, sample_rate: int = 16000) -> list[np.ndarray]:
        chunk_samples = cls.CHUNK_SECONDS * sample_rate
        stride_samples = max(
            int((cls.CHUNK_SECONDS - cls.OVERLAP_SECONDS) * sample_rate),
            sample_rate,
        )

        if len(audio) <= chunk_samples:
            return [audio]

        chunks = []
        start = 0
        while start < len(audio):
            end = min(start + chunk_samples, len(audio))
            chunks.append(audio[start:end])
            if end >= len(audio):
                break
            start += stride_samples
        return chunks

    @staticmethod
    def _load_audio_from_wav(wav_path: str) -> np.ndarray:
        with wave.open(wav_path, "rb") as wav_file:
            sample_rate = wav_file.getframerate()
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            audio_bytes = wav_file.readframes(wav_file.getnframes())

        if sample_width != 2:
            raise RuntimeError(
                f"unsupported WAV sample width {sample_width}; expected 16-bit PCM"
            )
        if sample_rate != 16000:
            raise RuntimeError(
                f"unsupported sample rate {sample_rate}; expected exactly 16000 Hz"
            )

        audio = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
        if channels > 1:
            audio = audio.reshape(-1, channels).mean(axis=1)
        audio /= 32768.0
        return audio

    @staticmethod
    def _get_execution_providers() -> list[str]:
        preferred = [
            "TensorrtExecutionProvider",
            "CUDAExecutionProvider",
            "CoreMLExecutionProvider",
            "DmlExecutionProvider",
            "CPUExecutionProvider",
        ]
        available = ort.get_available_providers()
        selected = [provider for provider in preferred if provider in available]
        return selected or ["CPUExecutionProvider"]


class SpeechService:
    """Сервис для записи и распознавания речи"""

    def __init__(self, config):
        self.config = config
        self.recording = []
        self.is_recording = False
        self.stream = None
        self.model = None
        self.models = {}
        self._models_lock = threading.Lock()
        self.english_model = None
        self._stream_lock = threading.Lock()

        # Streaming VAD state (only active when STREAMING_ENABLED)
        self._endpoint_detector: Optional[EndpointDetector] = None
        self._vad_backend: Optional[ResilientVadBackend] = None
        self._segments: list[SegmentReady] = []
        self._vad_config: Optional[VadConfig] = None

        # Streaming session + worker (Phase 2)
        self._session: Optional[StreamingSession] = None
        self._asr_worker: Optional[StreamingAsrWorker] = None
        self._active_session_id: Optional[str] = None
        self._assembler: TranscriptAssembler = TranscriptAssembler(
            dedup_window_words=self.config.settings.DEDUP_WINDOW_WORDS,
        )

        if self.config.settings.STREAMING_ENABLED:
            self._vad_config = VadConfig(
                end_silence_ms=self.config.settings.VAD_END_SILENCE_MS,
                min_segment_s=self.config.settings.VAD_MIN_SEGMENT_S,
                soft_max_segment_s=self.config.settings.VAD_SOFT_MAX_SEGMENT_S,
                hard_max_segment_s=self.config.settings.VAD_HARD_MAX_SEGMENT_S,
                start_threshold=self.config.settings.VAD_START_THRESHOLD,
                neg_threshold=self.config.settings.VAD_NEG_THRESHOLD,
                speech_pad_ms=self.config.settings.VAD_SPEECH_PAD_MS,
                energy_rms_threshold=self.config.settings.VAD_ENERGY_RMS_THRESHOLD,
            )
            self._vad_backend = ResilientVadBackend(
                self._vad_config, _silero_model_available()
            )

        # Запускаем поток сразу при инициализации
        self._init_stream()

    def _init_stream(self):
        """Инициализирует и запускает постоянно работающий поток"""

        def callback(indata, _frames, time, status):
            if status:
                log(f"⚠️  Статус: {status}")

            # Пишем ВСЕГДА, независимо от состояния
            # Но добавляем только если запись активна
            if self.is_recording:
                with self._stream_lock:
                    self.recording.append(indata.copy())
                # Feed to EndpointDetector outside lock to avoid holding it during VAD inference
                detector = self._endpoint_detector
                if detector is not None:
                    try:
                        detector.feed_audio(indata.copy().flatten())
                    except Exception as e:
                        log(f"EndpointDetector feed error: {e}")

        # Создаём и запускаем поток
        self.stream = sd.InputStream(
            samplerate=self.config.audio.SAMPLE_RATE,
            channels=self.config.audio.CHANNELS,
            dtype=self.config.audio.DTYPE,
            callback=callback,
        )
        self.stream.start()
        log("🎤 Аудио-поток инициализирован и прогрет")

    def start(self):
        """Начинает запись аудио"""
        if self.is_recording:
            return False

        log("🎤 Начинаю запись...")

        # Атомарная операция: сначала останавливаем запись, очищаем буфер, затем запускаем
        # Это гарантирует, что callback не добавит старые данные в новый буфер
        with self._stream_lock:
            # Сначала сбрасываем флаг (на всякий случай)
            self.is_recording = False
            # Очищаем буфер от любых остатков
            self.recording = []
            # Только теперь включаем запись - буфер чист
            self.is_recording = True

        if self.config.settings.STREAMING_ENABLED:
            self._segments = []

            # Phase 2: per-session storage + background ASR worker
            recordings_dir = self.config.settings.RECORDINGS_DIR
            try:
                StreamingSession.cleanup_old_sessions(
                    recordings_dir, self.config.settings.RECORDINGS_KEEP_LAST,
                )
            except Exception as e:
                log(f"Session cleanup error (non-fatal): {e}")
            session_id = StreamingSession.make_session_id()
            self._session = StreamingSession(recordings_dir, session_id)
            self._session.create_dirs()
            self._active_session_id = session_id
            self._asr_worker = None
            if not self.config.audio.MODEL_NAMES:
                # Модель здесь НЕ грузим — иначе start() блокируется на время загрузки
                # и запись начинается с задержкой. Worker загрузит модель в фоновом
                # потоке при первом сегменте через factory; результат кэшируется в
                # self.model для повторного использования в следующих сессиях.
                def _model_factory():
                    if not self.model:
                        self.model = onnx_asr.load_model(self.config.audio.MODEL_NAME)
                    return self.model

                self._asr_worker = StreamingAsrWorker(
                    model=self.model,
                    session=self._session,
                    sample_rate=self.config.audio.SAMPLE_RATE,
                    max_attempts=self.config.settings.ASR_MAX_ATTEMPTS,
                    reinit_model_on_retry=self.config.settings.ASR_RETRY_REINIT_MODEL,
                    is_session_active=lambda sid, self=self: sid == self._active_session_id,
                    model_factory=_model_factory,
                )
            log(f"Streaming session started: {session_id} -> {self._session.session_dir}")

            self._endpoint_detector = EndpointDetector(
                vad=self._vad_backend,
                config=self._vad_config,
                on_segment=self._on_segment_ready,
                sample_rate=self.config.audio.SAMPLE_RATE,
                # Production: throttle VAD calls + sliding window for real-time perf
                vad_interval_s=0.5,
                vad_window_s=5.0,
                min_vad_buffer_s=1.0,
            )
            log("Streaming session started with EndpointDetector")

        log("✅ Запись началась (поток уже был готов)")
        return True

    def stop(self):
        """Останавливает запись БЕЗ распознавания (для перезапуска)"""
        if not self.is_recording:
            return

        log("⏹️  Запись остановлена (без распознавания)")

        # НЕ закрываем поток! Он работает постоянно
        # Атомарно останавливаем запись и очищаем буфер
        with self._stream_lock:
            self.is_recording = False
            self.recording = []

    def stop_and_recognize(self, use_alt_model=False):
        """Останавливает запись и распознаёт речь"""
        if not self.is_recording:
            return None

        log("⏹️  Запись остановлена")

        if not self.config.settings.STREAMING_ENABLED:
            # Legacy path: unchanged
            with self._stream_lock:
                self.is_recording = False
                recording_copy = self.recording.copy()

            if not recording_copy:
                log("❌ Ничего не записано")
                return None

            # Объединяем все буферы
            audio_data = np.concatenate(recording_copy, axis=0)
            duration = len(audio_data) / self.config.audio.SAMPLE_RATE
            log(f"✅ Записано {len(audio_data)} сэмплов ({duration:.2f} сек)")

            # Сохраняем в WAV файл
            self._save_wav(audio_data)

            # Распознаём речь
            return self._recognize(use_alt_model=use_alt_model)
        else:
            # Streaming path (Phase 2): drain worker, finalize from JSONL, paste assembled text.
            with self._stream_lock:
                self.is_recording = False
                recording_copy = self.recording.copy()

            if self._endpoint_detector is not None:
                self._endpoint_detector.flush_stop()
                self._endpoint_detector = None

            # English ASR fallback: streaming-путь не поддерживает альтернативную модель.
            # Останавливаем worker без assemble, конкатенируем всю запись и распознаём
            # как одну фразу через CohereOnnxEnglishRecognizer.
            if use_alt_model:
                worker = self._asr_worker
                if worker is not None:
                    worker.stop()
                    self._asr_worker = None
                self._active_session_id = None
                self._session = None

                if not recording_copy:
                    log("❌ Ничего не записано")
                    return None

                audio_data = np.concatenate(recording_copy, axis=0)
                duration = len(audio_data) / self.config.audio.SAMPLE_RATE
                log(f"✅ Записано {len(audio_data)} сэмплов ({duration:.2f} сек)")
                self._save_wav(audio_data)
                return self._recognize_english_model()

            if self.config.audio.MODEL_NAMES:
                session = self._session
                if session is None:
                    log("❌ Streaming stop called without an active session")
                    return None
                wavs = []
                for segment in sorted(
                    self._segments, key=lambda item: item.segment_index
                ):
                    wav_path = session.seg_wav_path(segment.segment_index)
                    self._save_segment_wav(wav_path, segment.audio_data)
                    wavs.append((wav_path, segment.duration_s))
                self._active_session_id = None
                self._session = None
                return self._recognize_ru_models(wavs, segmented=True)

            worker = self._asr_worker
            session = self._session
            if worker is None or session is None:
                log("❌ Streaming stop called without an active session/worker")
                return None

            # Drain queue and shut down the worker thread cleanly.
            worker.drain()
            worker.stop()
            self._asr_worker = None

            # Finalize: assemble JSONL into final.txt, then deactivate the session id
            # so any stragglers (there should be none after drain+stop) are dropped.
            try:
                text = self._assembler.assemble(session.jsonl_path)
            except Exception as e:
                log(f"❌ TranscriptAssembler failed: {e}")
                text = None

            # Deactivate the session-id guard AFTER assembling so the assembler reads
            # the file the worker just wrote, but before any future delayed callback fires.
            self._active_session_id = None

            if text is None or not text.strip():
                log("❌ Empty transcript after assembly")
                self._session = None
                return None

            log(f"📝 Распознано: {text}")

            # Persist final.txt next to transcript.jsonl
            try:
                with open(session.final_path, "w", encoding="utf-8") as f:
                    f.write(text)
            except Exception as e:
                log(f"⚠️  Failed to write final.txt: {e}")
            log(f"Streaming session {session.session_id} finalized: "
                f"{len(text)} chars, {len(text.split())} words")

            self._session = None
            return text

    def _on_segment_ready(self, audio_data: bytes, duration_s: float,
                          close_reason: str, segment_index: int) -> None:
        """Callback from EndpointDetector — enqueue segment to background ASR worker."""
        segment = SegmentReady(
            audio_data=audio_data,
            duration_s=duration_s,
            close_reason=close_reason,
            segment_index=segment_index,
        )
        if self.config.audio.MODEL_NAMES:
            self._segments.append(segment)
            log(f"Segment {segment_index} saved for multi-model ASR")
            return
        worker = self._asr_worker
        if worker is None:
            # Streaming disabled mid-flight or already stopped — drop, do not crash.
            log(f"Segment {segment_index} dropped: no active worker")
            return
        worker.enqueue(segment)
        log(f"Segment {segment_index} enqueued: {duration_s:.1f}s ({close_reason})")

    def _save_wav(self, audio_data):
        """Сохраняет аудио данные в WAV файл"""
        log(f"💾 Сохраняю в {self.config.audio.WAV_FILE}...")

        with wave.open(self.config.audio.WAV_FILE, "wb") as wf:
            wf.setnchannels(self.config.audio.CHANNELS)
            wf.setsampwidth(self.config.audio.SAMPLE_WIDTH)
            wf.setframerate(self.config.audio.SAMPLE_RATE)
            wf.writeframes(audio_data.tobytes())

        log(f"✅ Файл сохранён")

    def _save_segment_wav(self, path, audio_data):
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.config.audio.SAMPLE_RATE)
            wf.writeframes(audio_data)

    def _recognize(self, use_alt_model=False):
        """Распознаёт речь из WAV файла"""
        if use_alt_model:
            return self._recognize_english_model()

        if self.config.audio.MODEL_NAMES:
            return self._recognize_ru_models(
                [(self.config.audio.WAV_FILE, 0.0)]
            )

        log(f"🧠 Загружаю модель {self.config.audio.MODEL_NAME}...")

        try:
            if not self.model:
                self.model = onnx_asr.load_model(self.config.audio.MODEL_NAME)
        except Exception as e:
            log(f"❌ Ошибка загрузки модели: {e}")
            log(f"💡 Модель загрузится автоматически при первом запуске")
            return None

        log("🔍 Распознаю речь...")

        try:
            text = self.model.recognize(self.config.audio.WAV_FILE)
            if text:
                log(f"📝 Распознано: {text}")
            return text
        except Exception as e:
            log(f"❌ Ошибка распознавания: {e}")
            return None

    def _recognize_ru_model(self, model_name, wavs, segmented):
        try:
            with self._models_lock:
                if model_name not in self.models:
                    self.models[model_name] = onnx_asr.load_model(model_name)
                model = self.models[model_name]
        except Exception as e:
            log(f"❌ Ошибка загрузки модели {model_name}: {e}")
            return [
                {
                    "type": "error",
                    "index": index,
                    "duration_s": duration_s,
                    "error": str(e),
                }
                for index, (_wav_path, duration_s) in enumerate(wavs)
            ]

        records = []
        for index, (wav_path, duration_s) in enumerate(wavs):
            try:
                text = model.recognize(wav_path) or ""
                record = {
                    "type": "segment",
                    "index": index,
                    "duration_s": duration_s,
                    "text": text,
                }
                fields = {"stage": "raw", "model": model_name, "text": text}
                if segmented:
                    fields["segment"] = index
                log_json(**fields)
            except Exception as e:
                log(f"❌ Ошибка распознавания моделью {model_name}: {e}")
                record = {
                    "type": "error",
                    "index": index,
                    "duration_s": duration_s,
                    "error": str(e),
                }
            records.append(record)
        return records

    def _recognize_ru_models(self, wavs, segmented=False):
        model_names = self.config.audio.MODEL_NAMES
        if not model_names:
            return None
        with ThreadPoolExecutor(max_workers=len(model_names)) as executor:
            results = list(
                executor.map(
                    lambda name: self._recognize_ru_model(name, wavs, segmented),
                    model_names,
                )
            )
        first = results[0]
        if segmented:
            text = self._assembler.assemble_records(first)
            return text if text.strip() else None
        text = first[0].get("text", "") if first else ""
        return text if text.strip() else None

    def _load_english_model(self):
        """Загружает Cohere English ONNX модель (lazy loading)."""
        if self.english_model is not None:
            return

        model_id = self.config.audio.ALT_ASR_MODEL
        log(f"🧠 Загружаю английскую Cohere модель {model_id}...")

        self.english_model = CohereOnnxEnglishRecognizer(
            model_ref=model_id,
            max_new_tokens=self.config.audio.ALT_ASR_MAX_NEW_TOKENS,
        )
        self.english_model._ensure_loaded()

    def _recognize_english_model(self):
        """Распознаёт речь через Cohere English ONNX."""
        try:
            self._load_english_model()
            text = self.english_model.transcribe(self.config.audio.WAV_FILE)
            if text and text.strip():
                log(f"📝 Распознано (Cohere EN): {text}")
            else:
                log("⚠️  Cohere English model returned empty text")
            return text
        except Exception as e:
            log(f"❌ Ошибка Cohere English ASR: {e}")
            return None


class PostProcessingService:
    """Сервис для пост-обработки текста с помощью LLM"""

    def __init__(self, config: AppConfig):
        self.config = config
        self.prompt = load_prompt_from_file(
            config.settings.LLM_PROMPT_FILE, "You are a helpful assistant."
        )

    def process(self, text: str) -> str:
        """Отправляет текст в LLM и возвращает обработанный результат"""
        if not self.config.settings.OPENAI_API_KEY:
            log("⚠️  OPENAI_API_KEY не найден. Пост-обработка отключена.")
            return text

        log(
            f"🧠 Отправка текста в LLM (модель: {self.config.settings.OPENAI_MODEL})..."
        )

        for attempt in range(self.config.settings.LLM_MAX_RETRIES):
            try:
                with httpx.Client(
                    timeout=self.config.settings.LLM_TIMEOUT_SEC
                ) as client:
                    response = client.post(
                        f"{self.config.settings.OPENAI_BASE_URL.rstrip('/')}/chat/completions",
                        headers={
                            "Authorization": f"Bearer {self.config.settings.OPENAI_API_KEY}",
                            "Content-Type": "application/json",
                        },
                        json={
                            "model": self.config.settings.OPENAI_MODEL,
                            "messages": [
                                {"role": "user", "content": self.prompt},
                                {
                                    "role": "user",
                                    "content": f"<user_input>{text}</user_input>",
                                },
                            ],
                            "temperature": self.config.settings.LLM_TEMPERATURE,
                        },
                    )
                    response.raise_for_status()
                    result = response.json()

                    processed_text = result["choices"][0]["message"]["content"].strip()
                    log(
                        f"✅ LLM ({self.config.settings.OPENAI_MODEL}) обработал: {processed_text}"
                    )
                    return processed_text

            except (httpx.RequestError, httpx.HTTPStatusError) as e:
                log(f"❌ Ошибка при обращении к LLM (попытка {attempt + 1}): {e}")
                if attempt < self.config.settings.LLM_MAX_RETRIES - 1:
                    time.sleep(1)  # Пауза перед повторной попыткой
                continue
            except (KeyError, IndexError) as e:
                log(f"❌ Неожиданный формат ответа от LLM: {e}")
                break  # Не повторяем при ошибках парсинга
            except Exception as e:
                log(f"❌ Неизвестная ошибка при пост-обработке: {e}")
                break  # Не повторяем при других ошибках

        # Резервный вариант: возвращаем исходный текст
        log("⚠️  Не удалось получить ответ от LLM после нескольких попыток.")
        return text


class AsyncTaskRunner:
    """Управляет выполнением асинхронных задач в фоновых потоках"""

    # Режим работы: True для синхронного выполнения (для тестов), False для асинхронного (продакшн)
    _sync_mode = False

    @classmethod
    def run_async(cls, target: Callable, callback: Callable[[any], None]) -> None:
        """
        Запускает задачу в отдельном потоке и возвращает результат в UI-поток

        Args:
            target: Функция для выполнения в фоновом потоке
            callback: Функция для обработки результата в UI-потоке
        """
        if cls._sync_mode:
            # Синхронный режим для тестов - выполняем всё сразу
            result = target()
            callback(result)
        else:
            # Асинхронный режим для продакшна
            def task():
                result = target()
                GLib.idle_add(callback, result)

            thread = threading.Thread(target=task)
            thread.daemon = True
            thread.start()


# ============================================================================
# ИНТЕРФЕЙС
# ============================================================================


class RecognitionWindow:
    """
    Плавающее окно для записи и распознавания речи

    Отвечает только за:
    - Создание и настройку UI элементов
    - Обработку событий UI (клики, drag-and-drop)
    - Синхронизацию состояния UI с состоянием приложения

    Вся бизнес-логика делегируется в ApplicationController
    """

    def __init__(
        self, config: AppConfig, store: Store, monitor_manager: MonitorManager
    ):
        """
        Инициализирует окно с внедрёнными зависимостями

        Args:
            config: Конфигурация приложения
            store: Redux store для управления состоянием
            monitor_manager: Менеджер мониторов
        """
        self.config = config
        self.store = store
        self.monitor_manager = monitor_manager

        self.window = None
        self.button = None
        self.restart_button = None
        self.pp_button = None
        self.app = None

        # Для drag-and-drop (эфемеpное состояние перетаскивания)
        self.drag_start_x = 0
        self.drag_start_y = 0
        self.is_dragging = False
        self.was_moved = False

        # Текущие отступы (кеш для отрисовки и плавного перетаскивания)
        self.current_margin_x = 20
        self.current_margin_y = 50

        # Подписываемся на изменения состояния
        self.store.subscribe(self._render_state)

    @classmethod
    def create_with_defaults(
        cls, factory: ServiceFactory = None
    ) -> "RecognitionWindow":
        """
        Фабричный метод для создания окна с дефолтными зависимостями

        Args:
            factory: Фабрика сервисов для DI (по умолчанию создается с дефолтными реализациями)

        Returns:
            Настроенный экземпляр RecognitionWindow
        """
        config = AppConfig()

        # Создаём фабрику с возможностью инъекции зависимостей
        if factory is None:
            factory = ServiceFactory()

        speech, clipboard, paste, post_processing = factory.create_all_services(config)

        # Создаём дополнительные сервисы для детекции окна и правил вставки
        window_detector = factory.create_window_detector()
        paste_rules = PasteRulesConfig()

        # Создаём один экземпляр MonitorManager для всех нужд
        monitor_manager = MonitorManager(config=config)

        # Путь к файлу настроек
        settings_file = os.path.expanduser(
            "~/.config/float-speech-to-text/settings.json"
        )

        # Загружаем сохранённые настройки
        saved_settings = SettingsPersistenceEffect.load_settings(settings_file)

        # Эффект финализации сам грузит словарь замен и периодически перезагружает его
        finalize_effect = FinalizeEffect(
            clipboard, paste, GLib, config, window_detector, paste_rules,
            replacements_file=config.settings.REPLACEMENTS_FILE,
        )
        # Тихая периодическая проверка файла словаря; лог только при реальном изменении
        GLib.timeout_add_seconds(
            config.settings.REPLACEMENTS_RELOAD_SEC,
            finalize_effect.reload_replacements_if_changed,
        )

        # Создаём эффекты (включаем SettingsPersistenceEffect и WindowPersistenceEffect)
        effects = [
            StartRecordingEffect(speech),
            ASREffect(speech, AsyncTaskRunner),
            # LLMEffect(post_processing, AsyncTaskRunner),  # TODO: LLM post-processing disabled - model toggle repurposed for ASR selection
            finalize_effect,
            RestartEffect(speech, AsyncTaskRunner, AppSettings.RESTART_DELAY_SEC),
            SettingsPersistenceEffect(settings_file),
            WindowPersistenceEffect(
                monitor_manager=monitor_manager,
                window_persistence=WindowPositionPersistence,
                config=config,
            ),
        ]

        # Инициализируем состояние из конфигурации
        # Только llm_enabled загружается из сохранённых настроек (переключатель модели EN/RU)
        # Остальные настройки всегда берутся из .env
        initial_state = State(
            llm_enabled=saved_settings.get("llm_enabled", config.settings.LLM_ENABLED),
            auto_paste=config.settings.AUTO_PASTE,
            copy_method=config.settings.COPY_METHOD,
            smart_text_processing=config.settings.SMART_TEXT_PROCESSING,
            smart_short_phrase_words=config.settings.SMART_TEXT_SHORT_PHRASE,
        )

        # Создаём хранилище
        store = Store(initial_state, Reducer.reduce, effects)

        return cls(config, store, monitor_manager=monitor_manager)

    def _update_record_button(self, label: str, is_sensitive: bool = True):
        """
        Обновляет состояние кнопки записи (лейбл и чувствительность)

        Args:
            label: Текст лейбла кнопки
            is_sensitive: True если кнопка активна, False если отключена
        """
        if not self.button:
            return

        self.button.set_label(label)
        self.button.set_sensitive(is_sensitive)

    def _update_restart_button(
        self, label: str, is_restart: bool, is_sensitive: bool = True
    ):
        """
        Полностью обновляет состояние кнопки рестарта (лейбл, класс и чувствительность)

        Args:
            label: Текст лейбла кнопки
            is_restart: True для класса restart-button (перезапуск), False для close-button (закрытие)
            is_sensitive: True если кнопка активна, False если отключена
        """
        if not self.restart_button:
            return

        self.restart_button.set_label(label)
        self.restart_button.set_sensitive(is_sensitive)

        # Переключаем CSS класс
        style_context = self.restart_button.get_style_context()
        if is_restart:
            style_context.remove_class("close-button")
            style_context.add_class("restart-button")
        else:
            style_context.remove_class("restart-button")
            style_context.add_class("close-button")

    def _render_state(self, state: State):
        """Redux subscriber - обновляет UI на основе текущего состояния"""
        # 1. Обновляем состояние кнопок на основе фазы
        if state.phase == Phase.IDLE:
            self._update_record_button(self.config.ui.ICON_RECORD, is_sensitive=True)
            self._update_restart_button(
                self.config.ui.ICON_CLOSE, is_restart=False, is_sensitive=True
            )

        elif state.phase == Phase.RECORDING:
            self._update_record_button(self.config.ui.ICON_STOP, is_sensitive=True)
            self._update_restart_button(
                self.config.ui.ICON_RESTART, is_restart=True, is_sensitive=True
            )

        elif state.phase in (Phase.PROCESSING, Phase.POST_PROCESSING):
            self._update_record_button(
                self.config.ui.ICON_PROCESSING, is_sensitive=False
            )
            self._update_restart_button(
                self.config.ui.ICON_CLOSE, is_restart=False, is_sensitive=False
            )

        elif state.phase == Phase.RESTARTING:
            self._update_record_button(
                self.config.ui.ICON_PROCESSING, is_sensitive=False
            )
            self._update_restart_button(
                self.config.ui.ICON_RESTART, is_restart=True, is_sensitive=False
            )

        # 2. Обновляем кнопку PP button
        if self.pp_button:
            icon = (
                self.config.ui.ICON_ALT_MODEL_ON
                if state.llm_enabled
                else self.config.ui.ICON_ALT_MODEL_OFF
            )
            self.pp_button.set_label(icon)
            # Block model toggle during recording/processing
            self.pp_button.set_sensitive(state.phase == Phase.IDLE)

        # 3. Обновляем позицию на основе относительных координат из состояния
        if not self.is_dragging and state.current_monitor_name and self.window:
            monitor = self.monitor_manager.get_monitor_by_name(
                state.current_monitor_name
            )
            if monitor:
                window_width, window_height = self._get_window_size()
                margin_right, margin_top = (
                    self.monitor_manager.calculate_absolute_position(
                        state.rel_x, state.rel_y, window_width, window_height, monitor
                    )
                )

                # Применяем если изменилось
                if (
                    margin_right != self.current_margin_x
                    or margin_top != self.current_margin_y
                ):
                    self.current_margin_x = margin_right
                    self.current_margin_y = margin_top
                    GtkLayerShell.set_margin(
                        self.window, GtkLayerShell.Edge.TOP, int(margin_top)
                    )
                    GtkLayerShell.set_margin(
                        self.window, GtkLayerShell.Edge.RIGHT, int(margin_right)
                    )
                    log(
                        f"📐 Render: Окно позиционировано ({margin_right}, {margin_top}) на {state.current_monitor_name}"
                    )

    def on_button_press(self, _widget, event):
        """Обработчик начала перетаскивания"""
        if event.button == self.config.ui.MOUSE_BUTTON_LEFT:
            self.is_dragging = True
            self.was_moved = False  # Флаг фактического перемещения
            self.drag_start_x = event.x_root
            self.drag_start_y = event.y_root

    def on_button_release(self, _widget, event):
        """Обработчик окончания перетаскивания"""
        if event.button == self.config.ui.MOUSE_BUTTON_LEFT:
            self.is_dragging = False
            # Сохраняем позицию только если окно действительно перемещалось
            if self.was_moved:
                monitor = self.monitor_manager.get_monitor_at_cursor()
                if monitor:
                    monitor_name = self.monitor_manager.get_monitor_identifier(monitor)
                    window_width, window_height = self._get_window_size()

                    # Вычисляем относительную позицию центра окна
                    rel_center_x, rel_center_y = (
                        self.monitor_manager.calculate_relative_position(
                            self.current_margin_x,
                            self.current_margin_y,
                            window_width,
                            window_height,
                            monitor,
                        )
                    )

                    # Диспатчим изменение позиции в Redux -> сохранится через эффект (флаг is_manual=True)
                    self.store.dispatch(
                        WindowPositionChanged(
                            rel_x=rel_center_x, rel_y=rel_center_y, is_manual=True
                        )
                    )

                    # Если монитор изменился (например, перетащили на другой экран), диспатчим это тоже
                    if monitor_name != self.store.state.current_monitor_name:
                        self.store.dispatch(MonitorChanged(monitor_name=monitor_name))
            self.was_moved = False

    def on_motion_notify(self, _widget, event):
        """Обработчик перемещения мыши при перетаскивании"""
        if self.is_dragging:
            # Вычисляем смещение
            dx = event.x_root - self.drag_start_x
            dy = event.y_root - self.drag_start_y

            # Обновляем позицию (кеш)
            # Инвертируем dx, так как окно привязано к правому краю
            self.current_margin_x -= dx
            self.current_margin_y += dy
            self.was_moved = True

            # Плавное обновление через margins (без Redux для производительности драга)
            GtkLayerShell.set_margin(
                self.window, GtkLayerShell.Edge.TOP, int(self.current_margin_y)
            )
            GtkLayerShell.set_margin(
                self.window, GtkLayerShell.Edge.RIGHT, int(self.current_margin_x)
            )

            # Обновляем начальную позицию для следующего движения
            self.drag_start_x = event.x_root
            self.drag_start_y = event.y_root

    def on_restart_clicked(self, button):
        """Обработчик нажатия кнопки перезапуска/закрытия"""
        if self.store.state.phase == Phase.RECORDING:
            # Если идёт запись - диспатчим перезапуск
            self.store.dispatch(UIRestart())
        else:
            # Если не идёт запись - закрываем приложение
            log("🛑 Закрытие приложения...")
            if self.app:
                self.app.quit()

    def on_pp_clicked(self, button):
        """Обработчик нажатия кнопки пост-обработки"""
        # Переключаем состояние пост-обработки через action
        self.store.dispatch(UIToggleAltModel())

        if self.store.state.llm_enabled:
            log("✅ Пост-обработка включена")
        else:
            log("⬜ Пост-обработка выключена")

    def _setup_css_styles(self, screen):
        """Настраивает CSS стили для окна"""
        css_provider = Gtk.CssProvider()
        css_provider.load_from_data(self.config.ui.CSS_STYLES)
        Gtk.StyleContext.add_provider_for_screen(
            screen, css_provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
        )

    def _setup_transparency(self):
        """Настраивает прозрачность окна"""
        screen = self.window.get_screen()
        visual = screen.get_rgba_visual()
        if visual:
            self.window.set_visual(visual)
        # НЕ устанавливаем set_app_paintable(True) - позволяем GTK рисовать фон с CSS стилями
        return screen

    def _setup_wayland_layer(self):
        """Настраивает Wayland Layer Shell"""
        GtkLayerShell.init_for_window(self.window)

        # Привязываем к верхнему правому углу
        GtkLayerShell.set_anchor(self.window, GtkLayerShell.Edge.TOP, True)
        GtkLayerShell.set_anchor(self.window, GtkLayerShell.Edge.RIGHT, True)

        # Устанавливаем отступы из сохранённой позиции
        GtkLayerShell.set_margin(
            self.window, GtkLayerShell.Edge.TOP, int(self.current_margin_y)
        )
        GtkLayerShell.set_margin(
            self.window, GtkLayerShell.Edge.RIGHT, int(self.current_margin_x)
        )

        # Устанавливаем слой поверх всего
        GtkLayerShell.set_layer(self.window, GtkLayerShell.Layer.OVERLAY)

    def _setup_drag_and_drop(self):
        """Настраивает обработчики для drag-and-drop"""
        self.window.add_events(
            Gdk.EventMask.BUTTON_PRESS_MASK
            | Gdk.EventMask.BUTTON_RELEASE_MASK
            | Gdk.EventMask.POINTER_MOTION_MASK
        )
        self.window.connect("button-press-event", self.on_button_press)
        self.window.connect("button-release-event", self.on_button_release)
        self.window.connect("motion-notify-event", self.on_motion_notify)

    def _create_ui_elements(self, app):
        """Создаёт UI элементы (кнопки)"""
        box = Gtk.Box(
            orientation=Gtk.Orientation.HORIZONTAL, spacing=self.config.ui.BOX_SPACING
        )
        box.set_margin_top(self.config.ui.BOX_MARGIN)
        box.set_margin_bottom(self.config.ui.BOX_MARGIN)
        box.set_margin_start(self.config.ui.BOX_MARGIN)
        box.set_margin_end(self.config.ui.BOX_MARGIN)

        # Кнопка перезапуска записи (изначально показываем закрытие)
        self.restart_button = Gtk.Button(label=self.config.ui.ICON_CLOSE)
        self.restart_button.get_style_context().add_class("close-button")
        self.restart_button.connect("clicked", self.on_restart_clicked)

        # Кнопка записи
        self.button = Gtk.Button(label=self.config.ui.ICON_RECORD)
        self.button.get_style_context().add_class("record-button")
        self.button.connect("clicked", self.on_button_clicked)

        # Кнопка пост-обработки
        initial_pp_icon = (
            self.config.ui.ICON_ALT_MODEL_ON
            if self.config.settings.LLM_ENABLED
            else self.config.ui.ICON_ALT_MODEL_OFF
        )
        self.pp_button = Gtk.Button(label=initial_pp_icon)
        self.pp_button.get_style_context().add_class(
            "autopaste-button"
        )  # Сохраняем старый класс для стилей
        self.pp_button.connect("clicked", self.on_pp_clicked)

        # Сохраняем ссылку на app для возможности закрытия приложения
        self.app = app

        box.add(self.restart_button)
        box.add(self.button)
        box.add(self.pp_button)

        return box

    def on_button_clicked(self, button):
        """Обработчик нажатия кнопки"""
        st = self.store.state
        if st.phase == Phase.IDLE:
            # Начинаем запись через dispatch
            self.store.dispatch(UIStart())
        elif st.phase == Phase.RECORDING:
            # Останавливаем запись и распознаём через dispatch
            self.store.dispatch(UIStop())

    def _get_window_size(self) -> tuple[int, int]:
        """Получает текущие размеры окна, с fallback на preferred size если окно не отрисовано"""
        width = self.window.get_allocated_width()
        height = self.window.get_allocated_height()

        if width <= 1 or height <= 1:
            # Если окно еще не отрисовано или скрыто, запрашиваем желаемый размер
            _min_size, pref_size = self.window.get_preferred_size()
            width = pref_size.width
            height = pref_size.height
            log(f"📐 Окно не отрисовано, используем preferred size: {width}x{height}")

        return width, height

    def on_activate(self, app):
        """Создает и настраивает окно"""
        # Создаем окно
        self.window = Gtk.ApplicationWindow(application=app)

        # Настройка прозрачности
        screen = self._setup_transparency()

        # Настройка Wayland Layer
        self._setup_wayland_layer()

        # CSS стили
        self._setup_css_styles(screen)

        # Перетаскивание (Drag-and-drop)
        self._setup_drag_and_drop()

        # Создаем UI элементы
        box = self._create_ui_elements(app)

        self.window.add(box)
        self.window.show_all()

        # Запускаем мониторинг изменений дисплеев
        display = self.window.get_display()
        self.monitor_manager.start_monitoring(
            display, self._handle_monitor_state_change
        )

        # Запускаем первичную проверку монитора (с использованием внутренней логики ретраев)
        # Это гарантирует, что если монитор не готов при запуске, он будет найден через ретраи.
        self.monitor_manager._handle_monitor_event(display)

        log(f"✅ Окно инициализировано")

    def _handle_monitor_state_change(self, monitor: Optional[Gdk.Monitor]):
        """Обработчик стабильного изменения состояния мониторов"""
        if not monitor:
            log("⚠️  Нет доступных или готовых мониторов. Скрываем окно.")
            self.window.hide()
            return

        monitor_name = self.monitor_manager.get_monitor_identifier(monitor)
        log(f"📺 Монитор для окна: {monitor_name}")

        # Показываем окно если было скрыто
        if not self.window.get_visible():
            self.window.show_all()

        # Загружаем позицию ПЕРЕД диспатчем, чтобы передать её в MonitorChanged
        rel_x, rel_y = WindowPositionPersistence.load_position(monitor_name)
        self.store.dispatch(
            MonitorChanged(monitor_name=monitor_name, rel_x=rel_x, rel_y=rel_y)
        )


def _redirect_logs_to_file():
    """Без терминала (запуск из .desktop): JSON-журнал — в fstt.log рядом со скриптом,
    прочий вывод (stdout/stderr, C-level вывод ALSA/PortAudio и GTK, трейсбеки) — в journald.

    journald ограничивает частоту и ротирует, поэтому шквал ошибок звуковой подсистемы
    не попадает в журнал записей. Смотреть: journalctl --user -t fstt.
    """
    global _JOURNAL
    if sys.stderr is not None and sys.stderr.isatty():
        return
    log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fstt.log")
    _JOURNAL = open(log_path, "a", buffering=1, encoding="utf-8")
    try:
        from systemd import journal

        stream = journal.stream("fstt")
    except (ImportError, OSError):
        stream = _JOURNAL  # без journald — прежнее поведение
    os.dup2(stream.fileno(), 1)
    os.dup2(stream.fileno(), 2)
    sys.stdout = stream
    sys.stderr = stream


def main():
    """Основная функция"""
    _redirect_logs_to_file()
    log_json(event="start")

    recognition_window = RecognitionWindow.create_with_defaults()
    app = Gtk.Application(application_id=AppConfig.settings.APP_ID)
    app.connect("activate", recognition_window.on_activate)

    # Обработчик Ctrl+C для корректного завершения
    def signal_handler(_sig, _frame):
        log("\n⚠️  Получен сигнал прерывания (Ctrl+C)")
        log("🛑 Останавливаю приложение...")

        # Если идёт запись, диспатчим остановку
        if recognition_window.store.state.phase == Phase.RECORDING:
            recognition_window.store.dispatch(UIStop())
            # Даем время на обработку
            time.sleep(0.5)

        # Завершаем приложение
        app.quit()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    log("💡 Нажмите Ctrl+C для выхода")

    app.run(None)


if __name__ == "__main__":
    main()
