# Clipboard Verify-and-Retry Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Перед вставкой из буфера обмена гарантировать, что содержимое буфера совпадает с ожидаемым текстом, с циклом copy-poll-retry; при неудаче — не вставлять и записать ошибку в лог.

**Architecture:** Два новых read-метода в `ClipboardService` + новый синхронный класс `ClipboardVerifier` + оркестрация через существующий `AsyncTaskRunner` (тред исполняет поллинг, `GLib.idle_add` возвращает результат в main loop).

**Tech Stack:** Python 3, GTK3/GLib, Wayland (wl-clipboard), fallbacks X11 (xsel/xclip), pyclip, pytest/unittest.

**Reference:** See `docs/superpowers/specs/2026-04-17-clipboard-verify-design.md` for the approved design.

---

## File Structure

Все изменения в существующих файлах — новых файлов не создаём.

- **Modify:** `fstt.py`
  - `ClipboardService` (строка 2131): добавить `read_standard()`, `read_primary()` и приватные помощники `_read_primary_wl`, `_read_primary_xsel`, `_read_primary_xclip`, `_read_primary_gtk`.
  - Новый класс `ClipboardVerifier` — вставить сразу после `ClipboardService` (перед `PasteService`).
  - `AppSettings` / `AppConfig.settings` (строка 1402): удалить `PASTE_DELAY_MS`, добавить три `CLIPBOARD_VERIFY_*`.
  - `FinalizeEffect.__init__` и `copy_paste` (строки 550–647): принимать `verifier` и `async_task_runner`, переделать `copy_paste` на verify-and-paste через `run_async`.
  - Инстанциация `FinalizeEffect` (строка 3153): передать `ClipboardVerifier(AppSettings)` и `AsyncTaskRunner`.
  - Точка старта приложения (вблизи загрузки env): одноразовый warning при установленной устаревшей `FSTT_CLIPBOARD_PASTE_DELAY_MS`.
- **Modify:** `tests/test_clipboard_logic.py` — новые тесты `TestClipboardVerifier`, дополнения в `TestClipboardService`, переделанные `TestFinalizeEffect`.
- **Modify:** `.env.example` — заменить `FSTT_CLIPBOARD_PASTE_DELAY_MS` на три новых переменных с комментарием.

---

## Task 1: Add `ClipboardService.read_standard()`

**Files:**
- Modify: `fstt.py` (class `ClipboardService`, after `copy_standard`)
- Test: `tests/test_clipboard_logic.py` (new test methods in `TestClipboardService`)

- [ ] **Step 1: Write failing tests**

Добавить в `tests/test_clipboard_logic.py` внутрь класса `TestClipboardService`:

```python
    @patch("pyclip.paste")
    def test_read_standard_returns_str(self, mock_paste):
        mock_paste.return_value = "hello"
        service = ClipboardService()
        self.assertEqual(service.read_standard(), "hello")

    @patch("pyclip.paste")
    def test_read_standard_decodes_bytes(self, mock_paste):
        mock_paste.return_value = b"hi \xd0\xbf\xd1\x80\xd0\xb8"
        service = ClipboardService()
        self.assertEqual(service.read_standard(), "hi при")

    @patch("pyclip.paste")
    def test_read_standard_returns_none_on_exception(self, mock_paste):
        mock_paste.side_effect = RuntimeError("pyclip unavailable")
        service = ClipboardService()
        self.assertIsNone(service.read_standard())
```

Также на уровне импортов в `tests/test_clipboard_logic.py` заменить `sys.modules["..."]` для `pyclip` на настоящий импорт через `patch` — проверить, есть ли он уже в `sys.modules` моках. Если есть `MagicMock` для `pyclip` — убрать, `@patch("pyclip.paste")` требует импорта.

Фактически для этого надо добавить вверху теста:
```python
sys.modules["pyclip"] = MagicMock()
```
(если он ещё не замокан на уровне импортов).

- [ ] **Step 2: Run tests to verify they fail**

```
/usr/bin/python3 -m pytest tests/test_clipboard_logic.py::TestClipboardService::test_read_standard_returns_str -v
```

Expected: FAIL (`ClipboardService has no attribute 'read_standard'`).

- [ ] **Step 3: Implement `read_standard`**

В `fstt.py`, сразу после метода `copy_standard` в классе `ClipboardService`, добавить:

```python
    def read_standard(self) -> "str | None":
        """Читает стандартный буфер обмена. Возвращает str или None, если бэкенд недоступен."""
        try:
            import pyclip

            value = pyclip.paste()
            if isinstance(value, bytes):
                return value.decode("utf-8", errors="replace")
            return value
        except ImportError:
            log("⚠️  pyclip не установлен, чтение буфера недоступно")
            return None
        except Exception as e:
            log(f"❌ Ошибка чтения буфера обмена: {e}")
            return None
```

- [ ] **Step 4: Run tests to verify they pass**

```
/usr/bin/python3 -m pytest tests/test_clipboard_logic.py::TestClipboardService -v
```

Expected: все новые `test_read_standard_*` — PASS; старые продолжают проходить.

- [ ] **Step 5: Commit**

```
git add fstt.py tests/test_clipboard_logic.py
git commit -m "feat(clipboard): add ClipboardService.read_standard with bytes→str normalization"
```

---

## Task 2: Add `ClipboardService.read_primary()` with fallback chain

**Files:**
- Modify: `fstt.py` (class `ClipboardService`, after `copy_primary` helpers)
- Test: `tests/test_clipboard_logic.py` (new test methods in `TestClipboardService`)

- [ ] **Step 1: Write failing tests**

Добавить в `TestClipboardService`:

```python
    @patch("shutil.which")
    @patch("subprocess.run")
    def test_read_primary_prefers_wl_paste(self, mock_run, mock_which):
        mock_which.side_effect = lambda name: "/usr/bin/wl-paste" if name == "wl-paste" else None
        completed = MagicMock(returncode=0, stdout=b"primary-text")
        mock_run.return_value = completed
        service = ClipboardService()
        result = service.read_primary()
        self.assertEqual(result, "primary-text")
        mock_run.assert_called_with(
            ["wl-paste", "--primary", "-n"],
            capture_output=True, timeout=0.2,
        )

    @patch("shutil.which")
    @patch("subprocess.run")
    def test_read_primary_falls_back_to_xsel(self, mock_run, mock_which):
        def which(name):
            return "/usr/bin/xsel" if name == "xsel" else None
        mock_which.side_effect = which
        mock_run.return_value = MagicMock(returncode=0, stdout=b"x-text")
        service = ClipboardService()
        self.assertEqual(service.read_primary(), "x-text")
        mock_run.assert_called_with(
            ["xsel", "--primary", "--output"],
            capture_output=True, timeout=0.2,
        )

    @patch("shutil.which")
    @patch("subprocess.run")
    def test_read_primary_falls_back_to_xclip(self, mock_run, mock_which):
        def which(name):
            return "/usr/bin/xclip" if name == "xclip" else None
        mock_which.side_effect = which
        mock_run.return_value = MagicMock(returncode=0, stdout=b"xc-text")
        service = ClipboardService()
        self.assertEqual(service.read_primary(), "xc-text")
        mock_run.assert_called_with(
            ["xclip", "-selection", "primary", "-o"],
            capture_output=True, timeout=0.2,
        )

    @patch("shutil.which")
    def test_read_primary_returns_none_when_no_backend(self, mock_which):
        mock_which.return_value = None
        service = ClipboardService()
        # GTK fallback тоже зафейлится, т.к. Gtk/Gdk — MagicMock на уровне
        # модуля. Конкретный mock GTK-fallback проверять не будем —
        # проверяем только финальный результат.
        with patch.object(service, "_read_primary_gtk", return_value=None):
            self.assertIsNone(service.read_primary())
```

- [ ] **Step 2: Run tests to verify they fail**

```
/usr/bin/python3 -m pytest tests/test_clipboard_logic.py::TestClipboardService -v -k read_primary
```

Expected: FAIL (метод не существует).

- [ ] **Step 3: Implement `read_primary` and helpers**

В `fstt.py`, в классе `ClipboardService` после `_copy_primary_gtk` (строка 2244), добавить:

```python
    def read_primary(self) -> "str | None":
        """Читает primary selection. Цепочка: wl-paste → xsel → xclip → GTK."""
        if shutil.which("wl-paste"):
            value = self._read_primary_wl()
            if value is not None:
                return value
        if shutil.which("xsel"):
            value = self._read_primary_xsel()
            if value is not None:
                return value
        if shutil.which("xclip"):
            value = self._read_primary_xclip()
            if value is not None:
                return value
        return self._read_primary_gtk()

    def _read_primary_wl(self) -> "str | None":
        try:
            result = subprocess.run(
                ["wl-paste", "--primary", "-n"],
                capture_output=True, timeout=0.2,
            )
            if result.returncode == 0:
                return result.stdout.decode("utf-8", errors="replace")
            return None
        except Exception as e:
            log(f"⚠️  wl-paste read failed: {e}")
            return None

    def _read_primary_xsel(self) -> "str | None":
        try:
            result = subprocess.run(
                ["xsel", "--primary", "--output"],
                capture_output=True, timeout=0.2,
            )
            if result.returncode == 0:
                return result.stdout.decode("utf-8", errors="replace")
            return None
        except Exception as e:
            log(f"⚠️  xsel read failed: {e}")
            return None

    def _read_primary_xclip(self) -> "str | None":
        try:
            result = subprocess.run(
                ["xclip", "-selection", "primary", "-o"],
                capture_output=True, timeout=0.2,
            )
            if result.returncode == 0:
                return result.stdout.decode("utf-8", errors="replace")
            return None
        except Exception as e:
            log(f"⚠️  xclip read failed: {e}")
            return None

    def _read_primary_gtk(self) -> "str | None":
        try:
            clipboard = Gtk.Clipboard.get(Gdk.SELECTION_PRIMARY)
            value = clipboard.wait_for_text()
            return value
        except Exception as e:
            log(f"❌ GTK primary read failed: {e}")
            return None
```

- [ ] **Step 4: Run tests to verify they pass**

```
/usr/bin/python3 -m pytest tests/test_clipboard_logic.py::TestClipboardService -v
```

Expected: все тесты `read_primary_*` PASS.

- [ ] **Step 5: Commit**

```
git add fstt.py tests/test_clipboard_logic.py
git commit -m "feat(clipboard): add ClipboardService.read_primary with wl/xsel/xclip/gtk fallback"
```

---

## Task 3: Introduce `ClipboardVerifier` (TDD, incremental)

**Files:**
- Modify: `fstt.py` (insert new class between `ClipboardService` and `PasteService`)
- Test: `tests/test_clipboard_logic.py` (new `TestClipboardVerifier` class)

Мы строим класс incrementally — один test/behaviour → один минимальный коммит.

### 3a. Happy path: сразу совпало → True

- [ ] **Step 1: Write failing test**

Добавить в `tests/test_clipboard_logic.py` (после `TestFinalizeEffect`):

```python
class FakeClock:
    def __init__(self):
        self.t = 0.0

    def monotonic(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


class _FakeVerifyConfig:
    def __init__(self, interval_ms=25, timeout_ms=300, max_attempts=3):
        self.CLIPBOARD_VERIFY_POLL_INTERVAL_MS = interval_ms
        self.CLIPBOARD_VERIFY_POLL_TIMEOUT_MS = timeout_ms
        self.CLIPBOARD_VERIFY_MAX_ATTEMPTS = max_attempts


class TestClipboardVerifier(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.cfg = _FakeVerifyConfig()
        from fstt import ClipboardVerifier
        self.verifier = ClipboardVerifier(
            self.cfg, clock=self.clock.monotonic, sleep=self.clock.sleep
        )

    def test_success_on_first_poll(self):
        copy_fn = MagicMock(return_value=True)
        read_fn = MagicMock(return_value="hello")
        self.assertTrue(self.verifier.ensure_contains("hello", copy_fn, read_fn))
        copy_fn.assert_called_once_with("hello")
        read_fn.assert_called()
```

- [ ] **Step 2: Run test to verify it fails**

```
/usr/bin/python3 -m pytest tests/test_clipboard_logic.py::TestClipboardVerifier::test_success_on_first_poll -v
```

Expected: FAIL (`ImportError: cannot import name 'ClipboardVerifier'`).

- [ ] **Step 3: Implement minimal `ClipboardVerifier`**

В `fstt.py` сразу после класса `ClipboardService` (перед `class PasteService`) добавить:

```python
class ClipboardVerifier:
    """Проверяет, что буфер обмена содержит ожидаемый текст, с циклом copy-poll-retry."""

    def __init__(self, config, clock=None, sleep=None):
        self.config = config
        import time as _time
        self._clock = clock or _time.monotonic
        self._sleep = sleep or _time.sleep

    def ensure_contains(self, expected, copy_fn, read_fn):
        copy_fn(expected)
        if read_fn() == expected:
            return True
        return False
```

- [ ] **Step 4: Run test to verify it passes**

```
/usr/bin/python3 -m pytest tests/test_clipboard_logic.py::TestClipboardVerifier::test_success_on_first_poll -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```
git add fstt.py tests/test_clipboard_logic.py
git commit -m "feat(clipboard): introduce ClipboardVerifier skeleton (happy path)"
```

### 3b. Poll until expected appears

- [ ] **Step 1: Write failing test**

В `TestClipboardVerifier`:

```python
    def test_success_after_delay(self):
        reads = ["old", "old", "hello"]
        def read_fn():
            return reads.pop(0) if reads else "hello"
        copy_fn = MagicMock(return_value=True)
        self.assertTrue(self.verifier.ensure_contains("hello", copy_fn, read_fn))
        copy_fn.assert_called_once_with("hello")
        # fake clock продвинулся как минимум на 2 интервала
        self.assertGreaterEqual(self.clock.t, 0.050)
```

- [ ] **Step 2: Run test to verify it fails**

```
/usr/bin/python3 -m pytest tests/test_clipboard_logic.py::TestClipboardVerifier::test_success_after_delay -v
```

Expected: FAIL (минимальная реализация делает только один read).

- [ ] **Step 3: Implement polling within one attempt**

Заменить `ensure_contains` целиком:

```python
    def ensure_contains(self, expected, copy_fn, read_fn):
        interval = self.config.CLIPBOARD_VERIFY_POLL_INTERVAL_MS / 1000.0
        timeout = self.config.CLIPBOARD_VERIFY_POLL_TIMEOUT_MS / 1000.0

        copy_fn(expected)
        deadline = self._clock() + timeout
        while True:
            value = read_fn()
            if value == expected:
                return True
            if self._clock() >= deadline:
                return False
            self._sleep(interval)
```

- [ ] **Step 4: Run tests to verify both pass**

```
/usr/bin/python3 -m pytest tests/test_clipboard_logic.py::TestClipboardVerifier -v
```

Expected: `test_success_on_first_poll` + `test_success_after_delay` — PASS.

- [ ] **Step 5: Commit**

```
git add fstt.py tests/test_clipboard_logic.py
git commit -m "feat(clipboard): verifier polls buffer within one attempt"
```

### 3c. Retry copy if timeout

- [ ] **Step 1: Write failing test**

```python
    def test_retry_after_timeout(self):
        copy_fn = MagicMock(return_value=True)
        read_fn = MagicMock(return_value="stale")
        result = self.verifier.ensure_contains("hello", copy_fn, read_fn)
        self.assertFalse(result)
        # max_attempts = 3 → copy_fn вызывается 3 раза
        self.assertEqual(copy_fn.call_count, 3)
```

- [ ] **Step 2: Run test to verify it fails**

```
/usr/bin/python3 -m pytest tests/test_clipboard_logic.py::TestClipboardVerifier::test_retry_after_timeout -v
```

Expected: FAIL (`copy_fn.call_count` = 1, ожидается 3).

- [ ] **Step 3: Implement attempt loop**

Обернуть тело `ensure_contains` в цикл по попыткам:

```python
    def ensure_contains(self, expected, copy_fn, read_fn):
        interval = self.config.CLIPBOARD_VERIFY_POLL_INTERVAL_MS / 1000.0
        timeout = self.config.CLIPBOARD_VERIFY_POLL_TIMEOUT_MS / 1000.0
        max_attempts = self.config.CLIPBOARD_VERIFY_MAX_ATTEMPTS

        last_value = None
        for attempt in range(1, max_attempts + 1):
            copy_fn(expected)
            deadline = self._clock() + timeout
            while True:
                value = read_fn()
                last_value = value
                if value == expected:
                    return True
                if self._clock() >= deadline:
                    break
                self._sleep(interval)
            if attempt < max_attempts:
                log(f"⚠️  Буфер не синхронизирован за {timeout*1000:.0f}ms "
                    f"(попытка {attempt}/{max_attempts}), повторяем copy")

        log(f"❌ Буфер не синхронизирован после {max_attempts} попыток "
            f"({max_attempts*timeout*1000:.0f}ms); вставка отменена. "
            f"Текст остался в буфере, вставьте вручную Ctrl+V. "
            f"last_read={repr(last_value)[:32]}")
        return False
```

- [ ] **Step 4: Run tests to verify all pass**

```
/usr/bin/python3 -m pytest tests/test_clipboard_logic.py::TestClipboardVerifier -v
```

Expected: все три теста PASS.

- [ ] **Step 5: Commit**

```
git add fstt.py tests/test_clipboard_logic.py
git commit -m "feat(clipboard): retry copy up to max_attempts on timeout"
```

### 3d. Degraded mode when read_fn returns None

- [ ] **Step 1: Write failing test**

```python
    def test_none_on_first_poll_returns_true_degraded(self):
        copy_fn = MagicMock(return_value=True)
        read_fn = MagicMock(return_value=None)
        self.assertTrue(self.verifier.ensure_contains("hello", copy_fn, read_fn))
        copy_fn.assert_called_once_with("hello")
        read_fn.assert_called_once()
```

- [ ] **Step 2: Run test to verify it fails**

```
/usr/bin/python3 -m pytest tests/test_clipboard_logic.py::TestClipboardVerifier::test_none_on_first_poll_returns_true_degraded -v
```

Expected: FAIL (сейчас при `None` verifier продолжает поллить до таймаута и возвращает `False`).

- [ ] **Step 3: Add degraded branch**

В `ensure_contains` — после `value = read_fn()` и *до* сравнения со `expected`, если это **первая** попытка и **первый** read:

```python
        interval = self.config.CLIPBOARD_VERIFY_POLL_INTERVAL_MS / 1000.0
        timeout = self.config.CLIPBOARD_VERIFY_POLL_TIMEOUT_MS / 1000.0
        max_attempts = self.config.CLIPBOARD_VERIFY_MAX_ATTEMPTS

        last_value = None
        for attempt in range(1, max_attempts + 1):
            copy_fn(expected)
            deadline = self._clock() + timeout
            first_read = True
            while True:
                value = read_fn()
                last_value = value
                if value is None and attempt == 1 and first_read:
                    log("⚠️  Чтение буфера недоступно, проверка отключена")
                    return True
                first_read = False
                if value == expected:
                    return True
                if self._clock() >= deadline:
                    break
                self._sleep(interval)
            if attempt < max_attempts:
                log(f"⚠️  Буфер не синхронизирован за {timeout*1000:.0f}ms "
                    f"(попытка {attempt}/{max_attempts}), повторяем copy")

        log(f"❌ Буфер не синхронизирован после {max_attempts} попыток "
            f"({max_attempts*timeout*1000:.0f}ms); вставка отменена. "
            f"Текст остался в буфере, вставьте вручную Ctrl+V. "
            f"last_read={repr(last_value)[:32]}")
        return False
```

- [ ] **Step 4: Run tests**

```
/usr/bin/python3 -m pytest tests/test_clipboard_logic.py::TestClipboardVerifier -v
```

Expected: все четыре теста PASS.

- [ ] **Step 5: Commit**

```
git add fstt.py tests/test_clipboard_logic.py
git commit -m "feat(clipboard): degraded mode when read backend unavailable"
```

### 3e. Empty expected short-circuits

- [ ] **Step 1: Write failing test**

```python
    def test_empty_expected_returns_true_immediately(self):
        copy_fn = MagicMock(return_value=True)
        read_fn = MagicMock()
        self.assertTrue(self.verifier.ensure_contains("", copy_fn, read_fn))
        read_fn.assert_not_called()
```

- [ ] **Step 2: Run test to verify it fails**

```
/usr/bin/python3 -m pytest tests/test_clipboard_logic.py::TestClipboardVerifier::test_empty_expected_returns_true_immediately -v
```

Expected: FAIL (`read_fn` будет вызван).

- [ ] **Step 3: Short-circuit empty expected**

В начало `ensure_contains`, до основной логики:

```python
        if expected == "":
            log("⚠️  Попытка скопировать пустой текст")
            return True
```

- [ ] **Step 4: Run tests**

```
/usr/bin/python3 -m pytest tests/test_clipboard_logic.py::TestClipboardVerifier -v
```

Expected: все пять тестов PASS.

- [ ] **Step 5: Commit**

```
git add fstt.py tests/test_clipboard_logic.py
git commit -m "feat(clipboard): short-circuit empty expected in verifier"
```

---

## Task 4: Add verify config parameters to `AppSettings`

**Files:**
- Modify: `fstt.py` (class containing `PASTE_DELAY_MS` at line 1402; it belongs to `AppSettings` section of config)

- [ ] **Step 1: Write failing test**

В `tests/test_clipboard_logic.py` добавить класс:

```python
class TestAppSettingsVerifyDefaults(unittest.TestCase):
    def test_defaults_exist(self):
        # Перечитать модуль с очищенным окружением, чтобы получить дефолты.
        import importlib, os
        for var in (
            "FSTT_CLIPBOARD_VERIFY_POLL_INTERVAL_MS",
            "FSTT_CLIPBOARD_VERIFY_POLL_TIMEOUT_MS",
            "FSTT_CLIPBOARD_VERIFY_MAX_ATTEMPTS",
        ):
            os.environ.pop(var, None)
        import fstt
        importlib.reload(fstt)
        self.assertEqual(fstt.AppSettings.CLIPBOARD_VERIFY_POLL_INTERVAL_MS, 25)
        self.assertEqual(fstt.AppSettings.CLIPBOARD_VERIFY_POLL_TIMEOUT_MS, 300)
        self.assertEqual(fstt.AppSettings.CLIPBOARD_VERIFY_MAX_ATTEMPTS, 3)
```

(Предполагается, что класс называется `AppSettings`. Если класс в проекте называется иначе, заменить имя в тесте.)

- [ ] **Step 2: Run test to verify it fails**

```
/usr/bin/python3 -m pytest tests/test_clipboard_logic.py::TestAppSettingsVerifyDefaults -v
```

Expected: FAIL (`AttributeError`).

- [ ] **Step 3: Add settings in fstt.py**

В `fstt.py` в классе настроек сразу после строки 1402 (`PASTE_DELAY_MS = ...`) добавить:

```python
    CLIPBOARD_VERIFY_POLL_INTERVAL_MS = get_env_int(
        "FSTT_CLIPBOARD_VERIFY_POLL_INTERVAL_MS", 25
    )
    CLIPBOARD_VERIFY_POLL_TIMEOUT_MS = get_env_int(
        "FSTT_CLIPBOARD_VERIFY_POLL_TIMEOUT_MS", 300
    )
    CLIPBOARD_VERIFY_MAX_ATTEMPTS = get_env_int(
        "FSTT_CLIPBOARD_VERIFY_MAX_ATTEMPTS", 3
    )
```

(`PASTE_DELAY_MS` пока **не трогаем** — удалим в Task 6 вместе с потребителем.)

- [ ] **Step 4: Run test to verify it passes**

```
/usr/bin/python3 -m pytest tests/test_clipboard_logic.py::TestAppSettingsVerifyDefaults -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```
git add fstt.py tests/test_clipboard_logic.py
git commit -m "feat(config): add CLIPBOARD_VERIFY_* settings with defaults 25/300/3"
```

---

## Task 5: Wire `ClipboardVerifier` into `FinalizeEffect`

**Files:**
- Modify: `fstt.py` (`FinalizeEffect.__init__` строка 567, `copy_paste` строки 605–647, инстанциация строка 3153)
- Modify: `tests/test_clipboard_logic.py` (`TestFinalizeEffect`)

- [ ] **Step 1: Rewrite failing tests**

В `tests/test_clipboard_logic.py` заменить `TestFinalizeEffect` целиком:

```python
class TestFinalizeEffect(unittest.TestCase):
    def setUp(self):
        from fstt import AsyncTaskRunner
        AsyncTaskRunner._sync_mode = True
        self.addCleanup(lambda: setattr(AsyncTaskRunner, "_sync_mode", False))

        self.mock_clipboard = MagicMock()
        self.mock_paste = MagicMock()
        self.mock_glib = MagicMock()
        self.mock_verifier = MagicMock()
        self.mock_async_runner = MagicMock()
        # sync_mode обеспечит синхронное выполнение через AsyncTaskRunner, но
        # мы передаём и сам runner, чтобы явно замокать.
        self.config = AppConfig()
        self.effect = FinalizeEffect(
            self.mock_clipboard, self.mock_paste, self.mock_glib, self.config,
            verifier=self.mock_verifier,
        )

    def test_copy_paste_clipboard_auto_invokes_verifier_then_paste(self):
        self.mock_verifier.ensure_contains.return_value = True
        state = State(copy_method="clipboard", auto_paste=True)
        self.effect.copy_paste(state, "text")

        # Verifier вызван с текстом и функциями clipboard-буфера
        args, kwargs = self.mock_verifier.ensure_contains.call_args
        self.assertEqual(args[0], "text")
        # copy_fn — это bound-метод copy_standard
        self.assertEqual(args[1], self.mock_clipboard.copy_standard)
        self.assertEqual(args[2], self.mock_clipboard.read_standard)
        self.mock_paste.paste.assert_called()

    def test_copy_paste_primary_auto_uses_primary_functions(self):
        self.mock_verifier.ensure_contains.return_value = True
        state = State(copy_method="primary", auto_paste=True)
        self.effect.copy_paste(state, "text")
        args, _ = self.mock_verifier.ensure_contains.call_args
        self.assertEqual(args[1], self.mock_clipboard.copy_primary)
        self.assertEqual(args[2], self.mock_clipboard.read_primary)
        self.mock_paste.paste.assert_called()

    def test_copy_paste_skips_paste_on_verify_failure(self):
        self.mock_verifier.ensure_contains.return_value = False
        state = State(copy_method="clipboard", auto_paste=True)
        self.effect.copy_paste(state, "text")
        self.mock_paste.paste.assert_not_called()

    def test_copy_paste_no_paste_when_auto_paste_false(self):
        self.mock_verifier.ensure_contains.return_value = True
        state = State(copy_method="clipboard", auto_paste=False)
        self.effect.copy_paste(state, "text")
        # verifier всё равно вызван
        self.mock_verifier.ensure_contains.assert_called_once()
        # но paste — нет
        self.mock_paste.paste.assert_not_called()
```

- [ ] **Step 2: Run tests to verify they fail**

```
/usr/bin/python3 -m pytest tests/test_clipboard_logic.py::TestFinalizeEffect -v
```

Expected: FAIL — `FinalizeEffect.__init__` не принимает `verifier`, старая логика с `GLib.timeout_add`.

- [ ] **Step 3: Modify `FinalizeEffect.__init__`**

В `fstt.py` изменить сигнатуру `FinalizeEffect.__init__` (строка 567), добавив параметр `verifier` (keyword-only для обратной совместимости в случае если параметры где-то передаются позиционно):

```python
    def __init__(
        self,
        clipboard,
        paste,
        glib_module,
        config,
        window_detector=None,
        paste_rules=None,
        verifier=None,
    ):
        self.clipboard = clipboard
        self.paste = paste
        self.GLib = glib_module
        self.config = config
        self.window_detector = window_detector
        self.paste_rules = paste_rules
        self.verifier = verifier
```

Обновить docstring, добавив описание `verifier`.

- [ ] **Step 4: Rewrite `copy_paste`**

Заменить тело `FinalizeEffect.copy_paste` (строки 605–647) на:

```python
    def copy_paste(self, state: State, text: str) -> None:
        """Копировать текст с verify-циклом и опционально вставить."""
        paste_method = None
        app_id = None
        if state.auto_paste and self.window_detector and self.paste_rules:
            log("🪟 FinalizeEffect: Определяем активное окно...")
            app_id = self.window_detector.get_active_app_id()
            if app_id:
                paste_method = self.paste_rules.get_paste_method(app_id)
                log(f"✅ FinalizeEffect: Выбран метод '{paste_method}' для '{app_id}'")
            else:
                paste_method = self.paste_rules.default_method
                log(f"ℹ️  FinalizeEffect: метод по умолчанию '{paste_method}'")

        # Выбираем пару функций copy_fn / read_fn для целевого буфера.
        if paste_method == "shift_insert":
            copy_fn = self.clipboard.copy_primary
            read_fn = self.clipboard.read_primary
            target = "primary"
        elif state.copy_method == "clipboard":
            copy_fn = self.clipboard.copy_standard
            read_fn = self.clipboard.read_standard
            target = "clipboard"
        else:
            copy_fn = self.clipboard.copy_primary
            read_fn = self.clipboard.read_primary
            target = "primary"

        log(f"📋 FinalizeEffect: copy→verify→paste (target={target})")

        def verify_in_thread():
            return self.verifier.ensure_contains(text, copy_fn, read_fn)

        def on_verified(ok):
            if not ok:
                return False  # для idle_add
            if state.auto_paste:
                if paste_method:
                    self.paste.paste(paste_method)
                else:
                    self.paste.paste()
            return False

        AsyncTaskRunner.run_async(verify_in_thread, on_verified)
```

Удалить использование `self.config.settings.PASTE_DELAY_MS` и `self.GLib.timeout_add` из этого метода.

- [ ] **Step 5: Update `FinalizeEffect` instantiation**

В `fstt.py` строка 3153 изменить:

```python
            FinalizeEffect(
                clipboard, paste, GLib, config, window_detector, paste_rules,
                verifier=ClipboardVerifier(AppSettings),
            ),
```

- [ ] **Step 6: Run tests to verify they pass**

```
/usr/bin/python3 -m pytest tests/test_clipboard_logic.py -v
```

Expected: все тесты PASS (включая старые про `PasteService` и `ClipboardService`).

- [ ] **Step 7: Commit**

```
git add fstt.py tests/test_clipboard_logic.py
git commit -m "feat(finalize): verify clipboard content before paste via ClipboardVerifier"
```

---

## Task 6: Remove `PASTE_DELAY_MS` and deprecate env var

**Files:**
- Modify: `fstt.py` (удалить строку 1402 `PASTE_DELAY_MS`, добавить deprecation warning при старте)
- Modify: `.env.example` (удалить `FSTT_CLIPBOARD_PASTE_DELAY_MS`, добавить три новых)
- Modify: `tests/test_clipboard_logic.py` (добавить тест на отсутствие PASTE_DELAY_MS, обновить при необходимости)

- [ ] **Step 1: Write failing test**

В `tests/test_clipboard_logic.py` добавить:

```python
class TestPasteDelayMsRemoved(unittest.TestCase):
    def test_paste_delay_ms_no_longer_exists(self):
        import fstt
        self.assertFalse(hasattr(fstt.AppSettings, "PASTE_DELAY_MS"))
```

- [ ] **Step 2: Run test to verify it fails**

```
/usr/bin/python3 -m pytest tests/test_clipboard_logic.py::TestPasteDelayMsRemoved -v
```

Expected: FAIL — `PASTE_DELAY_MS` всё ещё определён.

- [ ] **Step 3: Remove setting and add deprecation notice**

В `fstt.py`:

1. Удалить строку 1402:

```python
    PASTE_DELAY_MS = get_env_int("FSTT_CLIPBOARD_PASTE_DELAY_MS", 200)
```

2. Найти место, где инициализируется приложение (функция `main()` или аналог в конце файла — в `fstt.py` это ближе к строке ~3145, рядом с `saved_settings = SettingsPersistenceEffect.load_settings(...)`). Перед созданием эффектов вставить:

```python
        if os.environ.get("FSTT_CLIPBOARD_PASTE_DELAY_MS") is not None:
            log(
                "⚠️  FSTT_CLIPBOARD_PASTE_DELAY_MS устарела и игнорируется; "
                "используйте FSTT_CLIPBOARD_VERIFY_POLL_INTERVAL_MS / "
                "FSTT_CLIPBOARD_VERIFY_POLL_TIMEOUT_MS / "
                "FSTT_CLIPBOARD_VERIFY_MAX_ATTEMPTS"
            )
```

- [ ] **Step 4: Update `.env.example`**

Заменить в `.env.example` строку:

```
FSTT_CLIPBOARD_PASTE_DELAY_MS=200
```

на:

```
# Защита от гонки: перед wtype Ctrl+V проверяем, что буфер обновился.
# При таймауте копирование повторяется; при исчерпании попыток вставка
# отменяется и в лог пишется ошибка.
FSTT_CLIPBOARD_VERIFY_POLL_INTERVAL_MS=25
FSTT_CLIPBOARD_VERIFY_POLL_TIMEOUT_MS=300
FSTT_CLIPBOARD_VERIFY_MAX_ATTEMPTS=3
```

- [ ] **Step 5: Run tests**

```
/usr/bin/python3 -m pytest tests/test_clipboard_logic.py -v
```

Expected: все тесты PASS, включая `test_paste_delay_ms_no_longer_exists`.

- [ ] **Step 6: Commit**

```
git add fstt.py .env.example tests/test_clipboard_logic.py
git commit -m "refactor(clipboard): remove PASTE_DELAY_MS, deprecate env var"
```

---

## Task 7: Full test suite and manual verification

- [ ] **Step 1: Run full test suite**

```
/usr/bin/python3 -m pytest tests/ -v
```

Expected: 0 failures. Если есть падения в других тестах — починить (возможно, где-то мокали `PASTE_DELAY_MS` или `timeout_add`).

- [ ] **Step 2: Manual run — успешный кейс**

Запустить fstt вручную:

```
/usr/bin/python3 fstt.py
```

Проговорить фразу, проверить:
- в stderr логе появляется строка `"📋 FinalizeEffect: copy→verify→paste (target=clipboard)"`;
- вставка происходит, новый текст, не старый;
- при быстром повторе нет вставки старого результата.

- [ ] **Step 3: Manual run — триггер fail-ветки**

Перезапустить с искусственно малым таймаутом:

```
FSTT_CLIPBOARD_VERIFY_POLL_TIMEOUT_MS=1 /usr/bin/python3 fstt.py
```

Проговорить фразу. Проверить:
- в логе `"❌ Буфер не синхронизирован после 3 попыток"`;
- вставка **не** произошла;
- содержимое буфера — свежераспознанный текст (проверить через Ctrl+V вручную).

- [ ] **Step 4: Manual run — deprecation warning**

```
FSTT_CLIPBOARD_PASTE_DELAY_MS=200 /usr/bin/python3 fstt.py
```

Expected: в логе `"⚠️  FSTT_CLIPBOARD_PASTE_DELAY_MS устарела и игнорируется..."`.

- [ ] **Step 5: Final commit (if anything changed during manual fixes)**

```
git status
# если чисто:
git log --oneline -10
```

Если были правки в ходе ручного тестирования — отдельный коммит с осмысленным сообщением.

---

## Self-Review Summary

**Spec coverage:**

| Spec section | Covered by |
|---|---|
| `ClipboardService.read_standard` / `read_primary` | Tasks 1, 2 |
| `ClipboardVerifier` (ensure_contains, degraded, empty, retry) | Tasks 3a–3e |
| Новые config-параметры | Task 4 |
| Удаление `PASTE_DELAY_MS` + deprecation | Task 6 |
| Интеграция в `FinalizeEffect` через `AsyncTaskRunner` | Task 5 |
| Обновление `.env.example` | Task 6 |
| Тесты `TestClipboardVerifier`, `TestClipboardService` дополнения, `TestFinalizeEffect` переписан | Tasks 1, 2, 3, 5, 6 |
| Логирование по сценариям (debug/warning/error, PII-safe) | Task 3 (реализация внутри verifier) |
| README | **не требуется** — grep не нашёл упоминаний `PASTE_DELAY` |
| Ручные проверки | Task 7 |

**Ambiguities:** имя класса настроек — предположительно `AppSettings` (исходя из `AppSettings.RESTART_DELAY_SEC` на строке 3156). Если фактическое имя другое, заменить во всех точках плана.

**Placeholders:** нет.

**Type consistency:** `read_standard` / `read_primary` → `str | None`; `ClipboardVerifier.ensure_contains(expected: str, copy_fn, read_fn) → bool`; `copy_fn: Callable[[str], bool]`, `read_fn: Callable[[], str | None]` — используются одинаково во всех задачах.
