# Clipboard Verify-and-Retry Design

Date: 2026-04-17
Status: Draft — awaiting user review

## Problem

`FinalizeEffect.copy_paste` (fstt.py:605) выполняет последовательность:

1. `ClipboardService.copy_standard(text)` или `copy_primary(text)`.
2. `GLib.timeout_add(PASTE_DELAY_MS, paste_callback)`.
3. `wtype Ctrl+V` / `Shift+Insert`.

Между шагами 1 и 3 существует гонка: запись в Wayland clipboard асинхронна (`wl-copy` запускается через `subprocess.Popen ... &`), compositor может не успеть обновить буфер за фиксированный `PASTE_DELAY_MS` (200 мс по умолчанию), и `wtype` вставляет предыдущее содержимое буфера.

Пользовательский симптом: вставляется старый текст (результат предыдущей сессии распознавания), потому что буфер ещё не догнал последнее copy.

## Goal

Перед вставкой гарантировать, что содержимое буфера совпадает с текстом, который мы только что пытались скопировать. Если не совпадает — не вставлять; текст должен остаться доступным для ручной вставки (Ctrl+V), а в лог записывается ошибка.

## Non-goals

- Защита от того, что пользователь сам заменил содержимое буфера между нашим copy и вставкой (маловероятно и вне контроля).
- Поддержка X11 / macOS / Windows — текущая архитектура уже Wayland-first, добавляем read-side fallback'и по той же схеме, что и существующие copy-fallback'и.
- Прямой ввод текста через `wtype --` (отклонён как неприемлемо медленный).

## Design

### Architecture

Два новых API-метода в `ClipboardService` + новый класс `ClipboardVerifier` + оркестрация через существующий `AsyncTaskRunner`.

```
FinalizeEffect.copy_paste
  └─ AsyncTaskRunner.run_async(target=verify_in_thread, callback=on_verified)
       ├─ thread: ClipboardVerifier.ensure_contains(text, copy_fn, read_fn)
       │            │
       │            ├─ copy_fn()  -> ClipboardService.copy_standard / copy_primary
       │            └─ read_fn()  -> ClipboardService.read_standard / read_primary
       │
       └─ main loop (GLib.idle_add): on_verified(ok)
              └─ if ok and state.auto_paste: PasteService.paste(method)
```

### Components

#### `ClipboardService` — new read methods

```python
def read_standard(self) -> str | None:
    """Читает стандартный буфер через pyclip.
    Возвращает str (decoded UTF-8). None — если pyclip недоступен или упал."""

def read_primary(self) -> str | None:
    """Читает primary selection по цепочке: wl-paste --primary → xsel -p -o
    → xclip -selection primary -o → GTK. str — если хотя бы одна утилита
    сработала. None — если ни одна не доступна / все упали."""
```

Контракт: возвращаемое значение всегда `str`, не `bytes` (pyclip по умолчанию возвращает bytes — нормализуем внутри `read_standard`: `val.decode("utf-8", errors="replace")`).

Каждый внешний subprocess запускается с `timeout=0.2s`, чтобы зависшая утилита не блокировала поллер.

#### `ClipboardVerifier` — new class

```python
class ClipboardVerifier:
    def __init__(self, config, clock=time.monotonic, sleep=time.sleep):
        # config: поставляет CLIPBOARD_VERIFY_POLL_INTERVAL_MS,
        # CLIPBOARD_VERIFY_POLL_TIMEOUT_MS, CLIPBOARD_VERIFY_MAX_ATTEMPTS.
        # clock/sleep: инъекция для unit-тестов без реального времени.
        ...

    def ensure_contains(
        self,
        expected: str,
        copy_fn: Callable[[str], bool],
        read_fn: Callable[[], str | None],
    ) -> bool:
        """Гарантирует, что read_fn() вернёт expected.

        Алгоритм:
          for attempt in 1..max_attempts:
              copy_fn(expected)
              deadline = now() + poll_timeout
              while now() < deadline:
                  value = read_fn()
                  if value is None and attempt == 1 and first_poll:
                      log warn("чтение недоступно"); return True  # degraded
                  if value == expected: return True
                  sleep(poll_interval)
          log error("не синхронизирован после N попыток"); return False

        Особые случаи:
          - expected == "": сразу return True (лог warn).
          - read_fn вернул None на первом поллинге первой попытки: degraded
            режим, return True, лог warn один раз.
          - Сравнение строгое (==), без нормализации.
        """
```

Синхронный, не знает ни про треды, ни про GLib, ни про GTK. Тестируется изолированно.

#### `FinalizeEffect.copy_paste` — changes

Вместо текущего `copy_*` + `GLib.timeout_add(PASTE_DELAY_MS, paste_callback)`:

1. Определить `paste_method`, `target_buffer` (`clipboard` / `primary`) — логика не меняется.
2. Выбрать `copy_fn` / `read_fn` из `ClipboardService` по `target_buffer`.
3. Вызвать `AsyncTaskRunner.run_async(verify_in_thread, on_verified)`, где:
   - `verify_in_thread` вызывает `verifier.ensure_contains(text, copy_fn, read_fn)`;
   - `on_verified(ok)` в main loop: если `ok and state.auto_paste` — `PasteService.paste(method)`; иначе — ничего (или лог, если `not ok`).

Таблица поведения:

| verify_ok | auto_paste | Действие |
|---|---|---|
| True | True | вставить |
| True | False | ничего (тихо) |
| False | True | не вставлять, `log ❌` |
| False | False | `log ❌` |

### Configuration

Добавляется три параметра в `AppConfig.settings` (fstt.py, рядом с существующими `get_env_int` вызовами):

```python
CLIPBOARD_VERIFY_POLL_INTERVAL_MS = get_env_int(
    "FSTT_CLIPBOARD_VERIFY_POLL_INTERVAL_MS", 25)
CLIPBOARD_VERIFY_POLL_TIMEOUT_MS = get_env_int(
    "FSTT_CLIPBOARD_VERIFY_POLL_TIMEOUT_MS", 300)
CLIPBOARD_VERIFY_MAX_ATTEMPTS = get_env_int(
    "FSTT_CLIPBOARD_VERIFY_MAX_ATTEMPTS", 3)
```

Дефолтный бюджет времени в худшем случае: `3 * 300 = 900 ms`.

`PASTE_DELAY_MS` и env-переменная `FSTT_CLIPBOARD_PASTE_DELAY_MS` — **удаляются**. При старте: если пользователь явно задал `FSTT_CLIPBOARD_PASTE_DELAY_MS`, один раз в лог пишется предупреждение об устаревшей переменной.

`.env.example` — удалить старую переменную, добавить три новых с комментарием *"защита от гонки: перед wtype Ctrl+V проверяем, что буфер обновился"*.

`README.md` — обновить соответствующий раздел (если есть упоминание `PASTE_DELAY_MS`).

### Logging

- успех с 1-й попытки: `debug("📋 Буфер синхронизирован за ~Nms")`
- ретрай: `warning("⚠️  Буфер не синхронизирован за 300ms (попытка k/max), повторяем copy")`
- финальный fail: `error("❌ Буфер не синхронизирован после N попыток (Nms); вставка отменена. Текст в буфере, вставьте вручную Ctrl+V.")`
- degraded (`read_fn` → `None` на первом поллинге): `warning("⚠️  Чтение буфера недоступно, проверка отключена")` — **один раз** за вызов.
- пустой `expected`: `warning("⚠️  Попытка скопировать пустой текст")`.

Само содержимое текста в лог не пишется (PII). При несовпадении — только длина прочитанного + `repr()` первых 16 символов (для отладки "пустой буфер vs старый текст").

## Testing

### Unit-тесты в `tests/test_clipboard_logic.py`

`TestClipboardVerifier` (моки `copy_fn` / `read_fn` / `FakeClock`):

1. `test_success_on_first_poll` — read сразу возвращает expected.
2. `test_success_after_delay` — read возвращает старое N тиков, потом expected.
3. `test_retry_after_timeout` — read всегда старое → `max_attempts` вызовов `copy_fn`, `False`.
4. `test_exhaust_attempts_returns_false` — лог ошибки содержит `repr()` первых 16 символов.
5. `test_none_on_first_poll_returns_true_degraded` — `read_fn → None` → `True`, warning один раз.
6. `test_empty_expected_returns_true_immediately` — `expected == ""` → `True`, без вызова `read_fn`.
7. `test_copy_fn_returns_false_still_polls` — `copy_fn → False`, read возвращает expected → `True`.
8. `test_read_fn_returns_bytes_fails_by_contract` — контракт str-only.

`TestClipboardService` (дополнения):

9. `test_read_standard_uses_pyclip`
10. `test_read_standard_decodes_bytes`
11. `test_read_primary_prefers_wl_paste`
12. `test_read_primary_fallback_to_xsel`
13. `test_read_primary_returns_none_when_no_backend`

`TestFinalizeEffect` (существующие — переписать):

- `test_copy_paste_clipboard_auto` / `test_copy_paste_primary_auto`: заменить ассерты про `GLib.timeout_add(PASTE_DELAY_MS, ...)` на ассерты про `verifier.ensure_contains(...)` + `paste.paste(...)`. Использовать `AsyncTaskRunner._sync_mode = True`.
- Новый `test_copy_paste_skips_paste_on_verify_failure`: `verifier.ensure_contains.return_value = False` → `paste.paste` не вызван.

### Манual verification

- Запустить fstt, прогнать несколько фраз — в логе должно быть `"Буфер синхронизирован за ~Nms"`.
- Выставить `FSTT_CLIPBOARD_VERIFY_POLL_TIMEOUT_MS=1` → триггерить fail-ветку, проверить что текст всё равно в буфере (вручную Ctrl+V вставляет новый результат).

## Out of scope

- Mutex на `ClipboardVerifier` против параллельных финализаций — существующий `FinalizeEffect` уже гарантирует "одну финализацию на сессию" (fstt.py:555). Если в будущем потребуется — добавить `threading.Lock`.
- Runtime kill-switch `FSTT_CLIPBOARD_VERIFY=0` — degraded-режим при `read_fn → None` покрывает аварийные случаи автоматически.
