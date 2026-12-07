# Руководство по тестированию app-specific paste

## 📦 Бинарник собран

```bash
tools/cosmic-active-window/target/release/cosmic-active-window
Размер: 731KB
Статус: ✅ Готов к использованию
```

---

## 🎯 Что делает эта функция

Приложение теперь **автоматически выбирает способ вставки** в зависимости от активного окна:

- **Терминалы** (Alacritty, kitty, cosmic-term) → используют **Ctrl+Shift+V**
- **Браузеры и другие приложения** (Firefox, Chrome) → используют **Ctrl+V**
- **Настраивается** через `.env` файл

---

## 🔧 Шаг 1: Настройка конфигурации

### Создайте .env файл (если его нет)

```bash
cp .env.example .env
```

### Проверьте настройки в .env

Откройте `.env` и найдите эти строки:

```bash
# Композитор Wayland (для определения активного окна)
FSTT_WAYLAND_COMPOSITOR=cosmic

# Метод вставки по умолчанию (ctrl_v, ctrl_shift_v, shift_insert)
FSTT_PASTE_DEFAULT_METHOD=ctrl_v

# Приложения-терминалы (через запятую, регистр не важен)
FSTT_PASTE_TERMINAL_APPS=Alacritty,kitty,foot,cosmic-term,org.gnome.Terminal

# Приложения для Shift+Insert (через запятую, обычно пусто)
FSTT_PASTE_SHIFT_INSERT_APPS=
```

**Важно**: Если вы используете другой терминал, добавьте его в `FSTT_PASTE_TERMINAL_APPS`.

---

## 🧪 Шаг 2: Тестирование бинарника

### Тест 1: Проверка, что бинарник работает

```bash
./tools/cosmic-active-window/target/release/cosmic-active-window
```

**Ожидаемый результат**:
- Выводит app_id активного окна, например: `Alacritty` или `firefox`
- Код возврата 0 (успех)

**Пример вывода**:
```
Alacritty
```

### Тест 2: Проверка с разными окнами

1. **Откройте терминал (Alacritty)** → запустите бинарник:
   ```bash
   ./tools/cosmic-active-window/target/release/cosmic-active-window
   ```
   Должно вывести: `Alacritty` или `org.alacritty.Alacritty`

2. **Переключитесь на Firefox** → запустите бинарник снова:
   ```bash
   ./tools/cosmic-active-window/target/release/cosmic-active-window
   ```
   Должно вывести: `firefox` или `org.mozilla.firefox`

3. **Попробуйте другие приложения** (VSCode, Chrome, file manager):
   ```bash
   ./tools/cosmic-active-window/target/release/cosmic-active-window
   ```
   Каждое приложение должно возвращать свой app_id

---

## 🎤 Шаг 3: Тестирование голосового ввода

### Тест 3: Вставка в терминал (должен использовать Ctrl+Shift+V)

1. **Откройте Alacritty (или другой терминал)**
2. **Запустите приложение**:
   ```bash
   python3 fstt.py
   ```
3. **Нажмите кнопку записи** (красный кружок)
4. **Надиктуйте текст**: "привет это тест"
5. **Нажмите стоп** (квадрат)
6. **Убедитесь, что текст вставился** в терминал

**Как проверить, что использовался Ctrl+Shift+V**:
- Текст должен появиться в терминале
- В обычных терминалах Ctrl+V не работает, только Ctrl+Shift+V

### Тест 4: Вставка в браузер (должен использовать Ctrl+V)

1. **Откройте Firefox** (или Chrome)
2. **Перейдите на любой сайт с текстовым полем** (например, Google, Telegram Web)
3. **Кликните в текстовое поле**
4. **Приложение fstt.py уже запущено** (не закрывайте его)
5. **Нажмите кнопку записи**
6. **Надиктуйте текст**: "тест в браузере"
7. **Нажмите стоп**
8. **Убедитесь, что текст вставился** в поле ввода браузера

### Тест 5: Fallback (должен работать даже без бинарника)

1. **Переименуйте бинарник** (чтобы приложение его не нашло):
   ```bash
   mv tools/cosmic-active-window/target/release/cosmic-active-window \
      tools/cosmic-active-window/target/release/cosmic-active-window.backup
   ```

2. **Перезапустите fstt.py**:
   ```bash
   python3 fstt.py
   ```

3. **Попробуйте надиктовать текст** (в терминале или браузере)

**Ожидаемое поведение**:
- Приложение **не должно упасть**
- Должно использовать **метод по умолчанию** (ctrl_v из .env)
- Текст должен вставиться (может не работать в терминале, но в браузере должно работать)

4. **Верните бинарник обратно**:
   ```bash
   mv tools/cosmic-active-window/target/release/cosmic-active-window.backup \
      tools/cosmic-active-window/target/release/cosmic-active-window
   ```

### Тест 6: Изменение конфигурации

1. **Откройте .env** и добавьте ещё один терминал (если у вас есть):
   ```bash
   FSTT_PASTE_TERMINAL_APPS=Alacritty,kitty,foot,cosmic-term,org.gnome.Terminal,gnome-terminal
   ```

2. **Перезапустите fstt.py**:
   ```bash
   python3 fstt.py
   ```

3. **Откройте новый терминал из списка**

4. **Протестируйте вставку** (должен использовать Ctrl+Shift+V)

---

## ✅ Критерии успеха

### Все тесты пройдены, если:

- [ ] **Тест 1**: Бинарник возвращает app_id текущего окна
- [ ] **Тест 2**: Бинарник работает с разными приложениями
- [ ] **Тест 3**: Вставка в терминал работает (Ctrl+Shift+V)
- [ ] **Тест 4**: Вставка в браузер работает (Ctrl+V)
- [ ] **Тест 5**: Fallback работает без бинарника (без краша)
- [ ] **Тест 6**: Изменения в .env применяются после перезапуска

---

## 🐛 Что делать, если тесты не прошли

### Проблема 1: Бинарник не запускается

**Симптомы**:
```bash
./tools/cosmic-active-window/target/release/cosmic-active-window
bash: ./tools/cosmic-active-window/target/release/cosmic-active-window: No such file or directory
```

**Решение**:
```bash
# Пересоберите бинарник
cd tools/cosmic-active-window
cargo build --release
cd ../..
```

### Проблема 2: Бинарник возвращает пустой вывод

**Симптомы**:
```bash
./tools/cosmic-active-window/target/release/cosmic-active-window
(ничего не выводит)
echo $?  # возвращает 1
```

**Возможные причины**:
- Вы не используете Cosmic compositor
- Нет активного окна
- Проблемы с Wayland-соединением

**Проверка композитора**:
```bash
echo $XDG_SESSION_TYPE  # должно быть "wayland"
echo $DESKTOP_SESSION   # должно содержать "cosmic"
```

### Проблема 3: Текст не вставляется в терминал

**Симптомы**: Бинарник работает, но текст не появляется в терминале

**Возможные причины**:
- Терминал не в списке `FSTT_PASTE_TERMINAL_APPS`
- Не собран `tools/paste-keys`

**Решение**:
1. Узнайте app_id вашего терминала:
   ```bash
   ./tools/cosmic-active-window/target/release/cosmic-active-window
   ```
2. Добавьте его в `.env`:
   ```bash
   FSTT_PASTE_TERMINAL_APPS=Alacritty,kitty,ваш-терминал-app-id
   ```
3. Перезапустите fstt.py

### Проблема 4: Текст не вставляется в браузер

**Симптомы**: Вставка работает в терминале, но не в браузере

**Проверка**:
1. Убедитесь, что paste-keys собран:
   ```bash
   cargo build --release --manifest-path tools/paste-keys/Cargo.toml
   ```
2. Попробуйте вручную:
   ```bash
   echo "test" | wl-copy
   ./tools/paste-keys/target/release/paste-keys ctrl v
   ```

### Проблема 5: fstt.py не запускается

**Симптомы**:
```bash
python3 fstt.py
ImportError: ...
```

**Решение**: Это старая проблема с зависимостями (не связана с нашей фичей)
- Убедитесь, что все зависимости установлены:
  ```bash
  pip install -r requirements.txt
  ```

---

## 📊 Отчёт о результатах

После тестирования, пожалуйста, сообщите результаты:

### Шаблон отчёта:

```
✅/❌ Тест 1 (бинарник работает): _____
   - Вывод: _____

✅/❌ Тест 2 (разные окна): _____
   - Alacritty app_id: _____
   - Firefox app_id: _____

✅/❌ Тест 3 (вставка в терминал): _____
   - Метод: Ctrl+Shift+V
   - Результат: _____

✅/❌ Тест 4 (вставка в браузер): _____
   - Метод: Ctrl+V
   - Результат: _____

✅/❌ Тест 5 (fallback): _____
   - Без краша: да/нет
   - Вставка работает: да/нет

✅/❌ Тест 6 (конфигурация): _____
   - Изменения применились: да/нет
```

---

## 🎉 Если все тесты прошли

Поздравляю! Функция работает корректно. Осталось:

1. **Закоммитить изменения** (если нужно):
   ```bash
   git add .
   git commit -m "test: verify app-specific paste on Cosmic"
   ```

2. **Слить ветку в main**:
   ```bash
   git checkout main
   git merge feat/paste-by-app
   git push
   ```

3. **Отметить задачи как выполненные** в `.sisyphus/plans/app-specific-paste.md`

---

## 📚 Дополнительная информация

- **Документация**: `.sisyphus/notepads/app-specific-paste/`
- **Код**: `fstt.py` (PasteRulesConfig, WindowDetector, PasteService)
- **Тесты**: `tests/test_paste_rules.py` (35 unit-тестов)
- **Конфигурация**: `.env` (или `.env.example` для примера)

---

## 🆘 Нужна помощь?

Если что-то пошло не так:
1. Соберите вывод ошибки
2. Укажите, какой тест не прошёл
3. Опишите ожидаемое и фактическое поведение
4. AI-агент сможет помочь с отладкой

