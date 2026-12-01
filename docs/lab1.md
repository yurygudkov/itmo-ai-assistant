# Лабораторная работа № 1 — AI Student Assistant

## Реализованная функциональность

Telegram-бот с интеграцией YandexGPT Lite, тремя режимами работы, постоянной историей диалогов в PostgreSQL и индивидуальными настройками пользователей.

## Запуск

Требования: Python 3.12, Docker Desktop или Docker Engine с Docker Compose, токен Telegram-бота и API-ключ Yandex Cloud.

Скопировать `.env.example` в `.env` и заполнить обязательные параметры:

```dotenv
BOT_TOKEN=YOUR_BOT_TOKEN
LLM_API_KEY=YOUR_API_KEY
LLM_BASE_URL=https://ai.api.cloud.yandex.net/v1
LLM_MODEL=gpt://YOUR_FOLDER_ID/yandexgpt-lite/latest
```

Пароль PostgreSQL при первоначальной настройке генерируется стартовым скриптом.

Запуск на Windows:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start.ps1
```

Запуск на Linux/macOS:

```bash
bash scripts/start.sh
```

## Команды

| Команда | Назначение |
|---|---|
| `/start` | Справочная информация |
| `/study` | Обучение программированию |
| `/translate` | Перевод текста |
| `/quiz` | Проверка знаний |
| `/settings` | Просмотр настроек |
| `/settings 0.7` | Изменение температуры |
| `/reset` | Очистка истории |

Допустимые значения temperature: 0.0, 0.3, 0.7, 1.0.

По умолчанию используется режим study и температура 0.3.

## Тестирование

В подготовленном виртуальном окружении:

```bash
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
python -m pip check
```

Интеграционные тесты требуют запущенной PostgreSQL.

Windows:

```powershell
$env:RUN_INTEGRATION = "1"
python -m pytest -q
Remove-Item Env:RUN_INTEGRATION
```

Linux/macOS:

```bash
RUN_INTEGRATION=1 python -m pytest -q
```

Результаты тестирования от 30.11.2026:

- Модульное тестирование: 97 passed, 8 skipped.
- Полное тестирование: 105 passed.
- Ruff: All checks passed.
- Pip: No broken requirements found.

## Особенности реализации

История и пользовательские настройки сохраняются в PostgreSQL. При переключении режима история очищается. Команда reset сохраняет режим и температуру.

Контекст ограничивается количеством сообщений и символов. При ошибках генерации бот возвращает безопасное сообщение. Секреты скрываются в логах.

Облачное развёртывание данной реализации отдельно не проверялось.