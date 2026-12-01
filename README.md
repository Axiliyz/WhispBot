# WhispBot — Telegram-бот для анализа речи

Принимает голосовые сообщения и аудиофайлы, делает verbatim-транскрибацию (с сохранением слов-паразитов и запинок) и считает метрики качества речи по тексту и по самому аудиосигналу.

## Возможности

- Verbatim-транскрибация через Google Gemini (мультимодальная загрузка аудио)
- Текстовый анализ речи: скорость речи (WPM), паузы, слова-паразиты, заполнители пауз (эээ, ммм)
- Анализ аудиосигнала (не только текста): pitch/интонация, VAD, качество голоса, громкость, эмоциональная окраска — через `parselmouth` (обёртка Praat)
- AI-саммари: краткое резюме и ключевые темы речи (текстовый запрос к Gemini, без повторной загрузки аудио)
- Форматы: voice, mp3, m4a, wav, ogg — до 10 минут / 50 МБ
- `/delete_my_data` — реально удаляет все аудиофайлы пользователя с диска

## Стек

- Python 3.10+, aiogram 3
- Google Gemini API (`google-generativeai`) — основная транскрибация; опционально Groq Whisper как альтернативный бэкенд (`TRANSCRIPTION_SERVICE=whisper`)
- `parselmouth`, `torch`/`torchaudio`, `transformers` — анализ аудиосигнала
- Без базы данных: аудио временно лежит в `data/audio` и удаляется сразу после анализа (SQLAlchemy есть в requirements, но в коде пока не используется)
- ffmpeg — конвертация аудио перед анализом

## Установка

### Требования
- Python 3.10+ (проверено на 3.12)
- ffmpeg (`sudo apt install ffmpeg` / `brew install ffmpeg`)

### Шаги

```bash
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

# CPU-сборка torch, чтобы не тянуть CUDA (~2 ГБ); с GPU уберите --extra-index-url
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
cp .env.example .env           # заполнить токены
```

Обязательные переменные `.env`:
```env
TELEGRAM_BOT_TOKEN=...
GOOGLE_API_KEY=...             # для Gemini (по умолчанию)
# GROQ_API_KEY=...             # если TRANSCRIPTION_SERVICE=whisper
```

### Запуск

```bash
python -m bot.main
```

## Структура проекта

```
bot/
├── handlers/
│   ├── commands.py      # /start, /help, /settings, /delete_my_data
│   └── audio.py         # приём voice/audio/document, пайплайн обработки
├── services/
│   ├── transcription.py # Gemini / Groq Whisper
│   ├── analysis.py      # текстовые метрики (WPM, паузы, паразиты)
│   ├── audio_analysis.py # pitch, VAD, громкость, эмоции — по сигналу
│   └── summary.py       # AI-саммари через Gemini (текстовый запрос)
├── config.py
└── main.py
data/audio/               # временное хранилище (авто-удаление)
tests/
```

## Тесты

```bash
pytest tests/
pytest --cov=bot tests/
```

## CI

GitHub Actions (`.github/workflows/ci.yml`) на каждый push и PR: установка зависимостей (torch в CPU-сборке),
`ruff check` (только ошибки), проверка импорта и `pytest`. Ключи в CI фиктивные, в сеть тесты не ходят.

## Лицензия

© 2026 Axiliyz. Все права защищены. Полный текст — в файле [LICENSE](LICENSE).

**Можно:** читать код, клонировать репозиторий, собирать, запускать и тестировать проект у себя для изучения или оценки навыков автора (например, при найме), а также менять локальную копию для этих целей.

**Нельзя без письменного разрешения автора:** использовать код полностью или частично в коммерческих продуктах, в продакшене или в своих проектах; распространять, публиковать и продавать код или его изменённые версии; выдавать код за свой.
