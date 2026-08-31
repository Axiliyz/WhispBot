# WhispBot — Telegram-бот для анализа речи

Принимает голосовые сообщения и аудиофайлы, делает verbatim-транскрибацию (с сохранением слов-паразитов и запинок) и считает метрики качества речи по тексту и по самому аудиосигналу.

## Возможности

- **Verbatim-транскрибация** через Google Gemini (мультимодальная загрузка аудио)
- **Текстовый анализ речи**: скорость речи (WPM), паузы, слова-паразиты, заполнители пауз (эээ, ммм)
- **Анализ аудиосигнала** (не только текста): pitch/интонация, VAD, качество голоса, громкость, эмоциональная окраска — через `parselmouth` (обёртка Praat)
- **AI-саммари**: краткое резюме и ключевые темы речи (текстовый запрос к Gemini, без повторной загрузки аудио)
- Форматы: voice, mp3, m4a, wav, ogg — до 10 минут / 50 МБ
- `/delete_my_data` — реально удаляет все аудиофайлы пользователя с диска

## Стек

- Python 3.10+, aiogram 3
- Google Gemini API (`google-generativeai`) — основная транскрибация; опционально Groq Whisper как альтернативный бэкенд (`TRANSCRIPTION_SERVICE=whisper`)
- `parselmouth`, `torch`/`torchaudio`, `transformers` — анализ аудиосигнала
- SQLAlchemy + SQLite (`aiosqlite`)
- ffmpeg — конвертация аудио перед анализом

## Установка

### Требования
- Python 3.10+
- ffmpeg (`sudo apt install ffmpeg` / `brew install ffmpeg`)

### Шаги

```bash
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

pip install -r requirements.txt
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

## Известные ограничения

- `/settings` — заглушка, реальных настроек пока нет
- Многоязычность не реализована, основной язык — русский

## Лицензия

MIT
