"""Configuration management for the bot."""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Telegram Bot Configuration
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
if not TELEGRAM_BOT_TOKEN:
    raise ValueError("TELEGRAM_BOT_TOKEN is not set in .env file")

# Google AI Studio API Configuration
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash-exp")

# Groq API Configuration (for Whisper transcription - backup)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "whisper-large-v3")

# Which transcription service to use
TRANSCRIPTION_SERVICE = os.getenv("TRANSCRIPTION_SERVICE", "gemini")  # "gemini" or "whisper"

# Validate API keys based on selected service
if TRANSCRIPTION_SERVICE == "gemini" and not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY is not set in .env file")
elif TRANSCRIPTION_SERVICE == "whisper" and not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is not set in .env file")

# Audio Processing Configuration
MAX_AUDIO_DURATION = int(os.getenv("MAX_AUDIO_DURATION", "600"))  # 10 minutes
MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE", "52428800"))  # 50 MB
AUDIO_STORAGE_PATH = Path(os.getenv("AUDIO_STORAGE_PATH", "data/audio"))
AUDIO_RETENTION_HOURS = int(os.getenv("AUDIO_RETENTION_HOURS", "24"))

# Redis Configuration
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

# Database Configuration
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///data/whispbot.db")

# Language Settings
DEFAULT_LANGUAGE = os.getenv("DEFAULT_LANGUAGE", "ru")

# Ensure audio storage directory exists
AUDIO_STORAGE_PATH.mkdir(parents=True, exist_ok=True)
