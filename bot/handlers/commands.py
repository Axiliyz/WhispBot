"""Command handlers for the bot."""
import logging
from aiogram import Router
from aiogram.filters import Command
from aiogram.types import Message

from bot.config import AUDIO_STORAGE_PATH

router = Router()
logger = logging.getLogger(__name__)


@router.message(Command("start"))
async def cmd_start(message: Message):
    """Handle /start command."""
    await message.answer(
        "👋 Привет! Я бот для анализа речи.\n\n"
        "📤 Отправьте мне голосовое сообщение или аудиофайл, "
        "и я проанализирую качество вашей речи.\n\n"
        "📊 Я проверю:\n"
        "• Скорость речи (WPM)\n"
        "• Количество и длительность пауз\n"
        "• Слова-паразиты (ну, вот, типа...)\n"
        "• Заполнители пауз (эээ, ммм...)\n"
        "• Монотонность речи\n\n"
        "💡 Используйте /help для получения подробной инструкции."
    )


@router.message(Command("help"))
async def cmd_help(message: Message):
    """Handle /help command."""
    await message.answer(
        "ℹ️ <b>Как использовать бота:</b>\n\n"
        "1️⃣ Отправьте голосовое сообщение или аудиофайл\n"
        "   • Поддерживаемые форматы: voice, mp3, m4a, wav\n"
        "   • Максимальная длительность: 10 минут\n"
        "   • Максимальный размер: 50 МБ\n\n"
        "2️⃣ Дождитесь обработки\n"
        "   • Транскрибация речи\n"
        "   • Анализ качества\n\n"
        "3️⃣ Получите результат\n"
        "   • Текст расшифровки с таймкодами\n"
        "   • Подробный анализ речи\n"
        "   • Рекомендации по улучшению\n\n"
        "<b>Команды:</b>\n"
        "/start - начать работу\n"
        "/help - эта справка\n"
        "/settings - настройки\n"
        "/delete_my_data - удалить мои данные"
    )


@router.message(Command("settings"))
async def cmd_settings(message: Message):
    """Handle /settings command."""
    await message.answer(
        "⚙️ <b>Настройки</b>\n\n"
        "Пока что доступны только базовые настройки.\n"
        "В будущих версиях вы сможете:\n"
        "• Выбрать язык анализа\n"
        "• Настроить чувствительность к паразитам\n"
        "• Выбрать формат отчёта"
    )


@router.message(Command("delete_my_data"))
async def cmd_delete_data(message: Message):
    """Handle /delete_my_data command."""
    user_id = message.from_user.id

    # Delete all audio files belonging to this user
    deleted = 0
    errors = 0
    for audio_file in AUDIO_STORAGE_PATH.glob(f"{user_id}_*"):
        try:
            audio_file.unlink()
            deleted += 1
        except Exception as e:
            logger.error(f"Failed to delete {audio_file}: {e}")
            errors += 1

    if errors:
        await message.answer(
            "⚠️ <b>Удаление данных</b>\n\n"
            f"Удалено файлов: {deleted}\n"
            f"Не удалось удалить: {errors}\n\n"
            "Обратитесь в поддержку, если проблема повторяется."
        )
    else:
        await message.answer(
            "✅ <b>Данные удалены</b>\n\n"
            f"Удалено аудиофайлов: {deleted}\n\n"
            "Все ваши данные удалены."
        )
