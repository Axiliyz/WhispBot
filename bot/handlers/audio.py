"""Audio message handlers for the bot."""
import asyncio
import functools
import logging
from aiogram import Router, F
from aiogram.types import Message
from pathlib import Path

from bot.config import MAX_AUDIO_DURATION, MAX_FILE_SIZE, AUDIO_STORAGE_PATH
from bot.services.transcription import transcribe_audio
from bot.services.analysis import analyze_speech, generate_recommendations
from bot.services.summary import generate_summary

router = Router()
logger = logging.getLogger(__name__)


@router.message(F.voice)
async def handle_voice(message: Message):
    """Handle voice messages."""
    await process_audio(message, message.voice)


@router.message(F.audio)
async def handle_audio(message: Message):
    """Handle audio files."""
    await process_audio(message, message.audio)


@router.message(F.document)
async def handle_document(message: Message):
    """Handle document files (audio)."""
    document = message.document

    # Check if it's an audio file
    audio_extensions = {'.mp3', '.wav', '.m4a', '.ogg', '.opus'}
    if document.file_name:
        file_ext = Path(document.file_name).suffix.lower()
        if file_ext in audio_extensions:
            await process_audio(message, document)
            return

    await message.answer("❌ Неподдерживаемый формат файла. Отправьте аудиофайл.")


async def process_audio(message: Message, audio_obj):
    """Process audio file or voice message."""
    try:
        # Check file size
        if audio_obj.file_size > MAX_FILE_SIZE:
            await message.answer(
                f"❌ Файл слишком большой. Максимальный размер: {MAX_FILE_SIZE // 1024 // 1024} МБ"
            )
            return

        # Check duration if available
        if hasattr(audio_obj, 'duration') and audio_obj.duration > MAX_AUDIO_DURATION:
            await message.answer(
                f"❌ Аудио слишком длинное. Максимальная длительность: {MAX_AUDIO_DURATION // 60} минут"
            )
            return

        # Send initial status
        status_message = await message.answer("📥 Файл получен, начинаю обработку...")

        # Download file
        file = await message.bot.get_file(audio_obj.file_id)
        # Preserve original extension so ffmpeg and audio analyzers work correctly
        if hasattr(audio_obj, 'file_name') and audio_obj.file_name:
            ext = Path(audio_obj.file_name).suffix.lower() or '.ogg'
        else:
            ext = '.ogg'
        file_path = AUDIO_STORAGE_PATH / f"{message.from_user.id}_{audio_obj.file_id}{ext}"

        await message.bot.download_file(file.file_path, file_path)
        logger.info(f"Downloaded audio file: {file_path}")

        # Update status
        await status_message.edit_text("🎙️ Выполняю расшифровку речи...")

        # Transcribe audio
        transcription_result = await transcribe_audio(file_path)

        if not transcription_result:
            await status_message.edit_text("❌ Ошибка при расшифровке аудио. Попробуйте ещё раз.")
            return

        # Update status
        await status_message.edit_text("📊 Анализирую речь...")

        # Analyze speech (CPU/IO-bound — run in thread pool to avoid blocking event loop)
        loop = asyncio.get_event_loop()
        analysis_result = await loop.run_in_executor(
            None,
            functools.partial(analyze_speech, transcription_result, audio_path=file_path)
        )

        # Send transcription
        await message.answer(
            f"📝 <b>Расшифровка:</b>\n\n{transcription_result.get('full_text', 'Нет текста')}"
        )

        # Generate and send AI summary
        await status_message.edit_text("🤖 Генерирую саммари...")
        summary_result = await generate_summary(transcription_result.get('full_text', ''))
        if summary_result:
            await send_summary(message, summary_result)

        # Send analysis
        await send_analysis_report(message, analysis_result)

        # Mark as done
        await status_message.edit_text("✅ Готово!")

        # Clean up file
        try:
            file_path.unlink()
        except Exception as e:
            logger.error(f"Failed to delete file {file_path}: {e}")

    except Exception as e:
        logger.error(f"Error processing audio: {e}", exc_info=True)
        await message.answer(
            "❌ Произошла ошибка при обработке аудио. Пожалуйста, попробуйте ещё раз."
        )


async def send_summary(message: Message, summary: dict):
    """Send AI-generated summary and key topics."""
    text = "🤖 <b>Саммари:</b>\n\n"
    text += summary["summary"]

    if summary.get("topics"):
        text += "\n\n🏷 <b>Ключевые темы:</b>\n"
        for topic in summary["topics"]:
            text += f"• {topic}\n"

    await message.answer(text)


async def send_analysis_report(message: Message, analysis: dict):
    """Send formatted analysis report."""
    report = "📊 <b>Анализ речи:</b>\n\n"

    # Speech rate
    if 'speech_rate' in analysis:
        rate = analysis['speech_rate']
        report += f"🗣️ <b>Скорость речи:</b> {rate['wpm']:.1f} слов/мин\n"
        report += f"   Активное время: {rate['active_time']:.1f} сек\n\n"

    # Pauses
    if 'pauses' in analysis:
        pauses = analysis['pauses']
        source_label = " (Silero VAD)" if pauses.get('source') == 'vad' else ""
        report += f"⏸️ <b>Паузы{source_label}:</b>\n"
        report += f"   Количество: {pauses['count']}\n"
        if pauses.get('speech_ratio'):
            speech_pct = pauses['speech_ratio'] * 100
            silence_pct = 100 - speech_pct
            report += f"   Речь / тишина: {speech_pct:.0f}% / {silence_pct:.0f}%\n"
        report += f"   Максимальная: {pauses['max']:.1f} сек\n"
        report += f"   Средняя: {pauses['avg']:.1f} сек\n"
        report += f"   Суммарно: {pauses['total']:.1f} сек\n\n"

    # Filler words
    if 'filler_words' in analysis:
        fillers = analysis['filler_words']
        report += f"🚫 <b>Слова-паразиты:</b> {fillers['total']}\n"
        report += f"   На 100 слов: {fillers['per_100']:.1f}\n"
        if fillers['top']:
            # Show all found filler words
            all_fillers = ", ".join([f"{w} ({c})" for w, c in fillers['top']])
            report += f"   Все: {all_fillers}\n\n"
        else:
            report += "\n"

    # Vocal fillers
    if 'vocal_fillers' in analysis:
        vocal = analysis['vocal_fillers']
        report += f"😓 <b>Заполнители пауз (эээ, ммм):</b> {vocal['total']}\n"
        if vocal['details']:
            # Show all found vocal fillers
            vocal_list = ", ".join([f"{v} ({c})" for v, c in vocal['details'].items()])
            report += f"   Все: {vocal_list}\n\n"
        else:
            report += "\n"

    # Pitch / Intonation
    if 'pitch' in analysis:
        p = analysis['pitch']
        report += f"🎵 <b>Интонация:</b>\n"
        report += f"   Средний тон: {p['mean_hz']} Гц ({p['pitch_label']})\n"
        report += f"   Диапазон: {p['range_semitones']} полутонов ({p['range_label']})\n"
        report += f"   Вариативность: {p['variability'] * 100:.0f}%\n\n"

    # Loudness
    if 'loudness' in analysis:
        ld = analysis['loudness']
        report += f"🔊 <b>Громкость:</b>\n"
        report += f"   Средняя: {ld['mean_db']} дБ ({ld['volume_label']})\n"
        report += f"   Динамический диапазон: {ld['dynamic_range_db']} дБ ({ld['dynamics_label']})\n"
        report += f"   Энергия к концу: {ld['fading_label']}\n\n"

    # Emotion
    if 'emotion' in analysis:
        em = analysis['emotion']
        top = em.get('top_emotion')
        if top:
            report += f"🧠 <b>Эмоциональный тон:</b>\n"
            report += f"   Преобладает: {top['emoji']} {top['label_ru']} ({top['score'] * 100:.0f}%)\n"
            # Show secondary emotions if score > 15%
            others = [e for e in em['all_emotions'][1:] if e['score'] > 0.15]
            if others:
                others_str = ", ".join(f"{e['emoji']} {e['label_ru']} {e['score']*100:.0f}%" for e in others)
                report += f"   Также: {others_str}\n"
            report += "\n"

    # Voice Quality
    if 'voice_quality' in analysis:
        vq = analysis['voice_quality']
        report += f"🎤 <b>Качество голоса:</b>\n"
        report += f"   Jitter: {vq['jitter_percent']}% ({vq['jitter_label']})\n"
        report += f"   Shimmer: {vq['shimmer_percent']}% ({vq['shimmer_label']})\n"
        report += f"   HNR: {vq['hnr_db']} дБ ({vq['hnr_label']})\n\n"
        report += f"   Уверенность: {vq['confidence_score']}/10\n"
        report += f"   {vq['confidence_description']}\n\n"

    # Monotony
    if 'monotony' in analysis:
        monotony = analysis['monotony']
        report += f"📈 <b>Монотонность:</b> {monotony['score']}/10\n"
        report += f"   {monotony['description']}\n"

    # Recommendations
    recommendations = generate_recommendations(analysis)
    report += "\n\n💡 <b>Рекомендации:</b>\n"
    for rec in recommendations:
        report += f"• {rec}\n"

    await message.answer(report)
