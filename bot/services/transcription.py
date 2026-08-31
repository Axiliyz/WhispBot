"""Audio transcription service using Google Gemini or Groq Whisper API."""
import asyncio
import logging
from pathlib import Path
import httpx
import json

from bot.config import (
    GOOGLE_API_KEY, GEMINI_MODEL,
    GROQ_API_KEY, GROQ_BASE_URL, WHISPER_MODEL,
    DEFAULT_LANGUAGE, TRANSCRIPTION_SERVICE
)

logger = logging.getLogger(__name__)


async def transcribe_audio(audio_path: Path) -> dict:
    """
    Transcribe audio file using selected service (Gemini or Whisper).

    Args:
        audio_path: Path to the audio file

    Returns:
        dict: Transcription result with full_text and segments
    """
    if TRANSCRIPTION_SERVICE == "gemini":
        return await transcribe_with_gemini(audio_path)
    else:
        return await transcribe_with_whisper(audio_path)


async def transcribe_with_gemini(audio_path: Path) -> dict:
    """
    Transcribe audio file using Google Gemini API.

    The google-generativeai SDK is synchronous, so we run it in a thread
    pool executor to avoid blocking the event loop.
    """
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _transcribe_gemini_sync, audio_path)


def _transcribe_gemini_sync(audio_path: Path) -> dict:
    """Synchronous Gemini transcription — called via run_in_executor."""
    try:
        import google.generativeai as genai

        logger.info(f"Transcribing audio file with Gemini: {audio_path}")
        logger.info(f"File size: {audio_path.stat().st_size} bytes")

        # Configure Gemini
        genai.configure(api_key=GOOGLE_API_KEY)
        model = genai.GenerativeModel(GEMINI_MODEL)

        # Upload audio file
        logger.info("Uploading audio file to Gemini...")
        audio_file = genai.upload_file(path=str(audio_path))
        logger.info(f"Audio uploaded: {audio_file.name}")

        # Prepare verbatim transcription prompt
        prompt = """Роль: Ты — скрупулезный расшифровщик аудиозаписей.

Задача: Сделай дословную (verbatim) транскрибацию этого аудио на русском языке.

Строгие правила:
1. Сохраняй ВСЁ: слова-паразиты (ну, вот, типа, как бы, короче), вводные слова, запинки, оговорки, повторы.
2. Сохраняй заполнители пауз: эээ, ммм, аааа, э-э-э, хм, эм, м-м.
3. Отмечай невербальные звуки в квадратных скобках: [смех], [вздох], [пауза], [кашель].
4. При смене говорящего указывай "Спикер 1:", "Спикер 2:" и т.д.
5. Не редактируй грамматику - если спикер говорит с ошибкой, запиши так, как было сказано.

ВАЖНО: Верни результат СТРОГО в JSON формате без markdown оформления:
{
  "duration_sec": <длительность в секундах>,
  "language": "ru",
  "segments": [
    {
      "start_sec": <начало в секундах>,
      "end_sec": <конец в секундах>,
      "speaker": "Спикер 1",
      "text": "<текст сегмента с паразитами и запинками>"
    }
  ],
  "full_text": "<весь текст целиком>"
}

Верни ТОЛЬКО JSON, без объяснений и markdown."""

        # Generate transcription
        logger.info(f"Generating transcription with model: {GEMINI_MODEL}")
        response = model.generate_content([audio_file, prompt])

        logger.info(f"Gemini response received: {len(response.text)} characters")
        logger.info(f"Raw response: {response.text[:300]}...")

        # Parse JSON response
        result_text = response.text.strip()

        # Remove markdown code blocks if present
        if "```json" in result_text:
            start = result_text.find("```json") + 7
            end = result_text.find("```", start)
            result_text = result_text[start:end].strip()
        elif "```" in result_text:
            start = result_text.find("```") + 3
            end = result_text.find("```", start)
            result_text = result_text[start:end].strip()

        try:
            transcription_result = json.loads(result_text)
            logger.info(f"Successfully parsed JSON with {len(transcription_result.get('segments', []))} segments")

            # Delete uploaded file
            genai.delete_file(audio_file.name)

            return transcription_result
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON: {e}")
            logger.error(f"Attempted to parse: {result_text[:500]}...")

            # Fallback: return plain text
            return {
                "duration_sec": 0,
                "language": "ru",
                "segments": [],
                "full_text": result_text
            }

    except Exception as e:
        logger.error(f"Error transcribing audio with Gemini: {e}", exc_info=True)
        return None


async def transcribe_with_whisper(audio_path: Path) -> dict:
    """
    Transcribe audio file using Whisper through Groq API.

    Args:
        audio_path: Path to the audio file

    Returns:
        dict: Transcription result with full_text and segments
    """
    try:
        logger.info(f"Transcribing audio file with Whisper: {audio_path}")
        logger.info(f"File size: {audio_path.stat().st_size} bytes")

        # Prepare multipart form data for Whisper API
        with open(audio_path, "rb") as audio_file:
            files = {
                "file": (audio_path.name, audio_file, "audio/ogg"),
            }
            data = {
                "model": WHISPER_MODEL,
                "language": DEFAULT_LANGUAGE,
                "response_format": "verbose_json",  # Get timestamps
                "prompt": "Транскрибируй дословно (verbatim), сохраняя все звуки: эээ, ммм, аааа, э-э-э, хм, ну, вот, типа, как бы. Отмечай паузы как [пауза], кашель как [кашель], смех как [смех].",
                "temperature": 0.0,  # Более точная транскрипция
            }

            headers = {
                "Authorization": f"Bearer {GROQ_API_KEY}",
            }

            logger.info(f"Sending request to Groq Whisper API with model: {WHISPER_MODEL}")

            async with httpx.AsyncClient(timeout=120.0) as client:
                response = await client.post(
                    f"{GROQ_BASE_URL}/audio/transcriptions",
                    headers=headers,
                    files=files,
                    data=data,
                )

                logger.info(f"Groq API response status: {response.status_code}")

                if response.status_code != 200:
                    logger.error(f"Groq API error: {response.text}")
                    return None

                result = response.json()

        logger.info(f"Transcription completed: {len(result.get('text', ''))} characters")
        logger.info(f"Raw API response text: {result.get('text', '')[:200]}...")
        logger.info(f"Number of segments: {len(result.get('segments', []))}")

        # Convert Whisper response to our format
        transcription_result = {
            "duration_sec": result.get("duration", 0),
            "language": result.get("language", DEFAULT_LANGUAGE),
            "segments": [],
            "full_text": result.get("text", "").strip()
        }

        # Convert segments if available
        if "segments" in result:
            previous_end = 0
            for i, seg in enumerate(result["segments"]):
                start = seg.get("start", 0)
                end = seg.get("end", 0)
                text = seg.get("text", "").strip()

                logger.info(f"Segment {i}: {start:.2f}s - {end:.2f}s | Text: {text}")

                # Detect pauses between segments (longer than 0.5 seconds)
                if i > 0 and start - previous_end > 0.5:
                    pause_duration = start - previous_end
                    logger.info(f"Detected pause: {pause_duration:.1f}s between segments {i-1} and {i}")
                    # Add pause marker to previous segment's text
                    if transcription_result["segments"]:
                        transcription_result["segments"][-1]["text"] += f" [пауза {pause_duration:.1f}с]"

                transcription_result["segments"].append({
                    "start_sec": start,
                    "end_sec": end,
                    "speaker": "S1",  # Whisper doesn't do speaker diarization
                    "text": text
                })

                previous_end = end

            # Rebuild full_text with pause markers
            transcription_result["full_text"] = " ".join([seg["text"] for seg in transcription_result["segments"]])

        logger.info(f"Parsed {len(transcription_result['segments'])} segments")
        return transcription_result

    except Exception as e:
        logger.error(f"Error transcribing audio with Whisper: {e}", exc_info=True)
        return None
