"""AI-powered speech summarization using Google Gemini."""

import asyncio
import json
import logging

from bot.config import GEMINI_MODEL, GOOGLE_API_KEY

logger = logging.getLogger(__name__)


async def generate_summary(text: str) -> dict | None:
    """
    Generate a summary and extract key topics from transcription text.

    Uses Gemini text-only API (no audio upload needed — fast and cheap).
    Returns None if API is unavailable or text is too short.

    Args:
        text: Verbatim transcription text (with filler words etc.)

    Returns:
        dict with 'summary' (str) and 'topics' (list[str]), or None on failure
    """
    if not GOOGLE_API_KEY:
        return None

    # Skip very short texts
    if len(text.split()) < 20:
        return None

    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _generate_summary_sync, text)


def _generate_summary_sync(text: str) -> dict | None:
    """Synchronous Gemini text call — run via run_in_executor."""
    try:
        import google.generativeai as genai

        genai.configure(api_key=GOOGLE_API_KEY)
        model = genai.GenerativeModel(GEMINI_MODEL)

        prompt = f"""Ты — аналитик речи. Тебе дан дословный текст аудиозаписи (со словами-паразитами, оговорками, паузами).

Задача:
1. Напиши краткое саммари (2–4 предложения) — о чём говорилось, без упоминания слов-паразитов
2. Выдели 3–7 ключевых тем или понятий, которые поднимались в речи

Верни СТРОГО в JSON без markdown:
{{
  "summary": "...",
  "topics": ["тема 1", "тема 2", ...]
}}

Текст записи:
{text}"""

        response = model.generate_content(prompt)
        result_text = response.text.strip()

        # Strip markdown code blocks if present
        if "```json" in result_text:
            start = result_text.find("```json") + 7
            end = result_text.find("```", start)
            result_text = result_text[start:end].strip()
        elif "```" in result_text:
            start = result_text.find("```") + 3
            end = result_text.find("```", start)
            result_text = result_text[start:end].strip()

        data = json.loads(result_text)

        summary = data.get("summary", "").strip()
        topics = [t.strip() for t in data.get("topics", []) if t.strip()]

        if not summary:
            return None

        return {"summary": summary, "topics": topics}

    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse summary JSON: {e}")
        return None
    except Exception as e:
        logger.error(f"Error generating summary: {e}", exc_info=True)
        return None
