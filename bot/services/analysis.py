"""Speech analysis service."""
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from bot.services.audio_analysis import analyze_pitch, analyze_vad, analyze_voice_quality, analyze_loudness, analyze_emotion


# Dictionary of filler words (слова-паразиты)
FILLER_WORDS = {
    'ну', 'вот', 'типа', 'как бы', 'короче', 'значит', 'реально',
    'просто', 'прям', 'буквально', 'вообще', 'практически',
    'собственно', 'допустим', 'например', 'кстати', 'кароче',
    'блин', 'слушай', 'смотри', 'понимаешь', 'знаешь'
}

# Dictionary of vocal fillers (заполнители пауз)
VOCAL_FILLERS = {
    'э', 'эээ', 'э-э', 'эм', 'мм', 'ммм', 'м-м', 'эээм',
    'ааа', 'ну-у', 'та-ак', 'так-так'
}


def analyze_speech(transcription: dict, audio_path: Optional[Path] = None) -> dict:
    """
    Analyze speech quality from transcription and optionally from audio signal.

    Args:
        transcription: Transcription result from transcribe_audio()
        audio_path: Optional path to audio file for pitch analysis

    Returns:
        dict: Analysis results with metrics
    """
    full_text = transcription.get('full_text', '')
    segments = transcription.get('segments', [])
    duration = transcription.get('duration_sec', 0)

    # Audio signal analysis (if available)
    pitch_data = None
    vad_data = None
    voice_quality_data = None
    loudness_data = None
    emotion_data = None
    if audio_path and audio_path.exists():
        pitch_data = analyze_pitch(audio_path)
        vad_data = analyze_vad(audio_path)
        voice_quality_data = analyze_voice_quality(audio_path)
        loudness_data = analyze_loudness(audio_path)
        emotion_data = analyze_emotion(audio_path)

    # Calculate text-based metrics
    speech_rate = calculate_speech_rate(full_text, segments, duration, vad_data=vad_data)
    pauses = analyze_pauses(segments, vad_data=vad_data)
    filler_words = analyze_filler_words(full_text)
    vocal_fillers = analyze_vocal_fillers(full_text)

    # Monotony: prefer pitch-based if available, fallback to text heuristic
    if pitch_data:
        monotony = {
            'score': pitch_data['monotony_score'],
            'description': pitch_data['monotony_description'],
            'source': 'pitch',
        }
    else:
        monotony = analyze_monotony(segments, pauses)
        monotony['source'] = 'text'

    result = {
        'speech_rate': speech_rate,
        'pauses': pauses,
        'filler_words': filler_words,
        'vocal_fillers': vocal_fillers,
        'monotony': monotony,
    }

    if pitch_data:
        result['pitch'] = pitch_data

    if vad_data:
        result['vad'] = vad_data

    if voice_quality_data:
        result['voice_quality'] = voice_quality_data

    if loudness_data:
        result['loudness'] = loudness_data

    if emotion_data:
        result['emotion'] = emotion_data

    return result


def calculate_speech_rate(full_text: str, segments: List[dict], duration: float, vad_data: Optional[dict] = None) -> dict:
    """
    Calculate words per minute (WPM).

    If vad_data provided, uses precise VAD speech time.
    Otherwise uses transcription segment timestamps.
    """
    # Remove non-verbal markers
    text_clean = re.sub(r'\[.*?\]', '', full_text)

    # Count words
    words = text_clean.split()
    word_count = len(words)

    # Get active speech time
    if vad_data and 'total_speech_time' in vad_data:
        # Use precise VAD timing
        active_time = vad_data['total_speech_time']
    else:
        # Fallback: sum segment durations
        active_time = 0
        for segment in segments:
            active_time += segment.get('end_sec', 0) - segment.get('start_sec', 0)

    # Calculate WPM
    wpm = (word_count / active_time * 60) if active_time > 0 else 0

    return {
        'word_count': word_count,
        'active_time': active_time,
        'total_duration': duration,
        'wpm': wpm
    }


def analyze_pauses(segments: List[dict], vad_data: Optional[dict] = None) -> dict:
    """
    Analyze pauses between segments.

    If vad_data is provided, uses precise Silero VAD pauses.
    Otherwise falls back to transcription timestamps.
    """
    # If VAD data available, use it (more precise)
    if vad_data and vad_data.get('pauses'):
        pauses = vad_data['pauses']
        return {
            'count': len(pauses),
            'max': max(pauses) if pauses else 0,
            'avg': sum(pauses) / len(pauses) if pauses else 0,
            'total': sum(pauses),
            'source': 'vad',
            'speech_ratio': vad_data.get('speech_ratio', 0),
        }

    # Fallback: use transcription timestamps
    pauses = []

    # Find pauses between segments (> 0.5 sec)
    for i in range(len(segments) - 1):
        pause_duration = segments[i + 1]['start_sec'] - segments[i]['end_sec']
        if pause_duration > 0.5:
            pauses.append(pause_duration)

    # Also count [пауза] markers in text
    for segment in segments:
        text = segment.get('text', '')
        pause_count = text.lower().count('[пауза]')
        # Estimate 1 second per [пауза] marker
        pauses.extend([1.0] * pause_count)

    if not pauses:
        return {
            'count': 0,
            'max': 0,
            'avg': 0,
            'total': 0,
            'source': 'transcription',
        }

    return {
        'count': len(pauses),
        'max': max(pauses),
        'avg': sum(pauses) / len(pauses),
        'total': sum(pauses),
        'source': 'transcription',
    }


def analyze_filler_words(text: str) -> dict:
    """Analyze filler words (слова-паразиты)."""
    text_lower = text.lower()

    # Remove non-verbal markers
    text_clean = re.sub(r'\[.*?\]', '', text_lower)

    # Count total words
    words = text_clean.split()
    total_words = len(words)

    # Count filler words
    filler_counts = {}
    total_fillers = 0

    for filler in FILLER_WORDS:
        # Use word boundaries to avoid partial matches
        pattern = r'\b' + re.escape(filler) + r'\b'
        count = len(re.findall(pattern, text_clean))
        if count > 0:
            filler_counts[filler] = count
            total_fillers += count

    # Sort by frequency
    top_fillers = sorted(filler_counts.items(), key=lambda x: x[1], reverse=True)

    # Calculate per 100 words
    per_100 = (total_fillers / total_words * 100) if total_words > 0 else 0

    return {
        'total': total_fillers,
        'per_100': per_100,
        'top': top_fillers,
        'details': filler_counts
    }


def analyze_vocal_fillers(text: str) -> dict:
    """Analyze vocal fillers (эээ, ммм)."""
    text_lower = text.lower()

    # Remove non-verbal markers
    text_clean = re.sub(r'\[.*?\]', '', text_lower)

    # Count vocal fillers
    vocal_counts = {}
    total_vocal = 0

    for vocal in VOCAL_FILLERS:
        pattern = r'\b' + re.escape(vocal) + r'\b'
        count = len(re.findall(pattern, text_clean))
        if count > 0:
            vocal_counts[vocal] = count
            total_vocal += count

    return {
        'total': total_vocal,
        'details': vocal_counts
    }


def analyze_monotony(segments: List[dict], pauses: dict) -> dict:
    """
    Analyze speech monotony using text-based heuristics.
    Score from 1-10 (1 = varied, 10 = monotonous)
    """
    if not segments:
        return {'score': 5, 'description': 'Недостаточно данных'}

    # Calculate segment length variation
    segment_lengths = [s['end_sec'] - s['start_sec'] for s in segments]
    avg_length = sum(segment_lengths) / len(segment_lengths)

    # Calculate variation coefficient
    variance = sum((x - avg_length) ** 2 for x in segment_lengths) / len(segment_lengths)
    std_dev = variance ** 0.5
    cv = (std_dev / avg_length) if avg_length > 0 else 0

    # High coefficient = more variation = less monotonous
    # Low coefficient = less variation = more monotonous

    # Score calculation (inverted: high variation = low monotony score)
    if cv > 0.5:
        score = 3
        description = "Хорошее разнообразие темпа речи"
    elif cv > 0.3:
        score = 5
        description = "Умеренное разнообразие"
    elif cv > 0.15:
        score = 7
        description = "Немного монотонно"
    else:
        score = 9
        description = "Очень монотонная речь"

    # Adjust based on pauses
    if pauses['count'] < 2:
        score += 1
        description += ", мало пауз"

    return {
        'score': min(score, 10),
        'description': description,
        'coefficient_variation': cv
    }


def generate_recommendations(analysis: dict) -> list:
    """
    Generate personalized speech improvement recommendations.

    Returns a list of recommendation strings based on analysis metrics.
    Empty list means all metrics are within normal range.
    """
    recommendations = []

    # Speech rate
    if 'speech_rate' in analysis:
        wpm = analysis['speech_rate'].get('wpm', 0)
        if wpm > 0:
            if wpm < 100:
                recommendations.append(
                    f"🐢 Темп речи очень медленный ({wpm:.0f} сл/мин). Стремись к 120–160 сл/мин."
                )
            elif wpm < 120:
                recommendations.append(
                    "🕐 Темп немного ниже нормы. Попробуй ускориться до 130 сл/мин."
                )
            elif wpm > 200:
                recommendations.append(
                    f"🏃 Слишком быстрая речь ({wpm:.0f} сл/мин). Делай паузы и замедлись до 130–160 сл/мин."
                )
            elif wpm > 160:
                recommendations.append(
                    "⚡ Темп чуть выше нормы. Замедлись, чтобы слушатели успевали."
                )

    # Filler words
    if 'filler_words' in analysis:
        per_100 = analysis['filler_words'].get('per_100', 0)
        if per_100 >= 15:
            recommendations.append(
                "🚨 Критичное количество паразитов. Ежедневно читай вслух без паразитов 5–10 минут."
            )
        elif per_100 >= 7:
            recommendations.append(
                f"⚠️ Много слов-паразитов ({per_100:.1f} на 100 слов). Делай паузу вместо них."
            )
        elif per_100 >= 3:
            recommendations.append(
                f"🔄 Умеренное количество паразитов ({per_100:.1f} на 100 слов). Фиксируй их осознанно."
            )

    # Vocal fillers (эканье)
    if 'vocal_fillers' in analysis:
        total_vocal = analysis['vocal_fillers'].get('total', 0)
        if total_vocal > 8:
            recommendations.append(
                f"🔇 Частое эканье ({total_vocal} раз). Говори медленнее и делай паузы вместо «эм»/«мм»."
            )
        elif total_vocal >= 3:
            recommendations.append(
                "💭 Умеренное эканье. Замени «эм» на секундную паузу — звучит увереннее."
            )

    # Pauses
    if 'pauses' in analysis:
        pauses = analysis['pauses']
        if pauses.get('max', 0) > 5.0:
            recommendations.append(
                f"⏸ Слишком длинные паузы (макс. {pauses['max']:.1f} с). Допустимо 2–3 сек."
            )
        speech_ratio = pauses.get('speech_ratio')
        if speech_ratio is not None:
            if speech_ratio < 0.5:
                recommendations.append(
                    "🔕 Много пауз — речь кажется прерывистой. Говори увереннее."
                )
            elif speech_ratio > 0.88:
                recommendations.append(
                    "📢 Почти нет пауз — дай слушателю время осмыслить сказанное."
                )

    # Monotony
    if 'monotony' in analysis:
        score = analysis['monotony'].get('score', 0)
        if score >= 9:
            recommendations.append(
                "😶 Очень монотонная речь. Читай стихи вслух, тренируй диапазон голоса."
            )
        elif score >= 7:
            recommendations.append(
                "😐 Речь достаточно монотонна. Варьируй темп и интонацию в ключевых местах."
            )
        elif score >= 5:
            recommendations.append(
                "📊 Умеренная монотонность. Выделяй ключевые слова голосом."
            )

    # Voice quality
    if 'voice_quality' in analysis:
        confidence = analysis['voice_quality'].get('confidence_score', 0)
        if confidence < 5.5:
            recommendations.append(
                "⚕️ Заметные нарушения голоса (хрипота/дрожь). Рекомендуется работа с тренером."
            )
        elif confidence < 7.5:
            recommendations.append(
                "🎙 Небольшие проблемы с голосом. Проверь осанку и дыхание при записи."
            )

    if not recommendations:
        recommendations.append("✅ Речь в норме по всем показателям. Так держать!")

    return recommendations
