"""Tests for speech analysis service."""
import pytest
import tempfile
from pathlib import Path
from bot.services.analysis import (
    analyze_speech,
    calculate_speech_rate,
    analyze_pauses,
    analyze_filler_words,
    analyze_vocal_fillers,
    analyze_monotony
)
from bot.services.audio_analysis import (
    analyze_pitch,
    analyze_vad,
    analyze_voice_quality,
    analyze_loudness,
    analyze_emotion,
    _EMOTION_LABELS_RU,
    _hz_to_semitones,
    _pitch_monotony_score,
    _interpret_pitch,
    _interpret_range,
    _interpret_jitter,
    _interpret_shimmer,
    _interpret_hnr,
    _calculate_confidence_score,
    _interpret_volume,
    _interpret_dynamics,
    _interpret_fading,
)


def test_calculate_speech_rate():
    """Test speech rate calculation."""
    full_text = "Привет это тест. Всего пять слов здесь."
    segments = [
        {"start_sec": 0.0, "end_sec": 3.0, "text": "Привет это тест."},
        {"start_sec": 3.5, "end_sec": 6.0, "text": "Всего пять слов здесь."}
    ]
    duration = 6.0

    result = calculate_speech_rate(full_text, segments, duration)

    assert result['word_count'] == 7
    assert result['active_time'] == 5.5  # 3.0 + 2.5
    assert result['wpm'] > 0


def test_analyze_pauses():
    """Test pause analysis."""
    segments = [
        {"start_sec": 0.0, "end_sec": 3.0, "text": "Первый сегмент"},
        {"start_sec": 4.0, "end_sec": 6.0, "text": "Второй сегмент [пауза]"},
        {"start_sec": 6.2, "end_sec": 9.0, "text": "Третий сегмент"}
    ]

    result = analyze_pauses(segments)

    assert result['count'] >= 1  # At least one pause detected
    assert result['max'] >= 1.0
    assert result['total'] > 0


def test_analyze_filler_words():
    """Test filler word detection."""
    text = "Ну вот, это типа тест. Короче, значит, так."

    result = analyze_filler_words(text)

    assert result['total'] >= 5  # ну, вот, типа, короче, значит
    assert result['per_100'] > 0
    assert len(result['top']) > 0


def test_analyze_vocal_fillers():
    """Test vocal filler detection."""
    text = "Это э-э-э тест, ммм, значит эээ работает."

    result = analyze_vocal_fillers(text)

    assert result['total'] > 0


def test_analyze_monotony():
    """Test monotony analysis."""
    segments = [
        {"start_sec": 0.0, "end_sec": 2.0, "text": "Короткий"},
        {"start_sec": 2.5, "end_sec": 8.0, "text": "Длинный сегмент"},
        {"start_sec": 8.5, "end_sec": 10.0, "text": "Средний"}
    ]
    pauses = {"count": 2, "max": 1.5, "avg": 1.0, "total": 2.0}

    result = analyze_monotony(segments, pauses)

    assert 1 <= result['score'] <= 10
    assert 'description' in result


def test_full_analysis():
    """Test complete speech analysis without audio file."""
    transcription = {
        "duration_sec": 20,
        "language": "ru",
        "segments": [
            {
                "start_sec": 0.0,
                "end_sec": 5.0,
                "speaker": "S1",
                "text": "Ну вот, это типа тест, ээээ, бота."
            },
            {
                "start_sec": 6.0,
                "end_sec": 12.0,
                "speaker": "S1",
                "text": "Короче, значит, давайте проверим [пауза] результаты."
            }
        ],
        "full_text": "Ну вот, это типа тест, ээээ, бота. Короче, значит, давайте проверим [пауза] результаты."
    }

    result = analyze_speech(transcription)

    assert 'speech_rate' in result
    assert 'pauses' in result
    assert 'filler_words' in result
    assert 'vocal_fillers' in result
    assert 'monotony' in result
    assert result['monotony']['source'] == 'text'
    assert 'pitch' not in result  # No audio file provided

    assert result['speech_rate']['word_count'] > 0
    assert result['filler_words']['total'] > 0


# --- Pitch analysis unit tests ---

def test_hz_to_semitones():
    """Test Hz to semitones conversion."""
    # Octave = 12 semitones
    assert abs(_hz_to_semitones(100, 200) - 12.0) < 0.01
    # Same frequency = 0 semitones
    assert _hz_to_semitones(150, 150) == 0.0
    # Edge case
    assert _hz_to_semitones(0, 100) == 0.0


def test_pitch_monotony_score():
    """Test pitch-based monotony scoring."""
    # Very expressive
    score, desc = _pitch_monotony_score(0.30, 14)
    assert score <= 2

    # Monotone
    score, desc = _pitch_monotony_score(0.05, 3)
    assert score >= 9


def test_interpret_pitch():
    """Test pitch level interpretation."""
    assert _interpret_pitch(90) == "низкий"
    assert _interpret_pitch(180) == "средний"
    assert _interpret_pitch(300) == "высокий"


def test_interpret_range():
    """Test pitch range interpretation."""
    assert _interpret_range(3) == "очень узкий"
    assert _interpret_range(10) == "нормальный"
    assert _interpret_range(20) == "очень широкий"


def test_analyze_pitch_with_wav():
    """Test pitch analysis with a generated sine wave WAV file."""
    try:
        import numpy as np
        import wave
        import struct
    except ImportError:
        pytest.skip("numpy not installed")

    # Generate a 1-second sine wave at 200 Hz (typical male pitch)
    sample_rate = 16000
    duration = 1.0
    freq = 200.0
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    samples = (np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)

    # Write to temp WAV file
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
        wav_path = Path(f.name)
        with wave.open(f.name, 'w') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(samples.tobytes())

    try:
        result = analyze_pitch(wav_path)

        if result is None:
            pytest.skip("parselmouth not available")

        # A pure 200 Hz sine should give mean pitch close to 200
        assert 180 < result['mean_hz'] < 220
        # Pure sine = very low variability
        assert result['variability'] < 0.05
        assert result['monotony_score'] >= 7  # Should be monotone
    finally:
        wav_path.unlink(missing_ok=True)


def test_analyze_pitch_nonexistent_file():
    """Test pitch analysis gracefully handles missing files."""
    result = analyze_pitch(Path("/nonexistent/audio.wav"))
    assert result is None


# --- VAD analysis tests ---

def test_analyze_vad_with_synthetic_audio():
    """Test VAD analysis with synthetic audio (speech + silence)."""
    try:
        import numpy as np
        import wave
    except ImportError:
        pytest.skip("numpy not installed")

    # Generate synthetic audio: 1s speech, 0.5s silence, 1s speech
    sample_rate = 16000
    freq = 200.0  # Hz

    # Speech segment 1 (0-1s)
    t1 = np.linspace(0, 1, sample_rate, endpoint=False)
    speech1 = (np.sin(2 * np.pi * freq * t1) * 32767).astype(np.int16)

    # Silence (1-1.5s)
    silence = np.zeros(sample_rate // 2, dtype=np.int16)

    # Speech segment 2 (1.5-2.5s)
    t2 = np.linspace(0, 1, sample_rate, endpoint=False)
    speech2 = (np.sin(2 * np.pi * freq * t2) * 32767).astype(np.int16)

    # Combine
    audio = np.concatenate([speech1, silence, speech2])

    # Write to temp WAV
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
        wav_path = Path(f.name)
        with wave.open(f.name, 'w') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(audio.tobytes())

    try:
        result = analyze_vad(wav_path)

        if result is None:
            pytest.skip("torch/torchaudio not available")

        # Silero does not classify a pure tone as speech, so only the shape of the result is checked
        assert result['total_duration'] == pytest.approx(2.5, abs=0.05)
        assert result['total_speech_time'] <= result['total_duration']
        assert 0 <= result['speech_ratio'] <= 1
        assert result['pause_count'] == len(result['pauses'])

    finally:
        wav_path.unlink(missing_ok=True)


def test_analyze_vad_nonexistent_file():
    """Test VAD analysis gracefully handles missing files."""
    result = analyze_vad(Path("/nonexistent/audio.wav"))
    assert result is None


def test_analyze_pauses_with_vad():
    """Test pause analysis prefers VAD data when available."""
    segments = [
        {"start_sec": 0.0, "end_sec": 3.0, "text": "Первый"},
        {"start_sec": 4.0, "end_sec": 6.0, "text": "Второй"}
    ]

    vad_data = {
        'pauses': [1.5, 0.8, 0.6],
        'speech_ratio': 0.7,
        'total_speech_time': 5.0,
    }

    result = analyze_pauses(segments, vad_data=vad_data)

    assert result['count'] == 3
    assert result['source'] == 'vad'
    assert result['speech_ratio'] == 0.7
    assert result['max'] == 1.5


def test_calculate_speech_rate_with_vad():
    """Test speech rate calculation uses VAD timing when available."""
    full_text = "Привет это тест. Всего пять слов здесь."
    segments = [
        {"start_sec": 0.0, "end_sec": 3.0, "text": "Привет это тест."},
        {"start_sec": 3.5, "end_sec": 6.0, "text": "Всего пять слов здесь."}
    ]
    duration = 6.0

    vad_data = {
        'total_speech_time': 5.0,  # More precise than segment sum
    }

    result = calculate_speech_rate(full_text, segments, duration, vad_data=vad_data)

    assert result['active_time'] == 5.0  # From VAD, not segments
    assert result['word_count'] == 7
    assert result['wpm'] > 0


# --- Voice quality analysis tests ---

def test_interpret_jitter():
    """Test jitter interpretation."""
    assert _interpret_jitter(0.5) == "отлично"
    assert _interpret_jitter(1.5) == "норма"
    assert _interpret_jitter(2.5) == "высокий"


def test_interpret_shimmer():
    """Test shimmer interpretation."""
    assert _interpret_shimmer(2.0) == "отлично"
    assert _interpret_shimmer(4.0) == "норма"
    assert _interpret_shimmer(6.0) == "высокий"


def test_interpret_hnr():
    """Test HNR interpretation."""
    assert _interpret_hnr(25) == "отлично"
    assert _interpret_hnr(18) == "норма"
    assert _interpret_hnr(12) == "низкий"


def test_calculate_confidence_score():
    """Test confidence score calculation."""
    # All metrics excellent
    score, desc = _calculate_confidence_score(0.8, 2.5, 22)
    assert score == 10

    # All metrics normal
    score, desc = _calculate_confidence_score(1.5, 4.0, 18)
    assert score == 8

    # One problem (high jitter)
    score, desc = _calculate_confidence_score(2.5, 3.0, 20)
    assert score == 6
    assert "дрожь" in desc

    # Multiple problems
    score, desc = _calculate_confidence_score(3.0, 6.0, 12)
    assert score == 3


def test_analyze_voice_quality_with_wav():
    """Test voice quality analysis with synthetic WAV."""
    try:
        import numpy as np
        import wave
    except ImportError:
        pytest.skip("numpy not installed")

    # Generate a clean 200Hz sine wave (1 second)
    sample_rate = 16000
    freq = 200.0
    t = np.linspace(0, 1, sample_rate, endpoint=False)
    samples = (np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)

    # Write to temp WAV
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
        wav_path = Path(f.name)
        with wave.open(f.name, 'w') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(samples.tobytes())

    try:
        result = analyze_voice_quality(wav_path)

        if result is None:
            pytest.skip("parselmouth not available")

        # Pure sine should have very low jitter/shimmer
        assert result['jitter_percent'] < 2.0
        assert result['shimmer_percent'] < 5.0
        # HNR should be high for clean signal
        assert result['hnr_db'] > 10
        # Confidence should be reasonable
        assert 1 <= result['confidence_score'] <= 10

    finally:
        wav_path.unlink(missing_ok=True)


def test_analyze_voice_quality_nonexistent_file():
    """Test voice quality analysis gracefully handles missing files."""
    result = analyze_voice_quality(Path("/nonexistent/audio.wav"))
    assert result is None


# --- Loudness analysis tests ---

def test_interpret_volume():
    """Test volume level interpretation."""
    assert _interpret_volume(45) == "тихо"
    assert _interpret_volume(55) == "ниже среднего"
    assert _interpret_volume(65) == "нормально"
    assert _interpret_volume(75) == "громко"
    assert _interpret_volume(85) == "очень громко"


def test_interpret_dynamics():
    """Test dynamic range interpretation."""
    assert _interpret_dynamics(5) == "плоский"
    assert _interpret_dynamics(15) == "узкий"
    assert _interpret_dynamics(25) == "нормальный"
    assert _interpret_dynamics(35) == "широкий"


def test_interpret_fading():
    """Test fading interpretation."""
    assert _interpret_fading(6) == "заметное затухание к концу"
    assert _interpret_fading(3) == "небольшое затухание"
    assert _interpret_fading(0) == "стабильно"
    assert _interpret_fading(-3) == "нарастание к концу"


def test_analyze_loudness_with_wav():
    """Test loudness analysis with synthetic WAV."""
    try:
        import numpy as np
        import wave
    except ImportError:
        pytest.skip("numpy not installed")

    # Generate a loud 200Hz sine wave (1 second)
    sample_rate = 16000
    freq = 200.0
    t = np.linspace(0, 1, sample_rate, endpoint=False)
    samples = (np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)

    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
        wav_path = Path(f.name)
        with wave.open(f.name, 'w') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(samples.tobytes())

    try:
        result = analyze_loudness(wav_path)

        if result is None:
            pytest.skip("parselmouth not available")

        assert result['mean_db'] > 0
        assert result['dynamic_range_db'] >= 0
        assert result['volume_label'] in ("тихо", "ниже среднего", "нормально", "громко", "очень громко")

    finally:
        wav_path.unlink(missing_ok=True)


def test_analyze_loudness_nonexistent_file():
    """Test loudness analysis gracefully handles missing files."""
    result = analyze_loudness(Path("/nonexistent/audio.wav"))
    assert result is None


# --- Emotion analysis tests ---

def test_emotion_labels_mapping():
    """Test that emotion label mapping covers key emotions."""
    assert 'neutral' in _EMOTION_LABELS_RU
    assert 'happy' in _EMOTION_LABELS_RU
    assert 'angry' in _EMOTION_LABELS_RU
    assert 'sad' in _EMOTION_LABELS_RU
    # Each entry has (russian_label, emoji)
    label_ru, emoji = _EMOTION_LABELS_RU['neutral']
    assert isinstance(label_ru, str) and len(label_ru) > 0
    assert isinstance(emoji, str) and len(emoji) > 0


def test_analyze_emotion_nonexistent_file():
    """Test emotion analysis gracefully handles missing files."""
    result = analyze_emotion(Path("/nonexistent/audio.wav"))
    assert result is None


def test_analyze_emotion_with_wav():
    """Test emotion analysis returns expected structure."""
    try:
        import numpy as np
        import wave
    except ImportError:
        pytest.skip("numpy not installed")

    # Generate 3-second sine wave (model needs some audio to work with)
    sample_rate = 16000
    freq = 200.0
    t = np.linspace(0, 3, sample_rate * 3, endpoint=False)
    samples = (np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)

    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
        wav_path = Path(f.name)
        with wave.open(f.name, 'w') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(samples.tobytes())

    try:
        result = analyze_emotion(wav_path)

        if result is None:
            pytest.skip("transformers not available or model download failed")

        assert 'top_emotion' in result
        assert 'all_emotions' in result
        assert result['top_emotion'] is not None

        top = result['top_emotion']
        assert 'label_en' in top
        assert 'label_ru' in top
        assert 'emoji' in top
        assert 0.0 <= top['score'] <= 1.0

        # Scores sum close to 1.0
        total_score = sum(e['score'] for e in result['all_emotions'])
        assert total_score <= 1.05  # Allow small rounding error

    finally:
        wav_path.unlink(missing_ok=True)
