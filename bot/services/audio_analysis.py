"""Audio signal analysis service — pitch (F0) extraction and interpretation."""
import logging
import math
import tempfile
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def analyze_pitch(audio_path: Path) -> Optional[dict]:
    """
    Analyze pitch (fundamental frequency F0) from audio file.

    Uses parselmouth (Praat wrapper) to extract pitch contour
    and compute intonation metrics.

    Args:
        audio_path: Path to audio file (ogg, mp3, wav, etc.)

    Returns:
        dict with pitch metrics or None if analysis fails
    """
    try:
        import parselmouth
        import numpy as np
    except ImportError:
        logger.warning("parselmouth or numpy not installed, skipping pitch analysis")
        return None

    wav_path = None
    try:
        # Convert to WAV if needed (parselmouth reads WAV natively)
        wav_path = _convert_to_wav(audio_path)
        if wav_path is None:
            return None

        # Load audio
        sound = parselmouth.Sound(str(wav_path))

        # Extract pitch (75-500 Hz range covers most human voices)
        pitch = sound.to_pitch(time_step=0.01, pitch_floor=75.0, pitch_ceiling=500.0)
        pitch_values = pitch.selected_array['frequency']

        # Filter out unvoiced frames (0 Hz)
        voiced = pitch_values[pitch_values > 0]

        if len(voiced) < 10:
            logger.warning("Too few voiced frames for pitch analysis")
            return None

        # Core metrics
        mean_hz = float(np.mean(voiced))
        std_hz = float(np.std(voiced))
        min_hz = float(np.min(voiced))
        max_hz = float(np.max(voiced))
        median_hz = float(np.median(voiced))

        # Coefficient of variation (0 = flat, higher = more varied)
        variability = (std_hz / mean_hz) if mean_hz > 0 else 0

        # Range in semitones (perceptually meaningful)
        range_semitones = _hz_to_semitones(min_hz, max_hz)

        # Monotony score based on pitch variability
        monotony_score, description = _pitch_monotony_score(variability, range_semitones)

        # Voice range interpretation
        pitch_label = _interpret_pitch(mean_hz)

        # Range quality
        range_label = _interpret_range(range_semitones)

        return {
            'mean_hz': round(mean_hz, 1),
            'median_hz': round(median_hz, 1),
            'min_hz': round(min_hz, 1),
            'max_hz': round(max_hz, 1),
            'std_hz': round(std_hz, 1),
            'variability': round(variability, 3),
            'range_semitones': round(range_semitones, 1),
            'monotony_score': monotony_score,
            'monotony_description': description,
            'pitch_label': pitch_label,
            'range_label': range_label,
            'voiced_frames': len(voiced),
            'total_frames': len(pitch_values),
        }

    except Exception as e:
        logger.error(f"Pitch analysis failed: {e}", exc_info=True)
        return None
    finally:
        # Clean up temp WAV file
        if wav_path and wav_path != audio_path:
            try:
                wav_path.unlink(missing_ok=True)
            except Exception:
                pass


def analyze_vad(audio_path: Path) -> Optional[dict]:
    """
    Analyze voice activity using Silero VAD.

    Detects speech vs silence segments with ~30ms precision.

    Args:
        audio_path: Path to audio file

    Returns:
        dict with VAD metrics or None if analysis fails
    """
    try:
        import torch
        import torchaudio
    except ImportError:
        logger.warning("torch/torchaudio not installed, skipping VAD analysis")
        return None

    wav_path = None
    try:
        # Convert to WAV if needed
        wav_path = _convert_to_wav(audio_path)
        if wav_path is None:
            return None

        # Load audio
        waveform, sample_rate = torchaudio.load(str(wav_path))

        # Resample to 16kHz if needed (Silero VAD expects 16kHz)
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            waveform = resampler(waveform)
            sample_rate = 16000

        # Convert to mono if stereo
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        # Load Silero VAD model
        model, utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            onnx=False
        )
        get_speech_timestamps = utils[0]

        # Get speech timestamps (threshold=0.5 is standard)
        speech_timestamps = get_speech_timestamps(
            waveform,
            model,
            threshold=0.5,
            sampling_rate=sample_rate,
            min_speech_duration_ms=250,  # Ignore very short speech
            min_silence_duration_ms=100  # Minimum pause to detect
        )

        # Convert timestamps from samples to seconds
        speech_segments = [
            (ts['start'] / sample_rate, ts['end'] / sample_rate)
            for ts in speech_timestamps
        ]

        # Calculate silence segments (pauses between speech)
        silence_segments = []
        for i in range(len(speech_segments) - 1):
            silence_start = speech_segments[i][1]
            silence_end = speech_segments[i + 1][0]
            if silence_end - silence_start > 0.1:  # At least 100ms
                silence_segments.append((silence_start, silence_end))

        # Calculate metrics
        total_speech_time = sum(end - start for start, end in speech_segments)
        total_silence_time = sum(end - start for start, end in silence_segments)
        total_duration = waveform.shape[1] / sample_rate

        # Pause durations (for compatibility with analyze_pauses)
        pauses = [end - start for start, end in silence_segments]

        return {
            'speech_segments': speech_segments,
            'silence_segments': silence_segments,
            'total_speech_time': round(total_speech_time, 2),
            'total_silence_time': round(total_silence_time, 2),
            'total_duration': round(total_duration, 2),
            'pause_count': len(pauses),
            'pauses': pauses,
            'speech_ratio': round(total_speech_time / total_duration, 3) if total_duration > 0 else 0,
        }

    except Exception as e:
        logger.error(f"VAD analysis failed: {e}", exc_info=True)
        return None
    finally:
        # Clean up temp WAV file
        if wav_path and wav_path != audio_path:
            try:
                wav_path.unlink(missing_ok=True)
            except Exception:
                pass


def analyze_loudness(audio_path: Path) -> Optional[dict]:
    """
    Analyze loudness and energy dynamics using RMS and Intensity.

    Measures volume level, dynamic range, and fading at phrase endings.

    Args:
        audio_path: Path to audio file

    Returns:
        dict with loudness metrics or None if analysis fails
    """
    try:
        import parselmouth
        import numpy as np
    except ImportError:
        logger.warning("parselmouth not installed, skipping loudness analysis")
        return None

    wav_path = None
    try:
        wav_path = _convert_to_wav(audio_path)
        if wav_path is None:
            return None

        sound = parselmouth.Sound(str(wav_path))

        # Get intensity contour (dB over time)
        intensity = sound.to_intensity(minimum_pitch=75, time_step=0.01)
        intensity_values = intensity.values[0]

        # Filter out silence frames (very low intensity)
        # Typical speech is above 40 dB, silence is below 30 dB
        voiced_intensity = intensity_values[intensity_values > 40]

        if len(voiced_intensity) < 10:
            logger.warning("Too few voiced frames for loudness analysis")
            return None

        # Core metrics
        mean_db = float(np.mean(voiced_intensity))
        max_db = float(np.max(voiced_intensity))
        min_db = float(np.min(voiced_intensity))
        std_db = float(np.std(voiced_intensity))
        dynamic_range_db = max_db - min_db

        # Analyze fading (compare first half vs second half energy)
        mid = len(voiced_intensity) // 2
        if mid > 0:
            first_half_mean = float(np.mean(voiced_intensity[:mid]))
            second_half_mean = float(np.mean(voiced_intensity[mid:]))
            energy_drop = first_half_mean - second_half_mean
        else:
            energy_drop = 0.0

        # Interpret
        volume_label = _interpret_volume(mean_db)
        dynamics_label = _interpret_dynamics(dynamic_range_db)
        fading_label = _interpret_fading(energy_drop)

        return {
            'mean_db': round(mean_db, 1),
            'max_db': round(max_db, 1),
            'min_db': round(min_db, 1),
            'std_db': round(std_db, 1),
            'dynamic_range_db': round(dynamic_range_db, 1),
            'energy_drop_db': round(energy_drop, 1),
            'volume_label': volume_label,
            'dynamics_label': dynamics_label,
            'fading_label': fading_label,
        }

    except Exception as e:
        logger.error(f"Loudness analysis failed: {e}", exc_info=True)
        return None
    finally:
        if wav_path and wav_path != audio_path:
            try:
                wav_path.unlink(missing_ok=True)
            except Exception:
                pass


def _interpret_volume(mean_db: float) -> str:
    """Interpret average volume level."""
    if mean_db < 50:
        return "тихо"
    elif mean_db < 60:
        return "ниже среднего"
    elif mean_db < 70:
        return "нормально"
    elif mean_db < 80:
        return "громко"
    else:
        return "очень громко"


def _interpret_dynamics(dynamic_range_db: float) -> str:
    """Interpret dynamic range."""
    if dynamic_range_db < 10:
        return "плоский"
    elif dynamic_range_db < 20:
        return "узкий"
    elif dynamic_range_db < 30:
        return "нормальный"
    else:
        return "широкий"


def _interpret_fading(energy_drop_db: float) -> str:
    """Interpret energy fading towards the end."""
    if energy_drop_db > 5:
        return "заметное затухание к концу"
    elif energy_drop_db > 2:
        return "небольшое затухание"
    elif energy_drop_db < -2:
        return "нарастание к концу"
    else:
        return "стабильно"


def analyze_voice_quality(audio_path: Path) -> Optional[dict]:
    """
    Analyze voice quality using Jitter, Shimmer, and HNR metrics.

    Measures voice stability and clarity — key indicators of vocal confidence.

    Args:
        audio_path: Path to audio file

    Returns:
        dict with voice quality metrics or None if analysis fails
    """
    try:
        import parselmouth
        import numpy as np
    except ImportError:
        logger.warning("parselmouth not installed, skipping voice quality analysis")
        return None

    wav_path = None
    try:
        # Convert to WAV if needed
        wav_path = _convert_to_wav(audio_path)
        if wav_path is None:
            return None

        # Load audio
        sound = parselmouth.Sound(str(wav_path))

        # Extract pitch object (needed for jitter calculation)
        pitch = sound.to_pitch(time_step=0.01, pitch_floor=75.0, pitch_ceiling=500.0)

        # Calculate Jitter (local, in %)
        # Measures period-to-period variability in pitch
        point_process = parselmouth.praat.call([sound, pitch], "To PointProcess (cc)")
        jitter_local = parselmouth.praat.call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
        jitter_percent = jitter_local * 100

        # Calculate Shimmer (local, in %)
        # Measures amplitude variability
        shimmer_local = parselmouth.praat.call([sound, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
        shimmer_percent = shimmer_local * 100

        # Calculate HNR (Harmonics-to-Noise Ratio, in dB)
        # Measures voice clarity (higher = clearer)
        harmonicity = sound.to_harmonicity(time_step=0.01, min_pitch=75)
        hnr_db = parselmouth.praat.call(harmonicity, "Get mean", 0, 0)

        # Interpret metrics
        jitter_label = _interpret_jitter(jitter_percent)
        shimmer_label = _interpret_shimmer(shimmer_percent)
        hnr_label = _interpret_hnr(hnr_db)

        # Calculate confidence score (1-10)
        confidence_score, confidence_description = _calculate_confidence_score(
            jitter_percent, shimmer_percent, hnr_db
        )

        return {
            'jitter_percent': round(jitter_percent, 2),
            'shimmer_percent': round(shimmer_percent, 2),
            'hnr_db': round(hnr_db, 1),
            'jitter_label': jitter_label,
            'shimmer_label': shimmer_label,
            'hnr_label': hnr_label,
            'confidence_score': confidence_score,
            'confidence_description': confidence_description,
        }

    except Exception as e:
        logger.error(f"Voice quality analysis failed: {e}", exc_info=True)
        return None
    finally:
        # Clean up temp WAV file
        if wav_path and wav_path != audio_path:
            try:
                wav_path.unlink(missing_ok=True)
            except Exception:
                pass


def _interpret_jitter(jitter_percent: float) -> str:
    """Interpret jitter value."""
    if jitter_percent < 1.0:
        return "отлично"
    elif jitter_percent < 2.0:
        return "норма"
    else:
        return "высокий"


def _interpret_shimmer(shimmer_percent: float) -> str:
    """Interpret shimmer value."""
    if shimmer_percent < 3.0:
        return "отлично"
    elif shimmer_percent < 5.0:
        return "норма"
    else:
        return "высокий"


def _interpret_hnr(hnr_db: float) -> str:
    """Interpret HNR value."""
    if hnr_db > 20:
        return "отлично"
    elif hnr_db > 15:
        return "норма"
    else:
        return "низкий"


def _calculate_confidence_score(jitter: float, shimmer: float, hnr: float) -> tuple:
    """
    Calculate composite confidence score from voice quality metrics.

    Returns: (score 1-10, description)
    """
    # Count problematic metrics
    problems = 0
    if jitter > 2.0:
        problems += 1
    if shimmer > 5.0:
        problems += 1
    if hnr < 15:
        problems += 1

    # Scoring logic
    if problems == 0:
        # All metrics good
        if jitter < 1.0 and shimmer < 3.0 and hnr > 20:
            score = 10
            desc = "Очень уверенный и стабильный голос"
        else:
            score = 8
            desc = "Голос звучит стабильно и уверенно"
    elif problems == 1:
        # One problem
        score = 6
        if jitter > 2.0:
            desc = "Небольшая дрожь в голосе"
        elif shimmer > 5.0:
            desc = "Небольшая нестабильность громкости"
        else:
            desc = "Небольшая хриплость или фоновый шум"
    else:
        # Multiple problems
        score = 3
        desc = "Голос звучит неуверенно, есть нестабильность"

    return score, desc


# Emotion labels mapping (English model output → Russian)
_EMOTION_LABELS_RU = {
    'angry':    ('злость',      '😠'),
    'anger':    ('злость',      '😠'),
    'calm':     ('спокойствие', '😌'),
    'disgust':  ('отвращение',  '🤢'),
    'fearful':  ('страх',       '😨'),
    'fear':     ('страх',       '😨'),
    'happy':    ('радость',     '😊'),
    'happiness':('радость',     '😊'),
    'neutral':  ('нейтральный', '😐'),
    'sad':      ('грусть',      '😢'),
    'sadness':  ('грусть',      '😢'),
    'surprised':('удивление',   '😲'),
    'surprise': ('удивление',   '😲'),
}

# Cache the pipeline to avoid reloading model on every request
_emotion_pipeline = None


def analyze_emotion(audio_path: Path) -> Optional[dict]:
    """
    Analyze emotional tone from audio using a pre-trained wav2vec2 model.

    Uses ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition.
    The model is trained on acoustic features and works reasonably
    on non-English speech including Russian.

    First call downloads the model (~300MB) and caches it locally.

    Args:
        audio_path: Path to audio file

    Returns:
        dict with emotion predictions or None if analysis fails
    """
    global _emotion_pipeline

    try:
        import torch
        from transformers import pipeline
    except ImportError:
        logger.warning("transformers not installed, skipping emotion analysis")
        return None

    wav_path = None
    try:
        wav_path = _convert_to_wav(audio_path)
        if wav_path is None:
            return None

        # Load model once, reuse on subsequent calls
        if _emotion_pipeline is None:
            logger.info("Loading emotion recognition model (first run may take a while)...")
            _emotion_pipeline = pipeline(
                task='audio-classification',
                model='ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition',
                device='cpu',
            )
            logger.info("Emotion model loaded.")

        # Run inference — returns list of {label, score} sorted by score desc
        predictions = _emotion_pipeline(str(wav_path), top_k=4)

        # Map to Russian labels
        emotions = []
        for pred in predictions:
            label_en = pred['label'].lower()
            score = round(float(pred['score']), 3)
            label_ru, emoji = _EMOTION_LABELS_RU.get(label_en, (label_en, '❓'))
            emotions.append({
                'label_en': label_en,
                'label_ru': label_ru,
                'emoji': emoji,
                'score': score,
            })

        # Top emotion
        top = emotions[0] if emotions else None

        return {
            'top_emotion': top,
            'all_emotions': emotions,
        }

    except Exception as e:
        logger.error(f"Emotion analysis failed: {e}", exc_info=True)
        return None
    finally:
        if wav_path and wav_path != audio_path:
            try:
                wav_path.unlink(missing_ok=True)
            except Exception:
                pass


def _convert_to_wav(audio_path: Path) -> Optional[Path]:
    """Convert audio file to WAV (mono, 16kHz) using ffmpeg."""
    if audio_path.suffix.lower() == '.wav':
        return audio_path

    try:
        import subprocess

        wav_path = Path(tempfile.mktemp(suffix='.wav', dir=audio_path.parent))

        # Use ffmpeg directly (faster and more reliable than pydub)
        result = subprocess.run(
            [
                'ffmpeg',
                '-i', str(audio_path),
                '-ac', '1',           # mono
                '-ar', '16000',       # 16kHz
                '-y',                 # overwrite
                str(wav_path)
            ],
            capture_output=True,
            timeout=30
        )

        if result.returncode != 0:
            logger.error(f"ffmpeg conversion failed: {result.stderr.decode()}")
            return None

        return wav_path

    except FileNotFoundError:
        logger.error("ffmpeg not found in PATH")
        return None
    except Exception as e:
        logger.error(f"Audio conversion failed: {e}", exc_info=True)
        return None


def _hz_to_semitones(low_hz: float, high_hz: float) -> float:
    """Convert frequency range to semitones."""
    if low_hz <= 0 or high_hz <= 0:
        return 0.0
    return 12 * math.log2(high_hz / low_hz)


def _pitch_monotony_score(variability: float, range_semitones: float) -> tuple:
    """
    Calculate monotony score 1-10 from pitch variability.

    variability = std/mean of pitch (coefficient of variation)
    range_semitones = pitch range in semitones
    """
    # Primary: coefficient of variation
    # Typical speech: 0.10-0.30 CV
    # Monotone: < 0.08
    # Very expressive: > 0.25

    if variability > 0.25:
        score = 2
        desc = "Очень выразительная интонация"
    elif variability > 0.18:
        score = 3
        desc = "Хорошая вариативность интонации"
    elif variability > 0.12:
        score = 5
        desc = "Умеренная интонация"
    elif variability > 0.08:
        score = 7
        desc = "Довольно монотонная речь"
    else:
        score = 9
        desc = "Очень монотонная речь"

    # Adjust by semitone range
    if range_semitones > 12:
        score = max(1, score - 1)
        desc += ", широкий диапазон голоса"
    elif range_semitones < 5:
        score = min(10, score + 1)
        desc += ", узкий диапазон голоса"

    return score, desc


def _interpret_pitch(mean_hz: float) -> str:
    """Interpret average pitch level."""
    if mean_hz < 100:
        return "низкий"
    elif mean_hz < 155:
        return "ниже среднего"
    elif mean_hz < 200:
        return "средний"
    elif mean_hz < 275:
        return "выше среднего"
    else:
        return "высокий"


def _interpret_range(semitones: float) -> str:
    """Interpret pitch range quality."""
    if semitones < 4:
        return "очень узкий"
    elif semitones < 7:
        return "узкий"
    elif semitones < 12:
        return "нормальный"
    elif semitones < 18:
        return "широкий"
    else:
        return "очень широкий"
