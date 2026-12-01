"""The user's recording must leave the disk however processing ends."""

import asyncio
import sys
import types
from unittest.mock import AsyncMock, MagicMock

import pytest

# The real services pull in torch and the Gemini SDK; the handler only needs their names.
for name, attrs in {
    "bot.services.transcription": ["transcribe_audio"],
    "bot.services.analysis": ["analyze_speech", "generate_recommendations"],
    "bot.services.summary": ["generate_summary"],
}.items():
    sys.modules.setdefault(name, types.SimpleNamespace(**{a: None for a in attrs}))

from bot.handlers import audio  # noqa: E402


def make_message(tmp_path):
    async def download(_remote, local):
        local.write_bytes(b"fake ogg")

    message = MagicMock()
    message.answer = AsyncMock(return_value=MagicMock(edit_text=AsyncMock()))
    message.bot.get_file = AsyncMock(return_value=MagicMock(file_path="voice/file.ogg"))
    message.bot.download_file = AsyncMock(side_effect=download)
    message.from_user.id = 42
    return message


def voice():
    return types.SimpleNamespace(file_id="abc", file_size=1000, duration=5)


@pytest.mark.parametrize(
    "transcribe",
    [
        AsyncMock(side_effect=RuntimeError("API is down")),
        AsyncMock(return_value=None),
    ],
)
def test_recording_is_deleted_when_transcription_fails(tmp_path, monkeypatch, transcribe):
    monkeypatch.setattr(audio, "AUDIO_STORAGE_PATH", tmp_path)
    monkeypatch.setattr(audio, "transcribe_audio", transcribe)

    asyncio.run(audio.process_audio(make_message(tmp_path), voice()))

    assert list(tmp_path.iterdir()) == []
