import asyncio
import gzip
import io
import json
import wave
from collections.abc import Mapping
from contextlib import AbstractAsyncContextManager
from typing import Final
from unittest.mock import MagicMock

import pytest

from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.byteplus.audio_transcription import handler as handler_module
from litellm.llms.byteplus.audio_transcription.handler import (
    _AUDIO_ONLY_REQUEST,
    _FULL_CLIENT_REQUEST,
    _JSON_SERIALIZATION,
    BytePlusSeedASRHandler,
    _decode_packet,
    _direct_audio_format,
    _encode_packet,
    _ffmpeg_to_pcm,
    _transcription_result,
)
from litellm.llms.byteplus.audio_transcription.transformation import (
    SEED_ASR_RESOURCE_ID,
    SEED_ASR_STREAMING_20_MODEL,
    BytePlusSeedASRConfig,
    BytePlusSeedASRException,
)
from litellm.main import atranscription
from litellm.types.utils import TranscriptionResponse


class FakeWebSocket:
    def __init__(self, responses: tuple[bytes, ...]) -> None:
        self.responses: Final = iter(responses)
        self.sent: list[bytes] = []

    async def send(self, message: bytes) -> None:
        self.sent.append(message)

    async def recv(self) -> bytes:
        return next(self.responses)


class FakeWebSocketContext(AbstractAsyncContextManager[FakeWebSocket]):
    def __init__(self, websocket: FakeWebSocket) -> None:
        self.websocket: Final = websocket

    async def __aenter__(self) -> FakeWebSocket:
        return self.websocket

    async def __aexit__(self, exc_type, exc_value, traceback) -> None:
        return None


class FakeConnector:
    def __init__(self, websocket: FakeWebSocket) -> None:
        self.websocket: Final = websocket
        self.url: str | None = None
        self.headers: Mapping[str, str] | None = None

    def __call__(
        self,
        uri: str,
        *,
        additional_headers: Mapping[str, str],
        open_timeout: float,
        close_timeout: float,
        max_size: int | None,
    ) -> FakeWebSocketContext:
        self.url = uri
        self.headers = additional_headers
        return FakeWebSocketContext(self.websocket)


async def _no_sleep(delay: float) -> None:
    await asyncio.sleep(0)


def _server_packet(payload: dict[str, object], flags: int = 0) -> bytes:
    return _encode_packet(
        message_type=0x9,
        flags=flags,
        serialization=_JSON_SERIALIZATION,
        payload=json.dumps(payload).encode("utf-8"),
    )


def _wav_audio() -> bytes:
    source: Final = io.BytesIO()
    with wave.open(source, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(8_000)
        wav.writeframes(b"\x00\x00" * 800)
    return source.getvalue()


def _raw_audio_payload(packet: bytes) -> bytes:
    payload_size: Final = int.from_bytes(packet[4:8], byteorder="big")
    compressed: Final = packet[8 : 8 + payload_size]
    assert len(compressed) == payload_size
    return gzip.decompress(compressed)


@pytest.mark.asyncio
async def test_transcribes_mp3_without_ffmpeg_and_forwards_original_bytes() -> None:
    source_audio: Final = b"ID3" + (b"source-audio" * 700)
    websocket: Final = FakeWebSocket(
        (
            _server_packet({"request_id": "ready"}),
            _server_packet(
                {
                    "result": {"text": "Hello from X City Token Hub."},
                    "audio_info": {"duration": 1_250},
                },
                flags=2,
            ),
        )
    )
    connector: Final = FakeConnector(websocket)
    logging_obj: Final = MagicMock(spec=LiteLLMLoggingObj)
    audio_converter: Final = MagicMock(side_effect=AssertionError("MP3 must not use ffmpeg"))
    handler: Final = BytePlusSeedASRHandler(
        websocket_connector=connector,
        audio_converter=audio_converter,
        sleep=_no_sleep,
    )

    response: Final = await handler.audio_transcriptions(
        model=SEED_ASR_STREAMING_20_MODEL,
        audio_file=("sample.mp3", source_audio, "audio/mpeg"),
        optional_params={},
        litellm_params={},
        model_response=TranscriptionResponse(),
        timeout=5.0,
        logging_obj=logging_obj,
        api_key="test-seed-speech-key",
        api_base="https://voice.example.com",
        atranscription=True,
        provider_config=BytePlusSeedASRConfig(),
    )

    assert response.text == "Hello from X City Token Hub."
    assert response._hidden_params["audio_transcription_duration"] == pytest.approx(1.25)
    assert connector.url == "wss://voice.example.com/api/v3/sauc/bigmodel_async"
    assert connector.headers is not None
    assert connector.headers["X-Api-Key"] == "test-seed-speech-key"
    assert connector.headers["X-Api-Resource-Id"] == SEED_ASR_RESOURCE_ID
    audio_converter.assert_not_called()
    initial_packet: Final = _decode_packet(websocket.sent[0])
    assert initial_packet.message_type == _FULL_CLIENT_REQUEST
    assert initial_packet.payload["audio"] == {"format": "mp3"}
    assert b"".join(_raw_audio_payload(packet) for packet in websocket.sent[1:]) == source_audio
    assert all(packet[1] >> 4 == _AUDIO_ONLY_REQUEST for packet in websocket.sent[1:])
    assert websocket.sent[-1][1] & 0x0F == 2


@pytest.mark.parametrize(
    ("filename", "content_type", "expected"),
    (
        ("sample.mp3", None, "mp3"),
        ("sample.wav", None, "wav"),
        ("sample.ogg", None, "ogg"),
        ("sample.opus", None, "ogg"),
        ("sample.pcm", None, "pcm"),
        ("sample.bin", "audio/mpeg", "mp3"),
        ("sample.bin", "audio/ogg; codecs=opus", "ogg"),
        ("sample.m4a", "audio/mp4", None),
    ),
)
def test_direct_audio_format(filename: str, content_type: str | None, expected: str | None) -> None:
    assert _direct_audio_format(filename, content_type) == expected


@pytest.mark.asyncio
async def test_unsupported_format_uses_ffmpeg_fallback() -> None:
    websocket: Final = FakeWebSocket(
        (
            _server_packet({"request_id": "ready"}),
            _server_packet(
                {
                    "result": {"text": "converted"},
                    "audio_info": {"duration": 500},
                },
                flags=2,
            ),
        )
    )
    converted_pcm: Final = b"\x00\x00" * 3_200
    audio_converter: Final = MagicMock(return_value=converted_pcm)
    handler: Final = BytePlusSeedASRHandler(
        websocket_connector=FakeConnector(websocket),
        audio_converter=audio_converter,
        sleep=_no_sleep,
    )

    response: Final = await handler.audio_transcriptions(
        model=SEED_ASR_STREAMING_20_MODEL,
        audio_file=("sample.m4a", b"source-audio", "audio/mp4"),
        optional_params={},
        litellm_params={},
        model_response=TranscriptionResponse(),
        timeout=5.0,
        logging_obj=MagicMock(spec=LiteLLMLoggingObj),
        api_key="test-seed-speech-key",
        api_base="https://voice.example.com",
        atranscription=True,
        provider_config=BytePlusSeedASRConfig(),
    )

    assert response.text == "converted"
    audio_converter.assert_called_once_with(b"source-audio", 5.0)
    initial_packet: Final = _decode_packet(websocket.sent[0])
    assert initial_packet.payload["audio"] == {
        "format": "pcm",
        "codec": "raw",
        "rate": 16_000,
        "bits": 16,
        "channel": 1,
    }
    assert b"".join(_raw_audio_payload(packet) for packet in websocket.sent[1:]) == converted_pcm


def test_ffmpeg_converts_wav_to_16khz_mono_pcm() -> None:
    pcm: Final = _ffmpeg_to_pcm(_wav_audio(), timeout=5.0)

    assert 3_000 <= len(pcm) <= 3_300


def test_ffmpeg_missing_returns_actionable_bad_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(handler_module.shutil, "which", lambda executable: None)

    with pytest.raises(BytePlusSeedASRException) as exc_info:
        _ffmpeg_to_pcm(b"unsupported", timeout=5.0)

    assert exc_info.value.status_code == 400
    assert "mp3, wav, ogg/opus" in exc_info.value.message
    assert "install ffmpeg" in exc_info.value.message


def test_silence_response_returns_empty_transcript_with_duration() -> None:
    text, duration = _transcription_result({"audio_info": {"duration": 1_250}})

    assert text == ""
    assert duration == pytest.approx(1.25)


@pytest.mark.asyncio
async def test_atranscription_preserves_provider_reported_duration(monkeypatch: pytest.MonkeyPatch) -> None:
    websocket: Final = FakeWebSocket(
        (
            _server_packet({"request_id": "ready"}),
            _server_packet(
                {
                    "result": {"text": "Hello from X City Token Hub."},
                    "audio_info": {"duration": 1_250},
                },
                flags=2,
            ),
        )
    )
    connector: Final = FakeConnector(websocket)
    monkeypatch.setattr(handler_module, "connect", connector)

    response: Final = await atranscription(
        model=f"byteplus/{SEED_ASR_STREAMING_20_MODEL}",
        file=("sample.wav", _wav_audio(), "audio/wav"),
        api_key="test-seed-speech-key",
        api_base="https://voice.example.com",
        timeout=5.0,
    )

    assert response.text == "Hello from X City Token Hub."
    assert response._hidden_params["audio_transcription_duration"] == pytest.approx(1.25)
