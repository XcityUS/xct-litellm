import asyncio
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
    _encode_packet,
    _ffmpeg_to_pcm,
)
from litellm.llms.byteplus.audio_transcription.transformation import (
    SEED_ASR_RESOURCE_ID,
    SEED_ASR_STREAMING_20_MODEL,
    BytePlusSeedASRConfig,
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


@pytest.mark.asyncio
async def test_transcribes_pcm_over_seed_asr_websocket() -> None:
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
    handler: Final = BytePlusSeedASRHandler(
        websocket_connector=connector,
        audio_converter=lambda audio, timeout: b"\x00\x00" * 3_200,
        sleep=_no_sleep,
    )

    response: Final = await handler.audio_transcriptions(
        model=SEED_ASR_STREAMING_20_MODEL,
        audio_file=("sample.mp3", b"source-audio", "audio/mpeg"),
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
    assert len(websocket.sent) == 2
    assert _decode_packet(websocket.sent[0]).message_type == _FULL_CLIENT_REQUEST
    assert websocket.sent[1][1] >> 4 == _AUDIO_ONLY_REQUEST
    assert websocket.sent[1][1] & 0x0F == 2


def test_ffmpeg_converts_wav_to_16khz_mono_pcm() -> None:
    pcm: Final = _ffmpeg_to_pcm(_wav_audio(), timeout=5.0)

    assert 3_000 <= len(pcm) <= 3_300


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
