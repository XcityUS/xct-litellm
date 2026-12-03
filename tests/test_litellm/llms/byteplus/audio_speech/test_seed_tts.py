import base64
import json
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.cost_calculator import response_cost_calculator
from litellm.llms.byteplus.audio_speech.seed_tts import (
    DEFAULT_SEED_TTS_VOICE,
    SEED_TTS_30_MODEL,
    BytePlusSeedTTSConfig,
    seed_tts_billable_characters,
)
from litellm.main import aspeech
from litellm.types.llms.openai import HttpxBinaryResponseContent


def _jsonl_audio(audio: bytes) -> bytes:
    events: Final = (
        {"event": "ready", "session_id": "session-1"},
        {"event": "audio", "audio": base64.b64encode(audio[:3]).decode("ascii")},
        {"event": "audio", "audio": base64.b64encode(audio[3:]).decode("ascii")},
        {"event": "final", "is_final": True, "reason": "TTS_STREAM_FINAL_REASON_CLOSED"},
    )
    return b"\n".join(json.dumps(event).encode("utf-8") for event in events) + b"\n"


def test_maps_openai_request_to_seed_tts() -> None:
    config: Final = BytePlusSeedTTSConfig()
    voice, optional_params = config.map_openai_params(
        model=SEED_TTS_30_MODEL,
        optional_params={"response_format": "mp3"},
        voice=None,
    )

    assert voice == DEFAULT_SEED_TTS_VOICE
    assert config.get_complete_url(
        model=SEED_TTS_30_MODEL,
        api_base="https://voice.example.com",
        litellm_params={BytePlusSeedTTSConfig.VOICE_ID_KEY: voice},
    ) == ("https://voice.example.com/api/v3/text-to-speech/multi_female_skye_v3_uranus_bigtts/streaming")
    request: Final = config.transform_text_to_speech_request(
        model=SEED_TTS_30_MODEL,
        input="Hello from X City Token Hub.",
        voice=voice,
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )
    assert request["dict_body"] == {
        "model_id": SEED_TTS_30_MODEL,
        "text": "Hello from X City Token Hub.",
        "output_format": {"format": "mp3", "sample_rate": 24_000},
    }


def test_collects_jsonl_audio_chunks() -> None:
    request: Final = httpx.Request(
        "POST",
        "https://voice.example.com/api/v3/text-to-speech/voice/streaming",
        json={"output_format": {"format": "mp3", "sample_rate": 24_000}},
    )
    raw_response: Final = httpx.Response(200, content=_jsonl_audio(b"complete-mp3"), request=request)

    response: Final = BytePlusSeedTTSConfig().transform_text_to_speech_response(
        model=SEED_TTS_30_MODEL,
        raw_response=raw_response,
        logging_obj=None,
    )

    assert response.response.content == b"complete-mp3"
    assert response.response.headers["content-type"] == "audio/mpeg"


def test_bills_chinese_ideographs_as_two_characters(local_model_cost_map: None) -> None:
    text: Final = "Hi 城市!"

    assert seed_tts_billable_characters(text) == 8
    response: Final = HttpxBinaryResponseContent(httpx.Response(200, content=b"audio"))
    cost: Final = response_cost_calculator(
        response_object=response,
        model=SEED_TTS_30_MODEL,
        custom_llm_provider="byteplus",
        call_type="aspeech",
        optional_params={},
        prompt=text,
    )
    unit_price: Final = litellm.model_cost[f"byteplus/{SEED_TTS_30_MODEL}"]["input_cost_per_character"]
    assert isinstance(unit_price, (int, float))
    assert cost == pytest.approx(seed_tts_billable_characters(text) * unit_price)


@pytest.mark.asyncio
async def test_aspeech_routes_seed_tts_with_x_api_key(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    url: Final = "https://voice.example.com/api/v3/text-to-speech/multi_female_skye_v3_uranus_bigtts/streaming"
    route: Final = respx_mock.post(url).mock(return_value=httpx.Response(200, content=_jsonl_audio(b"mp3-data")))

    response: Final = await aspeech(
        model=SEED_TTS_30_MODEL,
        input="Hello from X City Token Hub.",
        voice=DEFAULT_SEED_TTS_VOICE,
        response_format="mp3",
        custom_llm_provider="byteplus",
        api_base="https://voice.example.com",
        api_key="test-seed-speech-key",
    )

    request_body: Final = json.loads(route.calls.last.request.content)
    assert request_body["model_id"] == SEED_TTS_30_MODEL
    assert request_body["output_format"] == {"format": "mp3", "sample_rate": 24_000}
    assert route.calls.last.request.headers["X-Api-Key"] == "test-seed-speech-key"
    assert "Authorization" not in route.calls.last.request.headers
    assert response.response.content == b"mp3-data"
