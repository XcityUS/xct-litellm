from typing import Final
import json

import httpx
import litellm
import pytest
import respx

from litellm.llms.byteplus.audio_speech.pricing import (
    SEED_AUDIO_15_MODEL,
    seed_audio_billing_mode,
    seed_audio_response_cost,
)
from litellm.llms.byteplus.audio_speech.transformation import (
    BytePlusSeedAudioConfig,
)
from litellm.main import aspeech


class StubAudioDownloadClient:
    def __init__(self, response: httpx.Response) -> None:
        self.response: Final = response
        self.requested_url: str | None = None

    def get(self, *, url: str) -> httpx.Response:
        self.requested_url = url
        return self.response


def test_maps_openai_speech_request_to_seed_audio() -> None:
    config: Final = BytePlusSeedAudioConfig()
    mapped_voice: Final
    optional_params: Final
    mapped_voice, optional_params = config.map_openai_params(
        model=SEED_AUDIO_15_MODEL,
        optional_params={"response_format": "mp3"},
        voice="alloy",
        kwargs={},
    )

    request: Final = config.transform_text_to_speech_request(
        model=SEED_AUDIO_15_MODEL,
        input="Say exactly: TokenHub audio is ready.",
        voice=mapped_voice,
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert request["dict_body"] == {
        "model": SEED_AUDIO_15_MODEL,
        "content": [{"type": "text", "text": "Say exactly: TokenHub audio is ready."}],
        "output_format": "mp3",
        "audio_config": {"sample_rate": 24000},
    }


def test_maps_openai_opus_format_to_byteplus_ogg_opus() -> None:
    config: Final = BytePlusSeedAudioConfig()
    _, optional_params = config.map_openai_params(
        model=SEED_AUDIO_15_MODEL,
        optional_params={"response_format": "opus"},
    )

    request: Final = config.transform_text_to_speech_request(
        model=SEED_AUDIO_15_MODEL,
        input="Say exactly: opus.",
        voice=None,
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert request["dict_body"]["output_format"] == "ogg_opus"
    assert request["dict_body"]["audio_config"] == {"sample_rate": 48000}


def test_downloads_audio_and_sets_cost_from_billable_duration() -> None:
    audio_url: Final = "https://example.bytepluscdn.com/audio.mp3"
    audio_response: Final = httpx.Response(
        200,
        content=b"audio-bytes",
        headers={"content-type": "audio/mpeg"},
        request=httpx.Request("GET", audio_url),
    )
    download_client: Final = StubAudioDownloadClient(audio_response)
    config: Final = BytePlusSeedAudioConfig(audio_download_client=download_client)
    raw_response: Final = httpx.Response(
        200,
        json={
            "content": {"audios": [{"url": audio_url}]},
            "usage": {"duration_ms": 4160, "final_duration_ms": 3930},
        },
        request=httpx.Request("POST", "https://ark.ap-southeast.bytepluses.com/api/v3/contents/generations"),
    )

    response: Final = config.transform_text_to_speech_response(
        model=SEED_AUDIO_15_MODEL,
        raw_response=raw_response,
        logging_obj=None,
    )

    assert response.response.content == b"audio-bytes"
    assert download_client.requested_url == audio_url
    assert response._hidden_params["response_cost"] == pytest.approx(0.0104)


@pytest.mark.parametrize(
    ("request_body", "expected_mode", "price_per_minute"),
    [
        (
            {"model": SEED_AUDIO_15_MODEL, "content": [{"type": "text", "text": "hello"}]},
            "audio_generation",
            0.15,
        ),
        (
            {
                "model": SEED_AUDIO_15_MODEL,
                "content": [{"type": "video_url", "video_url": {"url": "https://example.com/video.mp4"}}],
            },
            "video_voice_over",
            0.9,
        ),
        (
            {
                "model": SEED_AUDIO_15_MODEL,
                "content": [
                    {
                        "type": "video_url",
                        "role": "dubbing_video",
                        "video_url": {"url": "https://example.com/video.mp4"},
                    }
                ],
                "dubbing_config": {"target_language": "en"},
            },
            "video_dubbing",
            0.6,
        ),
        (
            {
                "model": SEED_AUDIO_15_MODEL,
                "content": [
                    {
                        "type": "audio_url",
                        "role": "separate_audio",
                        "audio_url": {"url": "https://example.com/audio.mp3"},
                    }
                ],
            },
            "audio_separation",
            0.05,
        ),
    ],
)
def test_prices_each_seed_audio_mode(
    request_body: dict[str, object],
    expected_mode: str,
    price_per_minute: float,
) -> None:
    response_body: Final = {"usage": {"duration_ms": 61_000, "final_duration_ms": 60_000}}

    assert seed_audio_billing_mode(request_body) == expected_mode
    assert seed_audio_response_cost(request_body, response_body) == pytest.approx(61_000 * price_per_minute / 60_000)


def test_bills_duration_ms_when_final_duration_differs() -> None:
    request_body: Final = {"model": SEED_AUDIO_15_MODEL, "content": [{"type": "text"}]}
    response_body: Final = {"usage": {"duration_ms": 30_000, "final_duration_ms": 15_000}}

    assert seed_audio_response_cost(request_body, response_body) == pytest.approx(0.075)


@pytest.mark.asyncio
async def test_aspeech_routes_explicit_byteplus_provider(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    generation_url: Final = "https://ark.ap-southeast.bytepluses.com/api/v3/contents/generations"
    audio_url: Final = "https://example.bytepluscdn.com/aspeech.mp3"
    generation_route: Final = respx_mock.post(generation_url).mock(
        return_value=httpx.Response(
            200,
            json={
                "content": {"audios": [{"url": audio_url}]},
                "usage": {"duration_ms": 4_160, "final_duration_ms": 3_930},
            },
        )
    )
    audio_route: Final = respx_mock.get(audio_url).mock(
        return_value=httpx.Response(200, content=b"generated-audio", headers={"content-type": "audio/mpeg"})
    )

    response: Final = await aspeech(
        model=SEED_AUDIO_15_MODEL,
        input="Say exactly: health check.",
        voice="alloy",
        response_format="mp3",
        custom_llm_provider="byteplus",
        api_key="test-byteplus-key",
    )

    request_body: Final = json.loads(generation_route.calls.last.request.content)
    assert request_body == {
        "model": SEED_AUDIO_15_MODEL,
        "content": [{"type": "text", "text": "Say exactly: health check."}],
        "output_format": "mp3",
        "audio_config": {"sample_rate": 24_000},
    }
    assert generation_route.called
    assert audio_route.called
    assert response.response.content == b"generated-audio"
    assert response._hidden_params["response_cost"] == pytest.approx(0.0104)
