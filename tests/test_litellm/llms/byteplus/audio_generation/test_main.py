from typing import Final

import httpx
import litellm
import pytest
import respx

from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.byteplus.audio_generation.main import aaudio_generation
from litellm.llms.byteplus.audio_speech.pricing import SEED_AUDIO_15_MODEL, seed_audio_response_cost


@pytest.mark.asyncio
async def test_generation_returns_all_tracks_and_bills_duration_ms(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    generation_url: Final = "https://ark.ap-southeast.bytepluses.com/api/v3/contents/generations"
    generation_route: Final = respx_mock.post(generation_url).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "audio-1",
                "model": SEED_AUDIO_15_MODEL,
                "content": {
                    "audios": [
                        {"url": "https://example.bytepluscdn.com/vocals.wav", "type": "speaker"},
                        {"url": "https://example.bytepluscdn.com/bgm.wav", "type": "bgm"},
                    ]
                },
                "usage": {"duration_ms": 120_000, "final_duration_ms": 90_000},
            },
        )
    )

    response: Final = await aaudio_generation(
        model=SEED_AUDIO_15_MODEL,
        content=[
            {"type": "text", "text": "Split vocals and background."},
            {
                "type": "audio_url",
                "role": "separate_audio",
                "audio_url": {"url": "https://example.com/mix.wav"},
            },
        ],
        custom_llm_provider="byteplus",
        api_key="test-byteplus-key",
    )

    request_body: Final = generation_route.calls.last.request.content
    expected_cost: Final = seed_audio_response_cost(
        {
            "model": SEED_AUDIO_15_MODEL,
            "content": [
                {"type": "text", "text": "Split vocals and background."},
                {
                    "type": "audio_url",
                    "role": "separate_audio",
                    "audio_url": {"url": "https://example.com/mix.wav"},
                },
            ],
        },
        {"usage": {"duration_ms": 120_000, "final_duration_ms": 90_000}},
    )
    logging_obj: Final = Logging(
        model=SEED_AUDIO_15_MODEL,
        messages="default-message-value",
        stream=False,
        call_type="aaudio_generation",
        start_time=None,
        litellm_call_id="seed-audio-generation",
        function_id="seed-audio-generation",
    )
    assert generation_route.called
    assert b"separate_audio" in request_body
    assert len(response.content.audios) == 2
    assert response.usage is not None
    assert response.usage.duration_ms == 120_000
    assert expected_cost is not None
    assert response._hidden_params["response_cost"] == pytest.approx(expected_cost)
    assert logging_obj._response_cost_calculator(result=response) == pytest.approx(expected_cost)


@pytest.mark.asyncio
async def test_generation_rejects_mixed_roles_before_calling_provider(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    generation_url: Final = "https://ark.ap-southeast.bytepluses.com/api/v3/contents/generations"
    generation_route: Final = respx_mock.post(generation_url).mock(return_value=httpx.Response(500))

    with pytest.raises(litellm.BadRequestError, match=r"cannot be combined"):
        await aaudio_generation(
            model=SEED_AUDIO_15_MODEL,
            content=[
                {"type": "text", "text": "mix"},
                {
                    "type": "audio_url",
                    "role": "separate_audio",
                    "audio_url": {"url": "https://example.com/mix.wav"},
                },
                {
                    "type": "video_url",
                    "role": "dubbing_video",
                    "video_url": {"url": "https://example.com/source.mp4"},
                },
            ],
            custom_llm_provider="byteplus",
            api_key="test-byteplus-key",
        )

    assert not generation_route.called
