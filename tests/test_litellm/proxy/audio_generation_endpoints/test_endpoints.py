from typing import Final

from fastapi import FastAPI
from fastapi.testclient import TestClient

from litellm.proxy._types import LiteLLMRoutes
from litellm.proxy.audio_generation_endpoints.endpoints import router
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.types.utils import API_ROUTE_TO_CALL_TYPES, CallTypes


def test_audio_generation_route_is_registered() -> None:
    paths: Final = {route.path for route in router.routes}
    openai_routes: Final = LiteLLMRoutes.openai_routes.value
    assert "/v1/audio/generations" in paths
    assert "/audio/generations" in paths
    assert "/v1/audio/generations" in openai_routes
    assert "/audio/generations" in openai_routes
    assert API_ROUTE_TO_CALL_TYPES.get("/v1/audio/generations") == (CallTypes.aaudio_generation,)
    assert API_ROUTE_TO_CALL_TYPES.get("/audio/generations") == (CallTypes.aaudio_generation,)


def test_audio_generation_rejects_invalid_body_before_provider_call() -> None:
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[user_api_key_auth] = lambda: None
    client: Final = TestClient(app)

    response: Final = client.post(
        "/v1/audio/generations",
        json={
            "model": "dola-seed-audio-1-5-261128",
            "content": [
                {
                    "type": "video_url",
                    "role": "dubbing_video",
                    "video_url": {"url": "data:video/mp4;base64,AAAA"},
                }
            ],
            "dubbing_config": {"target_language": "en"},
        },
    )

    assert response.status_code == 400
    assert "video url" in response.text
