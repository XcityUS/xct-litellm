import asyncio
from typing import Final

import httpx
import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from starlette.types import Receive, Scope, Send

import litellm
from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLMRoutes, ProxyException, UserAPIKeyAuth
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


@pytest.mark.asyncio
async def test_provider_errors_keep_their_status_and_are_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []

    async def provider(scope: Scope, receive: Receive, send: Send) -> None:
        calls.append(scope["path"])
        await JSONResponse({"error": {"code": "InvalidParameter", "message": "video too short"}}, 503)(
            scope, receive, send
        )

    server = uvicorn.Server(uvicorn.Config(provider, host="127.0.0.1", port=0, log_level="error", lifespan="off"))
    serving = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    model: Final = "dola-seed-audio-1-5-261128"
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": model,
                    "litellm_params": {
                        "model": f"byteplus/{model}",
                        "api_key": "test",
                        "api_base": f"http://127.0.0.1:{port}",
                    },
                }
            ]
        ),
    )
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(api_key="test")
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as client:
            with pytest.raises(ProxyException, match="video too short") as raised:
                await client.post(
                    "/v1/audio/generations", json={"model": model, "content": [{"type": "text", "text": "rain"}]}
                )
    finally:
        server.should_exit = True
        await serving
    assert raised.value.code == "503"
    assert len(calls) == 1
