"""Offline checks for the TokenHub deployment, Ark polling and wallet debit."""

import json
from pathlib import Path
from typing import Final
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import httpx
import pytest
import yaml

import litellm
from litellm.cost_calculator import completion_cost
from litellm.integrations.xcity_wallet import XcityWalletBilling
from litellm.llms.byteplus.videos.transformation import BytePlusVideoConfig
from litellm.types.router import Deployment, GenericLiteLLMParams
from litellm.types.utils import CredentialItem
from litellm.types.videos.main import VideoObject
from litellm.types.videos.utils import decode_video_id_with_provider

ROOT: Final = Path(__file__).resolve().parents[4]
MODEL: Final = "dreamina-seedance-2-0-mini-260615"
ROUTE: Final = f"byteplus/{MODEL}"
PAYLOAD: Final = ROOT / "gateway/models/seedance-2-0-mini.json"
pytestmark = pytest.mark.usefixtures("local_model_cost_map")


def test_catalog_retains_provisional_prices() -> None:
    from litellm.utils import get_model_info

    info: Final = get_model_info(model="byteplus/dola-seed-asr-streaming-2.0")
    assert info.get("price_provisional") is True


def test_studio_routes_have_positive_packaged_prices() -> None:
    source: Final = json.loads((ROOT / "model_prices_and_context_window.json").read_text())
    packaged: Final = json.loads((ROOT / "litellm/model_prices_and_context_window_backup.json").read_text())
    magi: Final = source["byteplus/magi-2"]
    assert magi == packaged["byteplus/magi-2"]
    assert magi["mode"] == "video_generation"
    assert magi["output_cost_per_second"] > 0
    seedance_26: Final = source["byteplus/dreamina-seedance-2-6-261215"]
    assert seedance_26 == packaged["byteplus/dreamina-seedance-2-6-261215"]
    assert seedance_26["mode"] == "video_generation"
    assert seedance_26["output_cost_per_video_token"] > 0
    assert seedance_26["output_cost_per_second"] > 0
    for resolution in ("720p", "1080p", "4k"):
        assert seedance_26[f"output_cost_per_video_token_{resolution}"] > 0
        assert seedance_26[f"output_cost_per_video_token_{resolution}_with_video"] > 0
    for key in (
        "byteplus/seed-1-8-251228",
        "seed-1-8-251228",
        "byteplus/seed-2-0-code-preview-260328",
        "seed-2-0-code-preview-260328",
        "byteplus/Deepseek-v4-Pro-GA",
        "byteplus/deepseek-v4-pro-ga-260813",
        "deepseek-v4-pro-ga-260813",
        "byteplus/deepseek-v4-1-flash-261017",
    ):
        entry: Final = source[key]
        assert entry == packaged[key]
        assert entry["mode"] == "chat"
        assert entry["input_cost_per_token"] > 0
        assert entry["output_cost_per_token"] > 0
    ga: Final = source["byteplus/deepseek-v4-pro-ga-260813"]
    assert ga["input_cost_per_token"] == source["byteplus/Deepseek-v4-Pro-GA"]["input_cost_per_token"]
    assert ga["output_cost_per_token"] == source["byteplus/Deepseek-v4-Pro-GA"]["output_cost_per_token"]
    assert source["deepseek-v4-pro-ga-260813"]["input_cost_per_token"] == ga["input_cost_per_token"]


def test_mini_deployment_and_packaged_prices() -> None:
    payload: Final = PAYLOAD.read_text()
    deployment: Final = Deployment.model_validate_json(payload)
    assert deployment.model_name == MODEL
    assert deployment.litellm_params.model == ROUTE
    assert deployment.litellm_params.litellm_credential_name == "Byteplus_video"
    assert deployment.litellm_params.api_key is None
    local: Final = yaml.safe_load((ROOT / "dev_config.yaml").read_text())["model_list"]
    (mini,) = [entry for entry in local if entry["model_name"] == MODEL]
    assert mini["litellm_params"]["model"] == ROUTE
    assert json.loads(payload)["model_info"] == {"mode": "video_generation", "access_groups": []}
    assert mini["model_info"]["mode"] == "video_generation"
    assert set(mini["model_info"]["access_groups"]) == {"free", "pro", "team", "xcity-public"}
    source: Final = json.loads((ROOT / "model_prices_and_context_window.json").read_text())[ROUTE]
    packaged: Final = json.loads((ROOT / "litellm/model_prices_and_context_window_backup.json").read_text())
    assert source == packaged[ROUTE]
    for resolution in ("480p", "720p"):
        assert source[f"output_cost_per_video_token_{resolution}"] == 3.5e-6
        assert source[f"output_cost_per_video_token_{resolution}_with_video"] == 2.1e-6


def _submit(task_id: str, with_video: bool, resolution: str) -> VideoObject:
    config: Final = BytePlusVideoConfig()
    params: Final = {"duration": 4, "resolution": resolution, "ratio": "1:1", "generate_audio": False}
    if with_video:
        params["input_reference"] = [{"url": "https://example.org/ref.mp4", "role": "reference_video"}]
    body, _, _ = config.transform_video_create_request(
        MODEL, "A paper boat", "https://example.org", params, GenericLiteLLMParams(), {}
    )
    assert body["model"] == MODEL
    return config.transform_video_create_response(
        MODEL, httpx.Response(200, json={"id": task_id}), MagicMock(), "byteplus", body
    )


def _poll(task_id: str, status: str, resolution: str) -> VideoObject:
    data: Final = {
        "id": task_id,
        "model": MODEL,
        "status": status,
        "duration": 4,
        "resolution": resolution,
        "usage": {"completion_tokens": 38800, "total_tokens": 38800},
    }
    return BytePlusVideoConfig().transform_video_status_retrieve_response(
        httpx.Response(200, json=data), MagicMock(), "byteplus"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("resolution", ["480p", "720p"])
@pytest.mark.parametrize(("with_video", "usd", "credits"), [(False, 0.1358, 190), (True, 0.08148, 114)])
async def test_mini_debit_on_first_success_only(
    monkeypatch: pytest.MonkeyPatch, resolution: str, with_video: bool, usd: float, credits: int
) -> None:
    monkeypatch.delenv("WALLET_BASE_URL", raising=False)
    monkeypatch.delenv("WALLET_SERVICE_TOKEN", raising=False)
    monkeypatch.delenv("KWH_MARKUP", raising=False)
    wallet: Final = XcityWalletBilling()
    wallet.enabled = True
    post: Final = AsyncMock(return_value=httpx.Response(200))
    wallet.async_http_handler = MagicMock(post=post)
    task_id: Final = f"cgt-{uuid4()}"
    created: Final = _submit(task_id, with_video, resolution)
    assert created.usage == {}
    assert _poll(task_id, "running", resolution).usage == {}
    for index in range(2):
        completed = _poll(task_id, "succeeded", resolution)
        cost = completion_cost(
            completion_response=completed, model=MODEL, custom_llm_provider="byteplus", call_type="avideo_status"
        )
        assert cost == pytest.approx(usd if index == 0 else 0)
        await wallet.async_log_success_event(
            {
                "standard_logging_object": {"id": f"poll-{index}", "model": MODEL, "response_cost": cost},
                "litellm_params": {"metadata": {"user_api_key_user_id": "00000000-0000-4000-8000-000000000001"}},
            },
            completed,
            None,
            None,
        )
    post.assert_awaited_once()
    assert post.await_args.kwargs["json"]["amount_credits"] == credits
    assert post.await_args.kwargs["json"]["upstream_model"] == MODEL


def test_failed_reference_does_not_affect_other_jobs() -> None:
    failed_id: Final = f"cgt-{uuid4()}"
    _submit(failed_id, True, "480p")
    text_id: Final = f"cgt-{uuid4()}"
    _submit(text_id, False, "480p")
    assert _poll(failed_id, "failed", "480p").usage == {}
    usage: Final = _poll(text_id, "succeeded", "480p").usage
    assert usage and not usage.get("has_video_input")


@pytest.mark.asyncio
async def test_named_credential_routes_studio_create_and_polls(monkeypatch: pytest.MonkeyPatch) -> None:
    task_id: Final = f"cgt-{uuid4()}"
    credential: Final = CredentialItem(
        credential_name="Byteplus_video",
        credential_info={},
        credential_values={"api_key": "offline-test", "api_base": "https://ark.invalid/api/v3"},
    )
    monkeypatch.setattr(litellm, "credential_list", [credential])
    monkeypatch.setattr(litellm, "callbacks", [])
    requests: Final[list[httpx.Request]] = []

    async def send(client: httpx.AsyncClient, request: httpx.Request, **kwargs: object) -> httpx.Response:
        requests.append(request)
        assert request.url.host == "ark.invalid"
        assert request.headers["authorization"] == "Bearer offline-test"
        if request.method == "POST":
            return httpx.Response(200, json={"id": task_id}, request=request)
        assert request.url.path == f"/api/v3/contents/generations/tasks/{task_id}"
        result = {
            "id": task_id,
            "model": MODEL,
            "status": "succeeded",
            "duration": 4,
            "resolution": "480p",
            "usage": {"completion_tokens": 70000},
        }
        return httpx.Response(200, json=result, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    router: Final = litellm.Router(model_list=[json.loads(PAYLOAD.read_text())], num_retries=0)
    created: Final = await router.avideo_generation(
        model=MODEL,
        prompt="A yellow paper boat",
        seconds="4",
        input_reference=[{"role": "reference_video", "url": "https://example.org/ref.mp4"}],
        extra_body={"resolution": "480p", "ratio": "1:1", "generate_audio": False},
    )
    body: Final = json.loads(requests[0].content)
    assert body["model"] == MODEL and body["duration"] == 4 and body["resolution"] == "480p"
    assert body["content"][1]["type"] == "video_url"
    decoded: Final = decode_video_id_with_provider(created.id)
    alias: Final = router.resolve_model_name_from_model_id(decoded.get("model_id"))
    assert alias == MODEL
    for expected in (0.147, 0.0):
        result = await router.avideo_status(
            video_id=created.id, model=alias, custom_llm_provider=decoded["custom_llm_provider"]
        )
        assert result._hidden_params["response_cost"] == pytest.approx(expected)
    assert [request.method for request in requests] == ["POST", "GET", "GET"]
