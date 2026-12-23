from typing import Final
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import httpx
import pytest

from litellm.constants import LITELLM_PROXY_ADMIN_NAME
from litellm.integrations import xcity_wallet
from litellm.integrations.xcity_wallet import XcityWalletBilling

pytestmark = pytest.mark.asyncio


@pytest.fixture
def wallet(monkeypatch: pytest.MonkeyPatch) -> XcityWalletBilling:
    monkeypatch.setenv("WALLET_BASE_URL", "https://wallet.invalid")
    monkeypatch.setenv("WALLET_SERVICE_TOKEN", "local-only")
    monkeypatch.setenv("KWH_MARKUP", "1.4")
    billing: Final = XcityWalletBilling()
    billing.async_http_handler = MagicMock(post=AsyncMock(return_value=httpx.Response(200)))
    return billing


async def _invoke(
    wallet: XcityWalletBilling, owner: str | None, label: str | None, request: str = "call", cost: float = 0.01
) -> None:
    await wallet.async_log_success_event(
        {
            "standard_logging_object": {"id": request, "model": "example", "response_cost": cost},
            "litellm_params": {"metadata": {"user_api_key_user_id": owner, "user_api_key_end_user_id": label}},
        },
        None,
        None,
        None,
    )


async def test_admin_spend_has_no_wallet_even_with_an_end_user(
    wallet: XcityWalletBilling, monkeypatch: pytest.MonkeyPatch
) -> None:
    internal: Final = MagicMock()
    monkeypatch.setattr(xcity_wallet, "record_internal_cost", internal)
    await _invoke(wallet, LITELLM_PROXY_ADMIN_NAME, None)
    await _invoke(wallet, LITELLM_PROXY_ADMIN_NAME, str(uuid4()))
    assert [call.args[0] for call in internal.call_args_list] == [0.01, 0.01]
    wallet.async_http_handler.post.assert_not_awaited()


async def test_unbound_identity_never_charges_a_request_label(wallet: XcityWalletBilling) -> None:
    for owner in (None, "service", uuid4().hex):
        await _invoke(wallet, owner, str(uuid4()))
    wallet.async_http_handler.post.assert_not_awaited()


async def test_new_metadata_bucket_uses_owner_even_with_a_top_level_end_user(wallet: XcityWalletBilling) -> None:
    owner: Final = str(uuid4())
    await wallet.async_log_success_event(
        {
            "response_cost": 0.005127,
            "litellm_call_id": "audio",
            "litellm_params": {
                "user_api_key_end_user_id": str(uuid4()),
                "litellm_metadata": {"user_api_key_user_id": owner},
                "metadata": {"description": "client label"},
            },
        },
        None,
        None,
        None,
    )
    post: Final = wallet.async_http_handler.post
    post.assert_awaited_once()
    assert post.await_args.kwargs["json"]["user_id"] == owner
    assert post.await_args.kwargs["json"]["amount_credits"] == 7


async def test_authenticated_wallet_is_stable_across_labels_and_retry(wallet: XcityWalletBilling) -> None:
    owner: Final = str(uuid4())
    await _invoke(wallet, owner, "session", "r" * 128)
    await _invoke(wallet, owner, str(uuid4()), "r" * 129)
    await _invoke(wallet, owner, None, "r" * 129)
    await _invoke(wallet, owner, None, "s" * 129)
    await _invoke(wallet, owner, None, cost=0)
    await _invoke(wallet, owner, None, cost=0.000001)
    payloads = [call.kwargs["json"] for call in wallet.async_http_handler.post.await_args_list]
    short, first, retry, other = payloads
    assert short["request_id"] == "r" * 128
    assert first == retry and first["request_id"] != other["request_id"]
    for payload in payloads:
        assert payload["user_id"] == owner
        assert payload["amount_credits"] == 14
        assert 0 < len(payload["request_id"]) <= 128
