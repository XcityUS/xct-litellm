"""Gateway billing tests. Optional Prisma checks use only a disposable loopback database."""

import asyncio
import os
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Final
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
import pytest

import litellm
from litellm.constants import LITELLM_PROXY_ADMIN_NAME
from litellm.integrations.xcity_wallet import XcityWalletBilling
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.byteplus.videos.billing import video_billing
from litellm.llms.byteplus.videos.transformation import BytePlusVideoConfig
from litellm.proxy.video_endpoints.byteplus_billing import (
    TABLE,
    BytePlusLedger,
    billing_scope,
    deliver_pending,
    wallet_request_id,
)
from litellm.proxy.video_endpoints.byteplus_reconciliation import reconcile_pending
from litellm.types.utils import CredentialItem
from litellm.types.videos.main import VideoObject
from litellm.types.videos.utils import encode_video_id_with_provider

if TYPE_CHECKING:
    from psycopg import Connection

pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures("local_model_cost_map")]
MINI: Final = "dreamina-seedance-2-0-mini-260615"
OWNER: Final = "00000000-0000-4000-8000-000000000001"
MIGRATION: Final = (
    Path(__file__).resolve().parents[4]
    / "litellm-proxy-extras/litellm_proxy_extras/migrations/20261221000000_byteplus_video_billing/migration.sql"
)


RECONCILIATION: Final = MIGRATION.parents[1] / "20261221010000_byteplus_video_reconciliation/migration.sql"
KEY_HASH: Final = "b" * 64


@pytest.fixture
def wallet(monkeypatch: pytest.MonkeyPatch) -> XcityWalletBilling:
    monkeypatch.delenv("WALLET_BASE_URL", raising=False)
    monkeypatch.delenv("KWH_MARKUP", raising=False)
    client: Final = XcityWalletBilling()
    client.enabled = True
    client.async_http_handler = MagicMock(post=AsyncMock(return_value=httpx.Response(200)))
    return client


async def _poll(ledger: BytePlusLedger, task_id: str, status: str = "succeeded", tokens: int = 70000) -> VideoObject:
    response: Final = httpx.Response(
        200, json={"id": task_id, "status": status, "duration": 4, "usage": {"completion_tokens": tokens}}
    )
    return await BytePlusVideoConfig().transform_gateway_response(response, ledger)


@pytest.mark.parametrize(
    ("model", "resolution", "reference", "usd"),
    [
        (MINI, "480p", True, 0.147),
        (MINI, "720p", False, 0.245),
        ("dreamina-seedance-2-0-260128", "1080p", True, 0.329),
        ("dreamina-seedance-2-0-260128", "4k", True, 0.168),
        ("dreamina-seedance-2-0-fast-260128", "720p", True, 0.231),
        ("dreamina-seedance-2-5-260628", "720p", True, 0.448),
    ],
)
async def test_restores_trusted_input_and_resolution(
    wallet: XcityWalletBilling, model: str, resolution: str, reference: bool, usd: float
) -> None:
    db: Final = AsyncMock()
    db.query_raw.return_value = [
        dict(owner_id=OWNER, model=model, has_video_input=reference, resolution=resolution, claimed=False)
    ]
    db.execute_raw.return_value = 1
    job: Final = await _poll(BytePlusLedger(db, wallet, OWNER), "cgt-1234")
    assert job.usage and job.usage["provider_reported_cost_usd"] == pytest.approx(usd)
    assert job.usage["has_video_input"] is reference
    assert job.usage["video_resolution"] == resolution
    assert "wallet_debit_queued" not in job.model_dump()
    await wallet.async_log_success_event(
        {
            "response_cost": usd,
            "litellm_call_id": "new-poll",
            "litellm_params": {"metadata": {"user_api_key_user_id": OWNER}},
        },
        job,
        None,
        None,
    )
    wallet.async_http_handler.post.assert_not_awaited()


async def test_gateway_never_falls_back_to_local_claims(wallet: XcityWalletBilling) -> None:
    ledger: Final = BytePlusLedger(None, wallet, OWNER)
    async with billing_scope(ledger):
        assert video_billing.get() is ledger
        with pytest.raises(RuntimeError, match="writer"):
            await ledger.ensure_available(MINI)
        with pytest.raises(RuntimeError, match="writer"):
            await _poll(ledger, "cgt-missing-store")
    assert video_billing.get() is None


async def test_default_resolution_keeps_reference_pricing(wallet: XcityWalletBilling) -> None:
    db: Final = AsyncMock()
    db.query_raw.return_value = [
        dict(
            owner_id=OWNER,
            model="dreamina-seedance-2-0-fast-260128",
            has_video_input=True,
            resolution=None,
            claimed=False,
        )
    ]
    db.execute_raw.return_value = 1
    job: Final = await _poll(BytePlusLedger(db, wallet, OWNER), "cgt-default")
    assert job.usage and job.usage["provider_reported_cost_usd"] == pytest.approx(0.231)


async def test_proxy_routes_bind_and_release_authenticated_billing_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi import FastAPI

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.video_endpoints import endpoints

    app: Final = FastAPI()
    app.include_router(endpoints.router)
    app.dependency_overrides[endpoints.user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id=OWNER, end_user_id="request-label", token=KEY_HASH
    )

    async def process(self: object, **kwargs: object) -> dict[str, str] | bytes:
        scope = video_billing.get()
        assert isinstance(scope, BytePlusLedger)
        assert scope.owner_id == OWNER
        assert scope.key_hash == KEY_HASH
        if kwargs["route_type"] == "avideo_content":
            return b"video"
        return {"route": str(kwargs["route_type"])}

    monkeypatch.setattr(endpoints.ProxyBaseLLMRequestProcessing, "base_process_llm_request", process)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        for prefix in ("/v1/videos", "/videos"):
            created = await client.post(prefix, json={"model": MINI, "prompt": "paper boat"})
            assert created.json() == {"route": "avideo_generation"}
            assert video_billing.get() is None
            poll = await client.get(f"{prefix}/cgt-route-test")
            assert poll.json() == {"route": "avideo_status"}
            assert video_billing.get() is None
            content = await client.get(f"{prefix}/cgt-route-test/content")
            assert content.content == b"video"
            assert video_billing.get() is None


@pytest.mark.parametrize(("status", "claimed"), [("running", False), ("failed", False), ("succeeded", True)])
async def test_checks_owner_even_outside_first_claim(wallet: XcityWalletBilling, status: str, claimed: bool) -> None:
    db: Final = AsyncMock()
    db.query_raw.return_value = [
        dict(owner_id=OWNER, model=MINI, has_video_input=False, resolution="480p", claimed=claimed)
    ]
    with pytest.raises(BaseLLMException) as exc:
        await _poll(BytePlusLedger(db, wallet, "another-user"), "cgt-other", status=status)
    assert exc.value.status_code == 403
    db.execute_raw.assert_not_awaited()


async def test_missing_wallet_or_owner_never_accepts_an_unbillable_job(wallet: XcityWalletBilling) -> None:
    db: Final = AsyncMock()
    with pytest.raises(PermissionError):
        await BytePlusLedger(db, wallet, None).ensure_available(MINI)
    with pytest.raises(PermissionError):
        await BytePlusLedger(db, wallet, "unbound-service").ensure_available(MINI)
    wallet.enabled = False
    ledger: Final = BytePlusLedger(db, wallet, OWNER)
    with pytest.raises(RuntimeError, match="wallet"):
        await ledger.ensure_available(MINI)
    db.query_raw.return_value = [
        dict(owner_id=OWNER, model=MINI, has_video_input=True, resolution="480p", claimed=False)
    ]
    with pytest.raises(RuntimeError, match="wallet"):
        await _poll(ledger, "cgt-unavailable")
    db.execute_raw.assert_not_awaited()


async def test_refuses_mini_without_reference_pricing(
    wallet: XcityWalletBilling, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.video_endpoints import byteplus_billing

    monkeypatch.setattr(byteplus_billing, "get_model_info", lambda **kwargs: {"output_cost_per_second": 1})
    with pytest.raises(RuntimeError, match="prices"):
        await BytePlusLedger(AsyncMock(), wallet, OWNER).ensure_available(f"byteplus/{MINI}")


async def test_download_checks_owner_and_waits_for_reference_usage(wallet: XcityWalletBilling) -> None:
    db: Final = AsyncMock()
    db.query_raw.return_value = [
        dict(owner_id=OWNER, model=MINI, has_video_input=True, resolution="480p", claimed=False)
    ]
    config: Final = BytePlusVideoConfig()
    response: Final = httpx.Response(200, json={"status": "succeeded", "id": "cgt-waiting", "duration": 4})
    for user, status in ((OWNER, 409), ("other", 403)):
        async with billing_scope(BytePlusLedger(db, wallet, user)):
            with pytest.raises(BaseLLMException) as exc:
                await config.async_transform_video_content_response(response, MagicMock())
        assert exc.value.status_code == status
    db.execute_raw.assert_not_awaited()


async def test_legacy_failed_incomplete_and_wrong_owner_do_not_claim(wallet: XcityWalletBilling) -> None:
    db: Final = AsyncMock()
    ledger: Final = BytePlusLedger(db, wallet, OWNER)
    db.query_raw.return_value = []
    assert (await _poll(ledger, "legacy")).usage == {}
    task: Final = dict(owner_id=OWNER, model=MINI, has_video_input=True, resolution="480p", claimed=False)
    db.query_raw.return_value = [task]
    assert (await _poll(ledger, "cgt-a", status="failed")).usage == {}
    waiting = await _poll(ledger, "cgt-a", tokens=0)
    assert waiting.usage == {} and waiting.status == "in_progress"
    with pytest.raises(BaseLLMException) as exc:
        await _poll(BytePlusLedger(db, wallet, "another-user"), "cgt-a")
    assert exc.value.status_code == 403
    db.execute_raw.assert_not_awaited()


async def test_stable_wallet_key_and_terminal_402(wallet: XcityWalletBilling) -> None:
    task_id: Final = "cgt-20261221153816-xxxxx"
    assert wallet_request_id(task_id) == encode_video_id_with_provider(task_id, "byteplus")
    assert len(wallet_request_id("long" * 100)) <= 128
    db: Final = AsyncMock()
    db.query_raw.return_value = [
        {
            "task_id": task_id,
            "owner_id": OWNER,
            "attempts": 1,
            "debit": {"request_id": wallet_request_id(task_id), "user_id": OWNER},
        }
    ]
    wallet.async_http_handler.post.side_effect = httpx.HTTPStatusError(
        "no credits", request=httpx.Request("POST", "https://wallet.invalid"), response=httpx.Response(402)
    )
    assert await deliver_pending(db, wallet) == 1
    assert db.execute_raw.await_args.args[1:] == (task_id, 402, 1)


@pytest.fixture
def postgres_schema() -> Iterator[tuple["Connection", str]]:
    dsn: Final = os.environ.get("BYTEPLUS_TEST_DSN")
    if not dsn:
        pytest.skip("Set BYTEPLUS_TEST_DSN to a disposable loopback PostgreSQL database")
    assert urlsplit(dsn).hostname == "127.0.0.1" and not urlsplit(dsn).query
    import psycopg
    from psycopg import sql

    schema: Final = "video_" + uuid4().hex
    ns: Final = sql.Identifier(schema)
    with psycopg.connect(dsn, autocommit=True) as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(ns))
        try:
            connection.execute(sql.SQL("SET search_path TO {}").format(ns))
            connection.execute(MIGRATION.read_text())
            yield connection, f"{dsn}?schema={schema}"
        finally:
            connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(ns))


@pytest.fixture
def postgres_url(postgres_schema: tuple["Connection", str]) -> str:
    connection, url = postgres_schema
    connection.execute(RECONCILIATION.read_text())
    connection.execute("""
        CREATE TABLE "LiteLLM_UserTable" (user_id text PRIMARY KEY, spend float8 DEFAULT 0);
        CREATE TABLE "LiteLLM_VerificationToken" (token text PRIMARY KEY, user_id text, spend float8 DEFAULT 0,
            total_spend float8 DEFAULT 0);
        CREATE TABLE "LiteLLM_SpendLogs" (request_id text PRIMARY KEY, call_type text, api_key text, "user" text,
            model text, model_group text, custom_llm_provider text, "startTime" timestamp, "endTime" timestamp,
            completion_tokens int, total_tokens int, spend float8, status text);
    """)
    connection.execute('INSERT INTO "LiteLLM_UserTable" (user_id) VALUES (%s)', (OWNER,))
    connection.execute('INSERT INTO "LiteLLM_VerificationToken" (token, user_id) VALUES (%s, %s)', (KEY_HASH, OWNER))
    return url


async def test_postgres_concurrent_claim_and_lost_wallet_ack(wallet: XcityWalletBilling, postgres_url: str) -> None:
    from prisma import Prisma

    url: Final = postgres_url
    first: Final = Prisma(datasource={"url": url})
    second: Final = Prisma(datasource={"url": url})
    async with first, second:
        a: Final = BytePlusLedger(first, wallet, OWNER)
        b: Final = BytePlusLedger(second, wallet, OWNER)
        task: Final = "cgt-" + uuid4().hex
        await a.ensure_available(MINI)
        await BytePlusVideoConfig().transform_gateway_response(
            httpx.Response(200, json={"id": task}),
            a,
            MINI,
            {"resolution": "480p", "content": [{"type": "video_url"}]},
        )
        # Duplicate create responses may never replace original references.
        await BytePlusVideoConfig().transform_gateway_response(httpx.Response(200, json={"id": task}), b, MINI, {})
        polls: Final = await asyncio.gather(*(_poll(a if i % 2 else b, task) for i in range(20)))
        (billable,) = [result for result in polls if result.usage]
        assert all(result.settled_usage == billable.settled_usage for result in polls)
        assert billable.settled_usage and billable.settled_usage.completion_tokens == 70000
        assert billable.usage["has_video_input"] is True
        assert billable.usage["provider_reported_cost_usd"] == pytest.approx(0.147)
        post: Final = wallet.async_http_handler.post
        post.side_effect = [httpx.ReadTimeout("lost receipt"), httpx.Response(200)]
        claimed: Final = await asyncio.gather(deliver_pending(first, wallet), deliver_pending(second, wallet))
        assert sum(claimed) == 1 and post.await_count == 1
        assert await deliver_pending(first, wallet) == 0
    async with Prisma(datasource={"url": url}) as restarted:
        replay = await _poll(BytePlusLedger(restarted, wallet, OWNER), task, tokens=0)
        assert replay.usage == {}
        assert replay.settled_usage == billable.settled_usage
        await restarted.execute_raw(f"UPDATE {TABLE} SET retry_at = now() WHERE task_id = $1", task)
        assert await deliver_pending(restarted, wallet) == 1
        assert await deliver_pending(restarted, wallet) == 0
        assert post.await_count == 2
        original, retry = (call.kwargs["json"] for call in post.await_args_list)
        assert original == retry
        assert retry["request_id"] == wallet_request_id(task)
        assert retry["amount_credits"] == 206
        assert retry["user_id"] == OWNER


@pytest.fixture
def ark(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    from litellm.proxy import proxy_server

    account: Final = CredentialItem(
        credential_name="Byteplus_video",
        credential_values={"api_key": "local-only", "api_base": "https://ark.invalid/api/v3"},
        credential_info={},
    )
    monkeypatch.setattr(litellm, "credential_list", [account])
    monkeypatch.setattr(proxy_server, "reseed_spend_counter_from_db", AsyncMock())
    monkeypatch.setattr(proxy_server, "disable_spend_logs", False)
    return AsyncMock()


def _success(task: str, tokens: int = 70000) -> httpx.Response:
    return httpx.Response(
        200,
        json={"id": task, "status": "succeeded", "model": MINI, "duration": 4, "usage": {"completion_tokens": tokens}},
    )


async def _submit(ledger: BytePlusLedger, task: str) -> None:
    await BytePlusVideoConfig().transform_gateway_response(
        httpx.Response(200, json={"id": task}),
        ledger,
        MINI,
        {"resolution": "480p", "content": [{"type": "video_url"}]},
    )


@pytest.mark.parametrize("background", [False, True])
async def test_ark_endpoint_uses_registered_price_after_restart(
    postgres_url: str,
    wallet: XcityWalletBilling,
    ark: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
    background: bool,
) -> None:
    from prisma import Prisma

    from litellm.proxy import proxy_server

    task: Final = "cgt-endpoint"
    endpoint: Final = "ep-local-only"
    alias: Final = "dreamina-seedance-2-5-260628"
    deployment: Final = {
        "model_name": alias,
        "litellm_params": {"model": f"byteplus/{endpoint}", "litellm_credential_name": "Byteplus_video"},
    }
    monkeypatch.setattr(litellm, "callbacks", [])
    router: Final = litellm.Router(model_list=[deployment], num_retries=0)
    monkeypatch.setattr(proxy_server, "llm_router", router)
    info: Final = proxy_server.get_litellm_model_info(deployment)
    assert info["output_cost_per_video_token_480p_with_video"] == pytest.approx(6.4e-6)

    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    async def generate(client: AsyncHTTPHandler, url: str, **kwargs: object) -> httpx.Response:
        request: Final = httpx.Request("POST", url)
        assert request.url.host == "ark.invalid"
        return httpx.Response(200, json={"id": task}, request=request)

    async with Prisma(datasource={"url": postgres_url}) as db:
        with monkeypatch.context() as patch:
            patch.setattr(AsyncHTTPHandler, "post", generate)
            async with billing_scope(BytePlusLedger(db, wallet, OWNER, key_hash=KEY_HASH)):
                await router.avideo_generation(
                    model=alias,
                    prompt="A boat",
                    seconds="4",
                    input_reference=[{"role": "reference_video", "url": "https://cdn.invalid/ref.mp4"}],
                    extra_body={"resolution": "480p", "ratio": "1:1"},
                )
        [row] = await db.query_raw(f"SELECT model, provider_model FROM {TABLE}")
        assert row == {"model": alias, "provider_model": endpoint}

    monkeypatch.setattr(proxy_server, "llm_router", None)
    async with Prisma(datasource={"url": postgres_url}) as restarted:
        if background:
            await restarted.execute_raw(f"UPDATE {TABLE} SET poll_at = now()")
            ark.return_value = httpx.Response(200, json={**_success(task).json(), "model": endpoint})
            async with httpx.AsyncClient(transport=httpx.MockTransport(ark)) as client:
                assert await reconcile_pending(restarted, wallet, client) == 1
        else:
            result = await _poll(BytePlusLedger(restarted, wallet, OWNER), task)
            assert result.wallet_debit_queued
            assert result.settled_usage and result.settled_usage.provider_reported_cost_usd == pytest.approx(0.448)
        assert await deliver_pending(restarted, wallet) == 1
        payment = wallet.async_http_handler.post.await_args.kwargs["json"]
        assert payment["amount_credits"] == 627 and payment["upstream_model"] == f"byteplus/{alias}"
        assert await deliver_pending(restarted, wallet) == 0


async def test_unregistered_or_ambiguous_endpoints_stop_before_generation(
    wallet: XcityWalletBilling, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server

    params: Final = {"model": "byteplus/ep-duplicate"}
    routes: Final = [{"model_name": name, "litellm_params": params} for name in (MINI, "another")]
    monkeypatch.setattr(proxy_server, "llm_router", MagicMock(model_list=routes))
    for model in ("ep-missing", "ep-duplicate"):
        with pytest.raises(RuntimeError, match="ambiguous"):
            await BytePlusLedger(AsyncMock(), wallet, OWNER).ensure_available(model)


async def test_download_first_records_usage_once(
    postgres_url: str, wallet: XcityWalletBilling, ark: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    from prisma import Prisma

    from litellm.llms.byteplus.videos import transformation

    task: Final = "cgt-content"
    response: Final = httpx.Response(
        200, json={**_success(task).json(), "content": {"video_url": "https://cdn.invalid/test.mp4"}}
    )
    client: Final = AsyncMock()
    client.get.return_value = httpx.Response(200, content=b"video", request=httpx.Request("GET", "https://cdn.invalid"))
    monkeypatch.setattr(transformation, "get_async_httpx_client", lambda **kwargs: client)
    async with Prisma(datasource={"url": postgres_url}) as db:
        ledger: Final = BytePlusLedger(db, wallet, OWNER, key_hash=KEY_HASH)
        await _submit(ledger, task)
        async with billing_scope(ledger):
            for _ in range(2):
                assert await BytePlusVideoConfig().async_transform_video_content_response(response, MagicMock()) == b"video"
        assert (await _poll(ledger, task)).usage == {}
        [row] = await db.query_raw('SELECT spend FROM "LiteLLM_SpendLogs"')
        assert row["spend"] == pytest.approx(0.147)
        [account] = await db.query_raw('SELECT spend FROM "LiteLLM_UserTable"')
        assert account["spend"] == pytest.approx(0.147)
        [key] = await db.query_raw('SELECT spend, total_spend FROM "LiteLLM_VerificationToken"')
        assert key["spend"] == key["total_spend"] == pytest.approx(0.147)
        wallet.async_http_handler.post.return_value = httpx.Response(200)
        assert await deliver_pending(db, wallet) == 1
        assert await deliver_pending(db, wallet) == 0
        wallet.async_http_handler.post.assert_awaited_once()


@pytest.mark.parametrize("background", [True, False])
async def test_admin_video_records_cost_once_without_a_personal_debit(
    postgres_url: str, wallet: XcityWalletBilling, ark: AsyncMock, background: bool
) -> None:
    from prisma import Prisma

    owner: Final = LITELLM_PROXY_ADMIN_NAME
    task: Final = "cgt-" + uuid4().hex
    async with Prisma(datasource={"url": postgres_url}) as db:
        ledger: Final = BytePlusLedger(db, wallet, owner)
        await ledger.ensure_available(MINI)
        await _submit(ledger, task)
        if background:
            await db.execute_raw(f"UPDATE {TABLE} SET poll_at=now()")
            ark.return_value = _success(task)
            async with httpx.AsyncClient(transport=httpx.MockTransport(ark)) as client:
                assert await reconcile_pending(db, wallet, client) == 1
                assert await reconcile_pending(db, wallet, client) == 0
            [spend] = await db.query_raw('SELECT "user", spend FROM "LiteLLM_SpendLogs"')
            assert spend["user"] == owner and spend["spend"] > 0
        else:
            polls = await asyncio.gather(*(_poll(ledger, task) for _ in range(5)))
            (won,) = [poll for poll in polls if poll.usage]
            assert won.settled_usage and won.settled_usage.provider_reported_cost_usd > 0
        replay = await _poll(ledger, task)
        assert replay.settled_usage and not replay.usage
        [row] = await db.query_raw(f"SELECT poll_status, debit, retry_at, wallet_status, poll_at FROM {TABLE}")
        assert row == {
            "poll_status": "internal",
            "debit": None,
            "retry_at": None,
            "wallet_status": None,
            "poll_at": None,
        }
        assert await deliver_pending(db, wallet) == 0
        wallet.async_http_handler.post.assert_not_awaited()


@pytest.mark.parametrize(
    ("owner", "target", "internal"),
    [
        (LITELLM_PROXY_ADMIN_NAME, LITELLM_PROXY_ADMIN_NAME, True),
        (LITELLM_PROXY_ADMIN_NAME, OWNER, False),
        (OWNER, LITELLM_PROXY_ADMIN_NAME, False),
        ("unbound", "unbound", False),
    ],
)
async def test_legacy_delivery_requires_a_matching_wallet_owner(
    postgres_url: str, wallet: XcityWalletBilling, owner: str, target: str, internal: bool
) -> None:
    from prisma import Prisma

    async with Prisma(datasource={"url": postgres_url}) as db:
        await db.execute_raw(
            f"""INSERT INTO {TABLE}
            (task_id, owner_id, model, has_video_input, claimed_at, poll_status, debit, retry_at)
            VALUES ('old-task', $1, $2, false, now(), 'claimed',
                jsonb_build_object('user_id', $3::text, 'amount_credits', 12), now())""",
            owner,
            MINI,
            target,
        )
        assert await deliver_pending(db, wallet) == 1
        assert await deliver_pending(db, wallet) == 0
        [row] = await db.query_raw(f"SELECT poll_status, debit, retry_at, wallet_status FROM {TABLE}")
        assert row["wallet_status"] is None
        assert row["poll_status"] == ("internal" if internal else "claimed")
        assert (row["debit"] is None) == internal
        assert (row["retry_at"] is None) == internal
        wallet.async_http_handler.post.assert_not_awaited()


async def test_unattended_job_survives_restart_and_lost_wallet_receipt(
    postgres_url: str, wallet: XcityWalletBilling, ark: AsyncMock
) -> None:
    from prisma import Prisma

    from litellm.proxy import proxy_server

    task: Final = "cgt-unattended"
    source: Final = {"url": postgres_url}
    ark.side_effect = [httpx.Response(200, json={"id": task, "status": "running"}), _success(task, 0), _success(task)]
    async with httpx.AsyncClient(transport=httpx.MockTransport(ark)) as client:
        async with Prisma(datasource=source) as submitter:
            await _submit(BytePlusLedger(submitter, wallet, OWNER, key_hash=KEY_HASH), task)
            assert await reconcile_pending(submitter, wallet, client) == 0
            ark.assert_not_awaited()
        async with Prisma(datasource=source) as a, Prisma(datasource=source) as b:
            for attempt, status in enumerate(("running", "missing_usage", "claimed"), start=1):
                await a.execute_raw(f"UPDATE {TABLE} SET poll_at = now()")
                counts = await asyncio.gather(
                    reconcile_pending(a, wallet, client), reconcile_pending(b, wallet, client)
                )
                assert sum(counts) == 1 and ark.await_count == attempt
                [row] = await a.query_raw(f"SELECT poll_status, poll_at IS NULL AS stopped, debit FROM {TABLE}")
                assert row["poll_status"] == status and row["stopped"] is (status == "claimed")
                if status != "claimed":
                    assert row["debit"] is None
                assert await reconcile_pending(a, wallet, client) == 0
            request = ark.await_args.args[0]
            assert (
                request.method == "GET"
                and request.url == f"https://ark.invalid/api/v3/contents/generations/tasks/{task}"
            )
            assert request.headers["authorization"] == "Bearer local-only"
            post = wallet.async_http_handler.post
            post.side_effect = [httpx.ReadTimeout("lost receipt"), httpx.Response(200)]
            assert sum(await asyncio.gather(deliver_pending(a, wallet), deliver_pending(b, wallet))) == 1
            assert await deliver_pending(a, wallet) == 0
        async with Prisma(datasource=source) as restarted:
            assert await reconcile_pending(restarted, wallet, client) == 0
            await restarted.execute_raw(f"UPDATE {TABLE} SET retry_at = now()")
            assert await deliver_pending(restarted, wallet) == 1
            assert await deliver_pending(restarted, wallet) == 0
            first, replay = (call.kwargs["json"] for call in post.await_args_list)
            assert first == replay and first["request_id"] == wallet_request_id(task)
            assert first["user_id"] == OWNER and first["amount_credits"] == 206
            result = await _poll(BytePlusLedger(restarted, wallet, OWNER), task)
            assert result.usage == {} and result.settled_usage and result.settled_usage.has_video_input
            [spend] = await restarted.query_raw(
                """SELECT u.spend AS account, k.spend AS key_spend, k.total_spend, l.spend, l.request_id, l.completion_tokens
                FROM "LiteLLM_UserTable" u JOIN "LiteLLM_VerificationToken" k ON k.user_id = u.user_id
                JOIN "LiteLLM_SpendLogs" l ON l.api_key = k.token AND l."user" = u.user_id"""
            )
            assert (
                spend["account"] == spend["key_spend"] == spend["total_spend"] == spend["spend"] == pytest.approx(0.147)
            )
            assert spend["request_id"] == first["request_id"] and spend["completion_tokens"] == 70000
            assert proxy_server.reseed_spend_counter_from_db.await_count == 2


@pytest.mark.parametrize(
    ("response", "expected", "terminal"),
    [
        (httpx.Response(200, json={"id": "other", "status": "succeeded"}), "task_mismatch", False),
        (httpx.Response(200, json={"id": "job", "status": "succeeded", "model": "other"}), "model_mismatch", False),
        (httpx.Response(200, json={"id": "job", "status": "queued"}), "queued", False),
        (httpx.Response(200, json={"id": "job", "status": "failed"}), "failed", True),
        (httpx.Response(200, json={"id": "job", "status": "cancelled"}), "cancelled", True),
        (httpx.Response(200, json={"id": "job", "status": "expired"}), "expired", True),
        (httpx.Response(302, headers={"Location": "https://other.invalid/"}), "http_302", False),
        (httpx.Response(429), "http_429", False),
        (httpx.ReadTimeout("interrupted"), "poll_error", False),
    ],
)
async def test_never_charges_an_unconfirmed_generation(
    wallet: XcityWalletBilling, ark: AsyncMock, response: httpx.Response | Exception, expected: str, terminal: bool
) -> None:
    db: Final = AsyncMock()
    db.query_raw.return_value = [dict(task_id="job", model=MINI, owner_id=OWNER, poll_attempts=4)]
    ark.side_effect = [response]
    async with httpx.AsyncClient(transport=httpx.MockTransport(ark)) as client:
        assert await reconcile_pending(db, wallet, client) == 1
    ark.assert_awaited_once()
    db.query_raw.assert_awaited_once()
    db.execute_raw.assert_awaited_once()
    assert db.execute_raw.await_args.args[1:] == ("job", 4, expected, terminal)
    wallet.async_http_handler.post.assert_not_awaited()


async def test_lost_lease_cannot_settle_or_stop_a_newer_poll(
    postgres_url: str, wallet: XcityWalletBilling, ark: AsyncMock
) -> None:
    from prisma import Prisma

    task: Final = "cgt-interrupted"
    started: Final = asyncio.Event()
    finish: Final = asyncio.Event()

    async def hang(request: httpx.Request) -> httpx.Response:
        started.set()
        await finish.wait()
        return _success(task)

    source: Final = {"url": postgres_url}
    async with Prisma(datasource=source) as first, Prisma(datasource=source) as second:
        await _submit(BytePlusLedger(first, wallet, OWNER), task)
        await first.execute_raw(f"UPDATE {TABLE} SET poll_at = now()")
        ark.side_effect = [httpx.Response(503), _success(task)]
        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(hang)) as slow,
            httpx.AsyncClient(transport=httpx.MockTransport(ark)) as client,
        ):
            late = asyncio.create_task(reconcile_pending(first, wallet, slow))
            try:
                await asyncio.wait_for(started.wait(), timeout=5)
                assert await reconcile_pending(second, wallet, client) == 0
                await second.execute_raw(f"UPDATE {TABLE} SET poll_at = now()")
                assert await reconcile_pending(second, wallet, client) == 1
            finally:
                finish.set()
                await late
            [job] = await second.query_raw(f"SELECT poll_status, claimed_at, poll_at > now() AS delayed FROM {TABLE}")
            assert job == {"poll_status": "http_503", "claimed_at": None, "delayed": True}
            await second.execute_raw(f"UPDATE {TABLE} SET poll_at = now()")
            assert await reconcile_pending(second, wallet, client) == 1
            assert await deliver_pending(first, wallet) == 1
            wallet.async_http_handler.post.assert_awaited_once()


async def test_concurrent_foreground_and_background_settle_exactly_once(
    postgres_url: str, wallet: XcityWalletBilling, ark: AsyncMock
) -> None:
    from prisma import Prisma

    source: Final = {"url": postgres_url}
    task: Final = "cgt-race"
    ark.return_value = _success(task)
    async with (
        Prisma(datasource=source) as first,
        Prisma(datasource=source) as second,
        httpx.AsyncClient(transport=httpx.MockTransport(ark)) as client,
    ):
        ledger: Final = BytePlusLedger(first, wallet, OWNER)
        await _submit(ledger, task)
        await first.execute_raw(f"UPDATE {TABLE} SET poll_at = now()")
        _, *results = await asyncio.gather(
            reconcile_pending(second, wallet, client), *(_poll(ledger, task) for _ in range(8))
        )
        assert all(result.settled_usage for result in results)
        [row] = await first.query_raw('SELECT COUNT(*) AS background FROM "LiteLLM_SpendLogs"')
        assert row["background"] + sum(bool(result.usage) for result in results) == 1
        assert await reconcile_pending(second, wallet, client) == 0
        assert sum(await asyncio.gather(deliver_pending(first, wallet), deliver_pending(second, wallet))) == 1
        wallet.async_http_handler.post.assert_awaited_once()


async def test_terminal_and_overdue_tasks_stop_without_a_debit(
    postgres_url: str, wallet: XcityWalletBilling, ark: AsyncMock
) -> None:
    from prisma import Prisma

    def reply(request: httpx.Request) -> httpx.Response:
        task = request.url.path.split("/")[-1]
        if task == "expired-window":
            return httpx.Response(404)
        return httpx.Response(200, json={"id": task, "status": "failed"})

    ark.side_effect = reply
    async with (
        Prisma(datasource={"url": postgres_url}) as db,
        httpx.AsyncClient(transport=httpx.MockTransport(ark)) as client,
    ):
        ledger: Final = BytePlusLedger(db, wallet, OWNER, key_hash="never-store-a-raw-key")
        await _submit(ledger, "failed")
        await _submit(ledger, "expired-window")
        await db.execute_raw(
            f"UPDATE {TABLE} SET created_at = now() - interval '8 days' WHERE task_id = 'expired-window'"
        )
        await db.execute_raw(f"UPDATE {TABLE} SET poll_at = now()")
        assert await reconcile_pending(db, wallet, client) == 2
        assert await reconcile_pending(db, wallet, client) == 0
        rows = await db.query_raw(
            f"SELECT poll_status FROM {TABLE} WHERE poll_at IS NULL AND key_hash IS NULL AND claimed_at IS NULL"
        )
        assert {row["poll_status"] for row in rows} == {"failed", "http_404"}
        assert await deliver_pending(db, wallet) == 0
        wallet.async_http_handler.post.assert_not_awaited()


async def test_migration_never_enrolls_historical_jobs(postgres_schema: tuple["Connection", str]) -> None:
    connection, _ = postgres_schema
    connection.execute(
        f"""INSERT INTO {TABLE} (task_id, owner_id, model, has_video_input, created_at, claimed_at) VALUES
            ('active', 'owner', 'model', true, now() - interval '2 minutes', NULL),
            ('new', 'owner', 'model', true, now(), NULL),
            ('old', 'owner', 'model', true, now() - interval '8 days', NULL),
            ('claimed', 'owner', 'model', true, now(), now()),
            ('anonymous', NULL, 'model', true, now(), NULL)"""
    )
    connection.execute(RECONCILIATION.read_text())
    scheduled = connection.execute(
        f"SELECT task_id, poll_at > now() FROM {TABLE} WHERE poll_at IS NOT NULL ORDER BY task_id"
    ).fetchall()
    assert scheduled == []


async def test_missing_credential_is_retried_and_never_leaks_a_user_key(
    wallet: XcityWalletBilling, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.video_endpoints import byteplus_reconciliation

    db: Final = AsyncMock()
    db.query_raw.return_value = [dict(task_id="job", model=MINI, owner_id=OWNER, poll_attempts=1)]
    client: Final = AsyncMock()
    monkeypatch.setattr(litellm, "credential_list", [])
    monkeypatch.setattr(byteplus_reconciliation, "get_secret_str", lambda _: None)
    assert await reconcile_pending(db, wallet, client) == 1
    client.get.assert_not_awaited()
    assert db.execute_raw.await_args.args[1:] == ("job", 1, "configuration_error", False)
    monkeypatch.setattr(byteplus_reconciliation, "get_secret_str", {"BYTEPLUS_API_KEY": "dev-only"}.get)
    client.get.return_value = httpx.Response(200, json={"id": "job", "status": "running"})
    assert await reconcile_pending(db, wallet, client) == 1
    assert client.get.await_args.kwargs["headers"]["Authorization"] == "Bearer dev-only"
    assert db.execute_raw.await_args.args[1:] == ("job", 1, "running", False)
    wallet.enabled = False
    assert await reconcile_pending(db, wallet, client) == 0
    client.get.assert_awaited_once()


@pytest.mark.parametrize(("disable_updates", "disable_logs"), [(True, False), (False, True)])
async def test_background_wallet_debit_respects_spend_logging_settings(
    postgres_url: str,
    wallet: XcityWalletBilling,
    ark: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
    disable_updates: bool,
    disable_logs: bool,
) -> None:
    from prisma import Prisma

    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "disable_spend_logs", disable_logs)
    monkeypatch.setitem(proxy_server.general_settings, "disable_spend_updates", disable_updates)
    ark.return_value = _success("job")
    async with (
        Prisma(datasource={"url": postgres_url}) as db,
        httpx.AsyncClient(transport=httpx.MockTransport(ark)) as client,
    ):
        await _submit(BytePlusLedger(db, wallet, OWNER, key_hash=KEY_HASH), "job")
        await db.execute_raw(f"UPDATE {TABLE} SET poll_at = now()")
        assert await reconcile_pending(db, wallet, client) == 1
        assert await deliver_pending(db, wallet) == 1
        assert await db.query_raw('SELECT request_id FROM "LiteLLM_SpendLogs"') == []
        [row] = await db.query_raw('SELECT spend FROM "LiteLLM_UserTable"')
        assert row["spend"] == pytest.approx(0 if disable_updates else 0.147)


@pytest.mark.asyncio
async def test_publication_requires_mini_credential_and_migrations(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.management_endpoints import public_model_preflight as check

    db = MagicMock()
    monkeypatch.setattr(check, "writer_db", lambda: db)
    monkeypatch.setattr(check, "xcity_wallet_billing_instance", MagicMock(enabled=True, markup=1.4))
    name = "dreamina-seedance-2-0-mini-260615"
    route = {
        "model_name": name,
        "model_info": {"mode": "video_generation"},
        "litellm_params": {"model": f"byteplus/{name}", "litellm_credential_name": "Byteplus_video"},
    }
    for results, expected in [
        ([[], []], [name]),
        ([[], [1], RuntimeError("no ledger")], [name]),
        ([[], [1], []], []),
    ]:
        db.query_raw = AsyncMock(side_effect=results)
        status = await check.publication_preflight([route])
        assert status["unready"] == expected
    db.execute_raw.assert_not_called()


@pytest.mark.asyncio
async def test_publication_preflight_is_admin_only() -> None:
    from fastapi import HTTPException

    from litellm.proxy import proxy_server
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth

    caller = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER)
    with pytest.raises(HTTPException) as denied:
        await proxy_server.model_info_v1(user_api_key_dict=caller, xct_preflight=True)
    assert denied.value.status_code == 403


@pytest.mark.asyncio
async def test_publication_compares_every_db_row_without_exposing_credentials(
    postgres_url: str, wallet: XcityWalletBilling, monkeypatch: pytest.MonkeyPatch
) -> None:
    from prisma import Prisma

    from litellm.proxy.management_endpoints import public_model_preflight as check

    monkeypatch.setattr(check, "xcity_wallet_billing_instance", wallet)
    async with Prisma(datasource={"url": postgres_url}) as db:
        monkeypatch.setattr(check, "writer_db", lambda: db)
        await db.execute_raw(
            'CREATE TABLE "LiteLLM_ProxyModelTable" (model_id text, model_name text, '
            'model_info jsonb, blocked boolean, litellm_params jsonb)'
        )
        await db.execute_raw(
            """INSERT INTO "LiteLLM_ProxyModelTable" VALUES
               ('one','alias','{"access_groups":["xcity-public"]}',false,'{"private":"test"}'),
               ('two','alias','{"team_id":"private"}',true,null)"""
        )
        report = await check.publication_preflight([])
        assert sorted(report["inventory"], key=lambda row: row["id"]) == [
            {"id": "one", "name": "alias", "groups": ["xcity-public"], "scoped": False, "blocked": False},
            {"id": "two", "name": "alias", "groups": None, "scoped": True, "blocked": True},
        ]
