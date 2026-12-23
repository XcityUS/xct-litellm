"""BytePlus task state and wallet delivery, shared by all gateway workers."""

import asyncio
import json
import math
import re
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from typing import Final, Protocol, cast
from uuid import NAMESPACE_URL, uuid5

import httpx
from pydantic import BaseModel, TypeAdapter

from litellm._logging import verbose_proxy_logger as logger
from litellm.constants import LITELLM_PROXY_ADMIN_NAME
from litellm.integrations.xcity_wallet import XcityWalletBilling, is_wallet_user, record_internal_cost
from litellm.llms.byteplus.videos.billing import video_billing
from litellm.llms.openai.cost_calculation import video_generation_cost
from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper
from litellm.types.videos.main import SettledVideoUsage, VideoObject
from litellm.types.videos.utils import encode_video_id_with_provider
from litellm.utils import get_model_info

TABLE: Final = '"LiteLLM_BytePlusVideoTask"'
_CLAIM: Final = f"""UPDATE {TABLE} SET claimed_at = now(), debit = $2::jsonb,
    settled_usage = $3::jsonb, retry_at = CASE WHEN $2::jsonb IS NOT NULL THEN now() END,
    poll_at = NULL, poll_status = CASE WHEN $2::jsonb IS NULL THEN 'internal' ELSE 'claimed' END
    WHERE task_id = $1 AND claimed_at IS NULL"""


class Writer(Protocol):
    async def query_raw(self, query: str, *args: object) -> object: ...
    async def execute_raw(self, query: str, *args: object) -> int: ...


def writer_db() -> Writer | None:
    from litellm.proxy.proxy_server import prisma_client

    db: Final = getattr(prisma_client, "db", None)
    if db is None:
        return None
    return cast(Writer, db.writer if isinstance(db, RoutingPrismaWrapper) else db)


class Task(BaseModel):
    model: str
    owner_id: str | None
    has_video_input: bool
    resolution: str | None
    claimed: bool
    settled_usage: SettledVideoUsage | None = None


class Delivery(BaseModel):
    task_id: str
    owner_id: str | None
    debit: dict[str, object]
    attempts: int


class BackgroundSpend(BaseModel):
    owner_id: str
    key_hash: str | None


TASKS: Final = TypeAdapter(tuple[Task, ...])
DELIVERIES: Final = TypeAdapter(tuple[Delivery, ...])
_SPEND: Final = TypeAdapter(tuple[BackgroundSpend, ...])


def wallet_request_id(task_id: str) -> str:
    # Preserve the wallet key used by legacy status callbacks. The POST id
    # includes a model name and the GET id doesn't. Never use a poll's call id.
    legacy: Final = encode_video_id_with_provider(task_id, "byteplus")
    return legacy if len(legacy) <= 128 else f"byteplus:{uuid5(NAMESPACE_URL, task_id)}"


def _billing_name(model: str) -> str:
    name: Final = model.removeprefix("byteplus/")
    if not name.startswith("ep-"):
        return name

    # Only router configuration can bind an Ark endpoint to a rate. Never trust
    # a public alias supplied in request metadata or in the status response.
    from litellm.proxy.proxy_server import llm_router

    if llm_router is None:
        raise RuntimeError("Missing BytePlus endpoint configuration")
    aliases: Final = {
        entry["model_name"]
        for entry in llm_router.model_list
        if entry["litellm_params"].get("model") == f"byteplus/{name}"
        or (
            entry["litellm_params"].get("custom_llm_provider") == "byteplus"
            and entry["litellm_params"].get("model") == name
        )
    }
    if len(aliases) != 1:
        raise RuntimeError("Missing or ambiguous BytePlus endpoint pricing")
    return next(iter(aliases))


@dataclass(frozen=True, slots=True)
class BytePlusLedger:
    db: Writer | None
    wallet: XcityWalletBilling
    owner_id: str | None
    key_hash: str | None = None
    poll_attempt: int | None = None
    pricing_model: str | None = None

    @property
    def writer(self) -> Writer:
        if self.db is None:
            raise RuntimeError("BytePlus video billing requires a database writer")
        return self.db

    def _require_wallet(self) -> None:
        if self.owner_id != LITELLM_PROXY_ADMIN_NAME and not is_wallet_user(self.owner_id):
            raise PermissionError("BytePlus requires an authenticated wallet owner")
        if not self.wallet.enabled or not math.isfinite(self.wallet.markup) or self.wallet.markup <= 0:
            raise RuntimeError("BytePlus requires a configured wallet")

    async def ensure_available(self, model: str) -> "BytePlusLedger":
        self._require_wallet()
        await self.writer.query_raw(
            f"SELECT task_id, settled_usage, key_hash, provider_model, poll_at, poll_attempts, poll_status "
            f"FROM {TABLE} LIMIT 0"
        )
        name: Final = _billing_name(model)
        info: Final = get_model_info(model=name, custom_llm_provider="byteplus")
        if name == "dreamina-seedance-2-0-mini-260615":
            rates: Final = (
                info.get("output_cost_per_video_token_480p"),
                info.get("output_cost_per_video_token_480p_with_video"),
                info.get("output_cost_per_video_token_720p"),
                info.get("output_cost_per_video_token_720p_with_video"),
            )
            if not all(rate is not None and math.isfinite(rate) and rate > 0 for rate in rates):
                raise RuntimeError("Missing Seedance Mini video prices")
        if info.get("mode") != "video_generation" or not any(
            rate is not None and math.isfinite(rate) and rate > 0
            for rate in (info.get("output_cost_per_video_token"), info.get("output_cost_per_second"))
        ):
            raise RuntimeError("Missing BytePlus video prices")
        return replace(self, pricing_model=name)

    async def _task(self, task_id: str) -> Task | None:
        rows: Final = TASKS.validate_python(
            await self.writer.query_raw(
                f"""SELECT owner_id, model, has_video_input, resolution, claimed_at IS NOT NULL AS claimed,
                settled_usage FROM {TABLE} WHERE task_id = $1""",
                task_id,
            )
        )
        if not rows:
            return None
        if not self.owner_id or rows[0].owner_id != self.owner_id:
            raise PermissionError("BytePlus video task belongs to another account")
        return rows[0]

    async def process(
        self,
        video: VideoObject,
        *,
        task_id: str,
        submitted_model: str | None,
        has_video_input: bool,
        resolution: str | None,
        download: bool = False,
    ) -> None:
        if submitted_model:
            await self.writer.execute_raw(
                f"""INSERT INTO {TABLE}
                    (task_id, owner_id, model, has_video_input, resolution, key_hash, provider_model, poll_at)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, now() + interval '60 seconds')
                    ON CONFLICT (task_id) DO NOTHING""",
                task_id,
                self.owner_id,
                self.pricing_model or submitted_model.removeprefix("byteplus/"),
                has_video_input,
                resolution,
                self.key_hash if self.key_hash and re.fullmatch("[0-9a-f]{64}", self.key_hash) else None,
                submitted_model.removeprefix("byteplus/"),
            )
        task: Final = await self._task(task_id)
        if task is None or task.claimed or video.status != "completed":
            # A receipt is readable on every poll. Only one poll may emit billable usage.
            video.settled_usage = task.settled_usage if task else None
            video.usage = {}
            return
        self._require_wallet()
        usage: Final = video.usage or {}
        tokens: Final = int(usage.get("completion_tokens") or 0)
        if task.has_video_input and tokens <= 0:
            # Returning completed here stops Studio's polling before we can settle the task.
            logger.warning("BytePlus reference video missing completion tokens; postponing charge")
            video.status = "in_progress"
            video.completed_at = None
            video.output_url = None
            video.last_frame_url = None
            video.usage = {}
            return
        # Seedance 2.x defaults to 720p. When both responses omit the bucket,
        # the generic output-only rate would otherwise discard the input discount.
        default_bucket: Final = "720p" if task.model.startswith("dreamina-seedance-2-") else None
        bucket: Final = resolution or task.resolution or default_bucket
        cost: Final = video_generation_cost(
            model=task.model,
            custom_llm_provider="byteplus",
            duration_seconds=float(usage.get("duration_seconds") or 0),
            video_resolution=bucket,
            completion_tokens=tokens,
            has_video_input=task.has_video_input,
        )
        if not math.isfinite(cost) or cost <= 0:
            raise RuntimeError("BytePlus video price is unavailable")
        internal: Final = task.owner_id == LITELLM_PROXY_ADMIN_NAME
        debit: Final = None if internal else self._debit(task_id, task, cost, tokens)
        if not internal and not debit:
            raise RuntimeError("Missing BytePlus wallet debit")
        receipt: Final = SettledVideoUsage(
            completion_tokens=tokens,
            has_video_input=task.has_video_input,
            video_resolution=bucket,
            provider_reported_cost_usd=cost,
        )
        # One conditional write both awards usage to one poll and enqueues
        # the exact wallet request. There is no claim-then-enqueue crash window.
        if not await self._claim(task_id, debit, receipt, download=download):
            video.usage = {}
            winner: Final = await self._task(task_id)
            video.settled_usage = winner.settled_usage if winner else None
            return
        if internal:
            record_internal_cost(cost)
        else:
            video.mark_wallet_debit_queued()
        video.settled_usage = receipt
        video.usage = {
            **usage,
            "has_video_input": task.has_video_input,
            "video_resolution": bucket,
            "provider_reported_cost_usd": cost,
        }

    async def _claim(
        self, task_id: str, debit: dict[str, object] | None, receipt: SettledVideoUsage, *, download: bool
    ) -> bool:
        args: Final = (task_id, json.dumps(debit) if debit is not None else None, receipt.model_dump_json())
        if self.poll_attempt is None and not download:
            return await self.writer.execute_raw(_CLAIM, *args) == 1

        # A download returns bytes, so like the worker it has no usage callback.
        from litellm.proxy.proxy_server import disable_spend_logs, reseed_spend_counter_from_db
        from litellm.proxy.utils import ProxyUpdateSpend

        fenced: Final = f"{_CLAIM} AND ($4::int IS NULL OR (poll_attempts = $4 AND poll_at IS NOT NULL))"
        if ProxyUpdateSpend.disable_spend_updates():
            return await self.writer.execute_raw(fenced, *args, self.poll_attempt) == 1
        rows: Final = _SPEND.validate_python(
            await self.writer.query_raw(
                f"""WITH won AS (
                    {fenced}
                    RETURNING owner_id, key_hash, model, created_at
                ), account AS (
                    UPDATE "LiteLLM_UserTable" u SET spend = COALESCE(u.spend, 0) + $5::float8
                    FROM won WHERE u.user_id = won.owner_id
                ), charged_key AS (
                    UPDATE "LiteLLM_VerificationToken" k
                    SET spend = COALESCE(k.spend, 0) + $5::float8,
                        total_spend = COALESCE(k.total_spend, 0) + $5::float8
                    FROM won WHERE k.token = won.key_hash AND k.user_id = won.owner_id
                ), logged AS (
                    INSERT INTO "LiteLLM_SpendLogs" (request_id, call_type, api_key, "user", model, model_group,
                        custom_llm_provider, "startTime", "endTime", completion_tokens, total_tokens, spend, status)
                    SELECT $6, 'avideo_status', COALESCE(key_hash, ''), owner_id, 'byteplus/' || model, model,
                        'byteplus', created_at AT TIME ZONE 'UTC', now() AT TIME ZONE 'UTC',
                        $7::int, $7::int, $5::float8, 'success' FROM won WHERE $8::boolean
                    ON CONFLICT (request_id) DO NOTHING
                )
                SELECT owner_id, key_hash FROM won""",
                *args,
                self.poll_attempt,
                receipt.provider_reported_cost_usd,
                wallet_request_id(task_id),
                receipt.completion_tokens,
                not disable_spend_logs,
            )
        )
        if not rows:
            return False
        row: Final = rows[0]
        await reseed_spend_counter_from_db(f"spend:user:{row.owner_id}")
        if row.key_hash:
            await reseed_spend_counter_from_db(f"spend:key:{row.key_hash}")
        return True

    def _debit(self, task_id: str, task: Task, cost: float, tokens: int) -> dict[str, object] | None:
        if not self.wallet.enabled or not task.owner_id:
            return None
        payload: Final = self.wallet.debit_payload(task.owner_id, wallet_request_id(task_id), cost)
        if payload is None:
            return None
        return {**payload, "upstream_model": f"byteplus/{task.model}"[:128], "output_tokens": tokens}


@asynccontextmanager
async def billing_scope(ledger: BytePlusLedger) -> AsyncGenerator[None]:
    token: Final = video_billing.set(ledger)
    try:
        yield
    finally:
        video_billing.reset(token)


async def _send(wallet: XcityWalletBilling, job: Delivery) -> int | None:
    try:
        return await wallet.send_debit(job.debit)
    except httpx.HTTPStatusError as exc:
        return exc.response.status_code
    except Exception:
        # The wallet may have committed before a timeout. Retry the same key.
        return None


async def _deliver(db: Writer, wallet: XcityWalletBilling, job: Delivery) -> None:
    # Also guard jobs queued by older workers. Never retarget a pending charge.
    if job.debit.get("user_id") != job.owner_id or "wallet_id" in job.debit:
        logger.error("BytePlus debit owner mismatch, preserving pending charge for review")
        return
    if job.owner_id == LITELLM_PROXY_ADMIN_NAME:
        await db.execute_raw(
            f"""UPDATE {TABLE} SET poll_status='internal', retry_at=NULL, debit=NULL
                WHERE task_id=$1 AND attempts=$2 AND owner_id=$3 AND claimed_at IS NOT NULL
                AND retry_at IS NOT NULL AND wallet_status IS NULL""",
            job.task_id,
            job.attempts,
            job.owner_id,
        )
        return
    if not is_wallet_user(job.owner_id):
        logger.error("BytePlus debit has no wallet owner, preserving pending charge for review")
        return
    status: Final = await _send(wallet, job)
    if status not in (200, 402):
        logger.warning("BytePlus wallet debit delayed (HTTP %s, attempt %s)", status, job.attempts)
        return
    # 402 is a business refusal, not a transient error. Never debit it on a later top-up.
    await db.execute_raw(
        f"""UPDATE {TABLE} SET wallet_status=$2, retry_at=NULL, debit=NULL
            WHERE task_id=$1 AND attempts=$3 AND retry_at IS NOT NULL""",
        job.task_id,
        status,
        job.attempts,
    )


async def deliver_pending(db: Writer, wallet: XcityWalletBilling) -> int:
    # Acquire a short lease, never hold database locks while making HTTP calls.
    jobs: Final = DELIVERIES.validate_python(
        await db.query_raw(
            f"""WITH due AS (
            SELECT task_id FROM {TABLE} WHERE retry_at <= now()
            ORDER BY retry_at LIMIT 8 FOR UPDATE SKIP LOCKED
        )
        UPDATE {TABLE} t SET attempts = attempts + 1,
            retry_at = now() + interval '30 seconds' * (1 << LEAST(attempts, 7))
        FROM due WHERE t.task_id = due.task_id
        RETURNING t.task_id, t.owner_id, t.debit, t.attempts"""
        )
    )
    await asyncio.gather(*(_deliver(db, wallet, job) for job in jobs))
    return len(jobs)


async def _run(db: Writer, wallet: XcityWalletBilling) -> None:
    next_cleanup = 0.0
    while True:
        try:
            now = asyncio.get_running_loop().time()
            if now >= next_cleanup:
                # Ark keeps tasks for seven days. Never expire an outstanding debit.
                await db.execute_raw(
                    f"""DELETE FROM {TABLE} WHERE task_id IN (
                        SELECT task_id FROM {TABLE} WHERE created_at < now() - interval '14 days'
                        AND retry_at IS NULL AND poll_at IS NULL
                        AND (wallet_status IS NOT NULL OR poll_status IN
                            ('internal', 'failed', 'cancelled', 'canceled', 'expired'))
                        ORDER BY created_at LIMIT 500 FOR UPDATE SKIP LOCKED
                    )"""
                )
                next_cleanup = now + 300
            if wallet.enabled and await deliver_pending(db, wallet):
                continue
        except Exception as exc:
            logger.error("BytePlus video billing worker failed (%s)", type(exc).__name__)
        await asyncio.sleep(5 if wallet.enabled else 300)


@asynccontextmanager
async def billing_worker() -> AsyncGenerator[None]:
    from litellm.integrations.xcity_wallet import xcity_wallet_billing_instance
    from litellm.proxy.video_endpoints.byteplus_reconciliation import run_reconciliation

    db: Final = writer_db()
    if db is None:
        yield
        return
    workers: Final = (
        asyncio.create_task(_run(db, xcity_wallet_billing_instance)),
        asyncio.create_task(run_reconciliation(db, xcity_wallet_billing_instance)),
    )
    try:
        yield
    finally:
        for worker in workers:
            worker.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
