"""Recover BytePlus video usage independently of the submitting client."""

import asyncio
from typing import Final
from urllib.parse import urlsplit

import httpx
from pydantic import AliasPath, BaseModel, Field, TypeAdapter

from litellm._logging import verbose_proxy_logger as logger
from litellm.integrations.xcity_wallet import XcityWalletBilling
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
from litellm.litellm_core_utils.url_utils import encode_url_path_segment
from litellm.llms.byteplus.videos.transformation import DEFAULT_BASE_URL, VIDEO_TASKS_ENDPOINT, BytePlusVideoConfig
from litellm.proxy.video_endpoints.byteplus_billing import TABLE, BytePlusLedger, Writer
from litellm.secret_managers.main import get_secret_str


class PollJob(BaseModel):
    task_id: str
    owner_id: str
    model: str
    poll_attempts: int
    provider_model: str | None = None


class _VideoCredential(BaseModel):
    api_key: str = Field(validation_alias=AliasPath("credential_values", "api_key"), repr=False)
    api_base: str | None = Field(default=None, validation_alias=AliasPath("credential_values", "api_base"))


_JOBS: Final = TypeAdapter(tuple[PollJob, ...])
_PAYLOAD: Final = TypeAdapter(dict[str, object])
_TERMINAL: Final = frozenset(("failed", "cancelled", "canceled", "expired"))


def _connection() -> tuple[str, str]:
    item: Final = CredentialAccessor.find_credential("Byteplus_video")
    account: Final = _VideoCredential.model_validate(item, from_attributes=True) if item is not None else None
    key: Final = account.api_key if account else get_secret_str("BYTEPLUS_API_KEY")
    base: Final = (account and account.api_base) or get_secret_str("BYTEPLUS_API_BASE") or DEFAULT_BASE_URL
    if not key:
        raise ValueError("Missing BytePlus configuration")
    token: Final = get_secret_str(key) if key.startswith("os.environ/") else key
    url: Final = get_secret_str(base) if base.startswith("os.environ/") else base
    if not token or not url:
        raise ValueError("Missing BytePlus configuration")
    target: Final = urlsplit(url)
    if target.scheme != "https" or not target.hostname or target.username or target.query or target.fragment:
        raise ValueError("Invalid BytePlus endpoint")
    return url.rstrip("/"), token


async def _read_status(db: Writer, wallet: XcityWalletBilling, client: httpx.AsyncClient, job: PollJob) -> str:
    try:
        base, key = _connection()
    except ValueError:
        return "configuration_error"
    segment: Final = encode_url_path_segment(job.task_id, field_name="video_id")
    response: Final = await client.get(
        f"{base}/{VIDEO_TASKS_ENDPOINT}/{segment}",
        headers={"Authorization": f"Bearer {key}"},
        follow_redirects=False,
        timeout=10,
    )
    if response.status_code != 200:
        return f"http_{response.status_code}"
    data: Final = _PAYLOAD.validate_python(response.json())
    if data.get("id") != job.task_id:
        return "task_mismatch"
    model: Final = data.get("model")
    if model and (not isinstance(model, str) or model.removeprefix("byteplus/") not in (job.model, job.provider_model)):
        return "model_mismatch"
    status: Final = str(data.get("status")).lower()
    if status in _TERMINAL or status in ("queued", "running"):
        return status
    if status != "succeeded":
        return "unknown_status"
    ledger: Final = BytePlusLedger(db, wallet, job.owner_id, poll_attempt=job.poll_attempts)
    result: Final = await BytePlusVideoConfig().transform_gateway_response(response, ledger)
    return "claimed" if result.settled_usage else "missing_usage"


async def _poll(db: Writer, wallet: XcityWalletBilling, client: httpx.AsyncClient, job: PollJob) -> None:
    try:
        status = await asyncio.wait_for(_read_status(db, wallet, client, job), timeout=25)
    except Exception as exc:
        status = "poll_error"
        logger.warning("BytePlus status check failed (%s)", type(exc).__name__)
    if status == "claimed":
        return
    # Only the current lease may reschedule. Keep unresolved jobs past Ark retention for inspection.
    await db.execute_raw(
        f"""UPDATE {TABLE}
            SET poll_status = $3, poll_at = CASE
                WHEN $4::boolean OR created_at <= now() - interval '7 days' THEN NULL
                ELSE now() + interval '1 second' * LEAST(900, 15 * (1 << LEAST(poll_attempts, 6)))
            END
            WHERE task_id = $1 AND poll_attempts = $2 AND claimed_at IS NULL AND poll_at IS NOT NULL""",
        job.task_id,
        job.poll_attempts,
        status,
        status in _TERMINAL,
    )
    if status not in _TERMINAL and status not in ("running", "queued"):
        logger.warning("BytePlus reconciliation delayed (%s, attempt %s)", status, job.poll_attempts)


async def reconcile_pending(db: Writer, wallet: XcityWalletBilling, client: httpx.AsyncClient) -> int:
    if not wallet.enabled:
        return 0
    jobs: Final = _JOBS.validate_python(
        await db.query_raw(
            f"""WITH due AS (
                SELECT task_id FROM {TABLE} WHERE poll_at <= now() AND claimed_at IS NULL
                    AND owner_id IS NOT NULL AND owner_id <> ''
                ORDER BY poll_at LIMIT 8 FOR UPDATE SKIP LOCKED
            )
            UPDATE {TABLE} t SET poll_attempts = poll_attempts + 1,
                poll_at = now() + interval '60 seconds', poll_status = 'polling'
            FROM due WHERE t.task_id = due.task_id
            RETURNING t.task_id, t.owner_id, t.model, t.provider_model, t.poll_attempts"""
        )
    )
    outcomes: Final = await asyncio.gather(*(_poll(db, wallet, client, job) for job in jobs), return_exceptions=True)
    for outcome in outcomes:
        if isinstance(outcome, BaseException):
            logger.error("BytePlus poll could not be rescheduled (%s)", type(outcome).__name__)
    return len(jobs)


async def run_reconciliation(db: Writer, wallet: XcityWalletBilling) -> None:
    while wallet.enabled:
        try:
            async with httpx.AsyncClient() as client:
                while wallet.enabled:
                    if not await reconcile_pending(db, wallet, client):
                        await asyncio.sleep(5)
        except Exception as exc:
            logger.error("BytePlus reconciliation worker failed (%s)", type(exc).__name__)
            await asyncio.sleep(5)
