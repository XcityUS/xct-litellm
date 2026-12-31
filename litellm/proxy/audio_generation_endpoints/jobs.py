import asyncio
import hashlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Final, Literal, TypeAlias
from uuid import uuid4

from fastapi import HTTPException, Request
from pydantic import BaseModel, ConfigDict, TypeAdapter
from starlette.types import Message

from litellm._logging import verbose_proxy_logger
from litellm.llms.byteplus.audio_generation.types import SeedAudioGenerationResponse
from litellm.proxy._types import ProxyException, UserAPIKeyAuth
from litellm.proxy.common_utils.openai_error_payload import attribute_of, error_status_code, openai_error_type
from litellm.proxy.video_endpoints.byteplus_billing import Writer, writer_db

TABLE: Final = '"LiteLLM_AudioGenerationJob"'
JOB_TIMEOUT_SECONDS: Final = 1800.0
HEARTBEAT_SECONDS: Final = 20.0
GRACE_SECONDS: Final = 3.0

JobStatus: TypeAlias = Literal["in_progress", "completed", "failed"]


class JobError(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: int
    type: str
    message: str


class AudioJob(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    status: JobStatus
    result: SeedAudioGenerationResponse | None = None
    error: JobError | None = None


_ROWS: Final = TypeAdapter(tuple[AudioJob, ...])
_INTERRUPTED: Final = JobError(
    status=502, type="internal_server_error", message="Audio generation was interrupted before it finished"
)


def prefers_async(request: Request) -> bool:
    return any(part.strip().lower() == "respond-async" for part in request.headers.get("prefer", "").split(","))


def job_owner(user: UserAPIKeyAuth) -> str:
    if user.user_id:
        return f"user:{user.user_id}"
    return "key:" + hashlib.sha256((user.token or user.api_key or "").encode()).hexdigest()


async def detached_request(request: Request) -> Request:
    body: Final = await request.body()
    delivered: Final = asyncio.Event()

    async def receive() -> Message:
        if delivered.is_set():
            await asyncio.Event().wait()
        delivered.set()
        return {"type": "http.request", "body": body, "more_body": False}  # mutable-ok: ASGI messages are dicts

    return Request(request.scope, receive)


def job_error(exc: Exception) -> JobError:
    status: Final = error_status_code(exc, 500)
    known: Final = isinstance(exc, (ProxyException, HTTPException))
    detail: Final = attribute_of(exc, "message") if isinstance(exc, ProxyException) else attribute_of(exc, "detail")
    return JobError(
        status=status if 400 <= status <= 599 else 500,
        type=openai_error_type(exc, status),
        message=str(detail) if known and detail is not None else "Audio generation failed",
    )


@dataclass(frozen=True, slots=True)
class JobStore:
    db: Writer

    async def create(self, job_id: str, owner: str) -> None:
        await self.db.execute_raw(f"DELETE FROM {TABLE} WHERE created_at < now() - interval '24 hours'")
        await self.db.execute_raw(f"INSERT INTO {TABLE} (id, owner_id) VALUES ($1, $2)", job_id, owner)

    async def touch(self, job_id: str) -> None:
        await self.db.execute_raw(
            f"UPDATE {TABLE} SET updated_at = now() WHERE id = $1 AND status = 'in_progress'", job_id
        )

    async def finish(self, job: AudioJob) -> None:
        await self.db.execute_raw(
            f"""UPDATE {TABLE} SET status = $2, result = $3::jsonb, error = $4::jsonb, updated_at = now()
            WHERE id = $1 AND status = 'in_progress'""",
            job.id,
            job.status,
            job.result.model_dump_json() if job.result else None,
            job.error.model_dump_json() if job.error else None,
        )

    async def read(self, job_id: str, owner: str) -> AudioJob | None:
        rows: Final = _ROWS.validate_python(
            await self.db.query_raw(
                f"""SELECT id, result,
                CASE WHEN status = 'in_progress' AND updated_at < now() - interval '120 seconds'
                    THEN 'failed' ELSE status END AS status,
                CASE WHEN status = 'in_progress' AND updated_at < now() - interval '120 seconds'
                    THEN $3::jsonb ELSE error END AS error
                FROM {TABLE} WHERE id = $1 AND owner_id = $2""",
                job_id,
                owner,
                _INTERRUPTED.model_dump_json(),
            )
        )
        return rows[0] if rows else None


def job_store() -> JobStore | None:
    db: Final = writer_db()
    return JobStore(db) if db is not None else None


async def _heartbeat(store: JobStore, job_id: str, interval: float) -> None:
    while True:
        await asyncio.sleep(interval)
        try:
            await store.touch(job_id)
        except Exception as exc:  # noqa: BLE001  # a missed heartbeat must not end a paid generation
            verbose_proxy_logger.warning("audio job heartbeat failed (%s)", type(exc).__name__)


async def _outcome(job_id: str, work: "asyncio.Future[object]") -> AudioJob:
    try:
        result: Final = SeedAudioGenerationResponse.model_validate(await work, from_attributes=True)
    except Exception as exc:  # noqa: BLE001  # every failure has to reach the polling client as a failed job
        return AudioJob(id=job_id, status="failed", error=job_error(exc))
    return AudioJob(id=job_id, status="completed", result=result)


async def _persist(store: JobStore, job: AudioJob, attempts: int = 5, delay: float = 1.0) -> None:
    try:
        await store.finish(job)
    except Exception as exc:  # noqa: BLE001  # the generation is already billed, so retry saving its result
        if attempts <= 1:
            verbose_proxy_logger.error("audio job result was not saved (%s)", type(exc).__name__)
            return
        await asyncio.sleep(delay)
        await _persist(store, job, attempts - 1, delay * 2)


def _running_tasks() -> "set[asyncio.Task[None]]":  # mutable-ok: keeps background jobs referenced until done
    return set()  # mutable-ok: keeps background jobs referenced until done


@dataclass(frozen=True, slots=True)
class JobRunner:
    grace_seconds: float = GRACE_SECONDS
    heartbeat_seconds: float = HEARTBEAT_SECONDS
    running: "set[asyncio.Task[None]]" = field(default_factory=_running_tasks)  # mutable-ok: live background jobs

    async def _settle(self, store: JobStore, job_id: str, work: "asyncio.Future[object]") -> None:
        heartbeat: Final = asyncio.create_task(_heartbeat(store, job_id, self.heartbeat_seconds))
        try:
            await _persist(store, await _outcome(job_id, work))
        finally:
            heartbeat.cancel()

    async def start(self, store: JobStore, owner: str, generate: Callable[[], Awaitable[object]]) -> object:
        work: Final[asyncio.Future[object]] = asyncio.ensure_future(generate())
        await asyncio.wait((work,), timeout=self.grace_seconds)
        if work.done():
            return work.result()
        job_id: Final = f"audiogen_{uuid4().hex}"
        try:
            await store.create(job_id, owner)
        except Exception as exc:  # noqa: BLE001  # the paid call is in flight, so answer it on this connection
            verbose_proxy_logger.error("audio job was not created (%s)", type(exc).__name__)
            return await work
        task: Final = asyncio.create_task(self._settle(store, job_id, work))
        self.running.add(task)
        task.add_done_callback(self.running.discard)
        return AudioJob(id=job_id, status="in_progress")


job_runner: Final = JobRunner()
