import asyncio
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Final
from urllib.parse import urlsplit
from uuid import uuid4

import pytest
from fastapi import HTTPException, Request

from litellm.llms.byteplus.audio_generation.types import SeedAudioContent, SeedAudioGenerationResponse, SeedAudioTrack
from litellm.proxy._types import ProxyException, UserAPIKeyAuth
from litellm.proxy.audio_generation_endpoints.jobs import (
    TABLE,
    AudioJob,
    JobError,
    JobRunner,
    JobStore,
    detached_request,
    job_owner,
    prefers_async,
)
from litellm.proxy.auth.route_checks import RouteChecks

if TYPE_CHECKING:
    from psycopg import Connection

RESULT: Final = SeedAudioGenerationResponse(
    id="cg-1", content=SeedAudioContent(audios=(SeedAudioTrack(url="https://example.com/a.mp3"),))
)
MIGRATION: Final = (
    Path(__file__).resolve().parents[4]
    / "litellm-proxy-extras/litellm_proxy_extras/migrations/20261231000000_add_audio_generation_job/migration.sql"
)


class MemoryDb:
    def __init__(self, fail_create: bool = False, fail_finish: int = 0) -> None:
        self.rows: dict[str, tuple[str, dict[str, object]]] = {}
        self.touches = 0
        self.fail_create = fail_create
        self.fail_finish = fail_finish

    async def execute_raw(self, query: str, *args: object) -> int:
        job_id = str(args[0]) if args else ""
        if query.startswith("INSERT"):
            if self.fail_create:
                raise ConnectionError("down")
            self.rows[job_id] = (str(args[1]), {"id": job_id, "status": "in_progress"})
        elif "SET status" in query:
            if self.fail_finish:
                self.fail_finish -= 1
                raise ConnectionError("down")
            owner, _ = self.rows[job_id]
            self.rows[job_id] = (
                owner,
                {
                    "id": job_id,
                    "status": args[1],
                    "result": json.loads(str(args[2])) if args[2] else None,
                    "error": json.loads(str(args[3])) if args[3] else None,
                },
            )
        elif "SET updated_at" in query:
            self.touches += 1
        return 1

    async def query_raw(self, query: str, *args: object) -> object:
        row = self.rows.get(str(args[0]))
        return [row[1]] if row and row[0] == args[1] else []


def _request(headers: tuple[tuple[bytes, bytes], ...] = (), body: bytes = b"") -> Request:
    messages = [{"type": "http.request", "body": body, "more_body": False}, {"type": "http.disconnect"}]

    async def receive() -> dict[str, object]:
        return messages.pop(0) if messages else {"type": "http.disconnect"}

    return Request({"type": "http", "method": "POST", "path": "/", "headers": list(headers)}, receive)


async def _settle(runner: JobRunner) -> None:
    await asyncio.gather(*runner.running)


def test_only_respond_async_opts_in() -> None:
    assert prefers_async(_request(((b"prefer", b"wait=5, Respond-Async"),)))
    assert not prefers_async(_request(((b"prefer", b"return=minimal"),)))
    assert not prefers_async(_request())


def test_jobs_follow_the_user_across_keys_and_otherwise_the_key() -> None:
    assert job_owner(UserAPIKeyAuth(user_id="u1", token="a")) == job_owner(UserAPIKeyAuth(user_id="u1", token="b"))
    assert job_owner(UserAPIKeyAuth(token="a")) != job_owner(UserAPIKeyAuth(token="b"))
    assert "secret-token" not in job_owner(UserAPIKeyAuth(token="secret-token"))


def test_ordinary_keys_may_poll_jobs() -> None:
    assert RouteChecks.is_llm_api_route("/v1/audio/generations/audiogen_1")
    assert RouteChecks.is_llm_api_route("/audio/generations/audiogen_1")


@pytest.mark.asyncio
async def test_detached_request_keeps_the_body_and_ignores_disconnect() -> None:
    original: Final = _request(body=b'{"model":"m"}')
    await original.body()
    detached: Final = await detached_request(original)
    assert await original.is_disconnected()
    assert await detached.json() == {"model": "m"}
    assert not await detached.is_disconnected()


@pytest.mark.asyncio
async def test_fast_outcomes_stay_synchronous() -> None:
    db: Final = MemoryDb()

    async def done() -> object:
        return RESULT

    async def rejected() -> object:
        raise HTTPException(status_code=429, detail="slow down")

    runner: Final = JobRunner(grace_seconds=5)
    assert await runner.start(JobStore(db), "o", done) is RESULT
    with pytest.raises(HTTPException, match="slow down"):
        await runner.start(JobStore(db), "o", rejected)
    assert not db.rows


@pytest.mark.asyncio
async def test_slow_generation_becomes_a_job_only_its_owner_can_read() -> None:
    db: Final = MemoryDb(fail_finish=1)
    store: Final = JobStore(db)
    runner: Final = JobRunner(grace_seconds=0.01, heartbeat_seconds=0.01)
    release: Final = asyncio.Event()

    async def slow() -> object:
        await release.wait()
        return RESULT

    job = await runner.start(store, "owner", slow)
    assert isinstance(job, AudioJob) and job.status == "in_progress"
    await asyncio.sleep(0.05)
    assert db.touches > 0
    assert await store.read(job.id, "owner") == job
    assert await store.read(job.id, "someone-else") is None

    release.set()
    await _settle(runner)
    finished = await store.read(job.id, "owner")
    assert finished is not None and finished.status == "completed"
    assert finished.result is not None and finished.result.content == RESULT.content
    assert not runner.running


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "status", "message"),
    [
        (ProxyException(message="bad video", type="invalid_request_error", param=None, code=400), 400, "bad video"),
        (HTTPException(status_code=403, detail="blocked"), 403, "blocked"),
        (RuntimeError("internal detail"), 500, "Audio generation failed"),
    ],
)
async def test_late_failures_are_reported_on_the_job(error: Exception, status: int, message: str) -> None:
    store: Final = JobStore(MemoryDb())
    runner: Final = JobRunner(grace_seconds=0.01)
    release: Final = asyncio.Event()

    async def slow() -> object:
        await release.wait()
        raise error

    job = await runner.start(store, "owner", slow)
    assert isinstance(job, AudioJob)
    release.set()
    await _settle(runner)
    finished = await store.read(job.id, "owner")
    assert finished is not None and finished.status == "failed" and finished.error is not None
    assert (finished.error.status, finished.error.message) == (status, message)


@pytest.mark.asyncio
async def test_generation_still_answers_when_the_job_cannot_be_stored() -> None:
    async def slow() -> object:
        await asyncio.sleep(0.05)
        return RESULT

    runner: Final = JobRunner(grace_seconds=0.01)
    assert await runner.start(JobStore(MemoryDb(fail_create=True)), "owner", slow) is RESULT


@pytest.fixture
def postgres() -> Iterator[tuple["Connection", str]]:
    dsn: Final = os.environ.get("BYTEPLUS_TEST_DSN")
    if not dsn:
        pytest.skip("Set BYTEPLUS_TEST_DSN to a disposable loopback PostgreSQL database")
    assert urlsplit(dsn).hostname == "127.0.0.1" and not urlsplit(dsn).query
    import psycopg

    schema: Final = "audio_" + uuid4().hex
    with psycopg.connect(dsn, autocommit=True) as connection:
        connection.execute(f"CREATE SCHEMA {schema}")
        try:
            connection.execute(f"SET search_path TO {schema}")
            connection.execute(MIGRATION.read_text())
            yield connection, f"{dsn}?schema={schema}"
        finally:
            connection.execute(f"DROP SCHEMA {schema} CASCADE")


@pytest.mark.asyncio
async def test_postgres_store_round_trips_and_expires_abandoned_jobs(postgres: tuple["Connection", str]) -> None:
    from prisma import Prisma

    connection, url = postgres
    async with Prisma(datasource={"url": url}) as db:
        store: Final = JobStore(db)
        for job_id in ("done", "failed", "lost", "old"):
            await store.create(job_id, "owner")
        assert await store.read("done", "owner") == AudioJob(id="done", status="in_progress")
        assert await store.read("done", "other") is None

        await store.finish(AudioJob(id="done", status="completed", result=RESULT))
        failure: Final = AudioJob(id="failed", status="failed", error=JobError(status=400, type="t", message="m"))
        await store.finish(failure)
        await store.finish(failure.model_copy(update={"id": "done"}))
        done = await store.read("done", "owner")
        assert done is not None and done.status == "completed" and done.result is not None
        assert done.result.content == RESULT.content
        assert await store.read("failed", "owner") == failure

        connection.execute(f"UPDATE {TABLE} SET updated_at = now() - interval '5 minutes' WHERE id = 'lost'")
        lost = await store.read("lost", "owner")
        assert lost is not None and lost.status == "failed" and lost.error is not None
        await store.touch("lost")
        assert await store.read("lost", "owner") == AudioJob(id="lost", status="in_progress")

        connection.execute(f"UPDATE {TABLE} SET created_at = now() - interval '25 hours' WHERE id = 'old'")
        await store.create("new", "owner")
        assert await store.read("old", "owner") is None
