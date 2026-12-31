from collections.abc import Mapping
from typing import Final, cast  # noqa: TID251  # request JSON is runtime-validated before casts

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from litellm.llms.byteplus.audio_generation.types import SeedAudioGenerationResponse
from litellm.llms.byteplus.audio_generation.validation import parse_seed_audio_generation_request
from litellm.proxy.audio_generation_endpoints.jobs import (
    JOB_TIMEOUT_SECONDS,
    AudioJob,
    detached_request,
    job_owner,
    job_runner,
    job_store,
    prefers_async,
)
from litellm.proxy.auth.user_api_key_auth import UserAPIKeyAuth, user_api_key_auth
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing

router: Final = APIRouter()
_GENERATION_KEYS: Final = frozenset(
    ("model", "content", "output_format", "audio_config", "watermark", "include", "dubbing_config")
)


def _request_mapping(value: object) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise HTTPException(status_code=400, detail="audio generation body must be a JSON object")
    raw_mapping: Final = cast(  # cast-ok: the dict runtime check establishes opaque key and value types
        dict[object, object], value
    )
    if not all(isinstance(key, str) for key in raw_mapping):
        raise HTTPException(status_code=400, detail="audio generation body keys must be strings")
    return cast(  # cast-ok: every key is validated as a string before this mapping crosses the boundary
        Mapping[str, object], raw_mapping
    )


@router.post(
    "/v1/audio/generations",
    dependencies=[  # mutable-ok: FastAPI route dependencies are a list
        Depends(user_api_key_auth)
    ],
    tags=["audio"],  # mutable-ok: FastAPI route tags are a list
)
@router.post(
    "/audio/generations",
    dependencies=[  # mutable-ok: FastAPI route dependencies are a list
        Depends(user_api_key_auth)
    ],
    tags=["audio"],  # mutable-ok: FastAPI route tags are a list
)
async def audio_generations(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),  # noqa: B008  # FastAPI dependency injection
) -> SeedAudioGenerationResponse | object:
    raw_body: Final = cast(  # cast-ok: request JSON is validated as an object before fields are read
        object, await request.json()
    )
    body: Final = _request_mapping(raw_body)
    try:
        parse_seed_audio_generation_request(
            model=body.get("model"),
            content=body.get("content"),
            output_format=body.get("output_format"),
            audio_config=body.get("audio_config"),
            watermark=body.get("watermark"),
            include=body.get("include"),
            dubbing_config=body.get("dubbing_config"),
            extra_keys=tuple(body),
        )
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    store: Final = job_store() if prefers_async(request) else None
    if store is None:
        return await _generate(request, fastapi_response, user_api_key_dict, body)
    background_request: Final = await detached_request(request)
    outcome: Final = await job_runner.start(
        store,
        job_owner(user_api_key_dict),
        lambda: _generate(background_request, fastapi_response, user_api_key_dict, body),
    )
    if isinstance(outcome, AudioJob):
        return JSONResponse(status_code=202, content=outcome.model_dump(mode="json"))
    return outcome


@router.get("/v1/audio/generations/{job_id}", tags=["audio"])  # mutable-ok: FastAPI route tags are a list
@router.get("/audio/generations/{job_id}", tags=["audio"])  # mutable-ok: FastAPI route tags are a list
async def audio_generation_job(
    job_id: str,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),  # noqa: B008  # FastAPI dependency injection
) -> AudioJob:
    store: Final = job_store()
    job: Final = await store.read(job_id, job_owner(user_api_key_dict)) if store is not None else None
    if job is None:
        raise HTTPException(status_code=404, detail="audio generation job not found")
    return job


async def _generate(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth,
    body: Mapping[str, object],
) -> object:
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        select_data_generator,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )

    data: Final[dict[str, object]] = {}  # mutable-ok: proxy request processing mutates the request dictionary
    try:
        data.update({key: body[key] for key in _GENERATION_KEYS if key in body})  # mutable-ok: proxy request dictionary
        data.update({"timeout": JOB_TIMEOUT_SECONDS, "num_retries": 0})  # mutable-ok: proxy request dictionary
        processor: Final = ProxyBaseLLMRequestProcessing(data=data)
        result: Final = cast(  # cast-ok: proxy request processing returns the routed generation response
            object,
            await processor.base_process_llm_request(
                request=request,
                fastapi_response=fastapi_response,
                user_api_key_dict=user_api_key_dict,
                route_type="aaudio_generation",
                proxy_logging_obj=proxy_logging_obj,
                llm_router=llm_router,
                general_settings=general_settings,
                proxy_config=proxy_config,
                select_data_generator=select_data_generator,
                model=None,
                user_model=user_model,
                user_temperature=user_temperature,
                user_request_timeout=user_request_timeout,
                user_max_tokens=user_max_tokens,
                user_api_base=user_api_base,
                version=version,
            ),
        )
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001  # handle_llm_api_exception maps every provider error and re-raises
        failure_processor: Final = ProxyBaseLLMRequestProcessing(data=data)
        await failure_processor.handle_llm_api_exception(
            e=exc,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            version=version,
        )
    return result
