import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, cast  # noqa: TID251  # provider JSON is runtime-validated before casts

import httpx

import litellm
from litellm.llms.byteplus.audio_speech.pricing import seed_audio_response_cost
from litellm.llms.byteplus.audio_speech.transformation import BytePlusSeedAudioConfig, BytePlusSeedAudioException
from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
from litellm.secret_managers.main import get_secret_str
from litellm.utils import client

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

from .types import (
    SeedAudioContent,
    SeedAudioGenerationResponse,
    SeedAudioSubtitle,
    SeedAudioTrack,
    SeedAudioUsage,
)
from .validation import parse_seed_audio_generation_request, seed_audio_model_id


def _logging_obj(value: object) -> "LiteLLMLoggingObj | None":
    if value is None:
        return None
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingRuntime

    if not isinstance(value, LiteLLMLoggingRuntime):
        raise TypeError("litellm_logging_obj must be a LiteLLM logging object")
    return value


_DEFAULT_TIMEOUT_SECONDS: Final = 900.0
_GENERATION_KEYS: Final = frozenset(("output_format", "audio_config", "watermark", "include", "dubbing_config"))


def _mapping(value: object) -> Mapping[str, object] | None:
    if not isinstance(value, Mapping):
        return None
    raw_mapping: Final = cast(  # cast-ok: the Mapping runtime check establishes opaque key and value types
        Mapping[object, object], value
    )
    if not all(isinstance(key, str) for key in raw_mapping):
        return None
    return cast(  # cast-ok: every key is validated as a string before this mapping crosses the boundary
        Mapping[str, object], raw_mapping
    )


def _json_ready(value: object) -> object:
    if isinstance(value, Mapping):
        mapped: Final = _mapping(value)
        if mapped is None:
            raise ValueError("audio generation payload contains a non-string key")
        return {  # mutable-ok: provider HTTP client requires JSON objects
            key: _json_ready(item) for key, item in mapped.items()
        }
    if isinstance(value, tuple):
        items: Final = cast(  # cast-ok: tuple membership is checked and each element is converted below
            tuple[object, ...], value
        )
        return [_json_ready(item) for item in items]  # mutable-ok: provider HTTP client requires JSON arrays
    return value


def _track(value: object) -> SeedAudioTrack | None:
    mapped: Final = _mapping(value)
    if mapped is None:
        return None
    url: Final = mapped.get("url")
    if not isinstance(url, str) or not url:
        return None
    track_type: Final = mapped.get("type")
    description: Final = mapped.get("description")
    return SeedAudioTrack(
        url=url,
        type=track_type if isinstance(track_type, str) else None,
        description=description if isinstance(description, str) else None,
    )


def _tracks(value: object) -> tuple[SeedAudioTrack, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise TypeError("content.audios must be an array")
    audio_items: Final = cast(  # cast-ok: container type is checked and opaque audio entries are parsed below
        list[object] | tuple[object, ...], value
    )
    return tuple(track for item in audio_items if (track := _track(item)) is not None)


def _subtitle(value: object) -> SeedAudioSubtitle | None:
    mapped: Final = _mapping(value)
    if mapped is None:
        return None
    subtitle_format: Final = mapped.get("format")
    url: Final = mapped.get("url")
    if isinstance(subtitle_format, str) and isinstance(url, str) and url:
        return SeedAudioSubtitle(format=subtitle_format, url=url)
    return None


def _subtitles(value: object) -> tuple[SeedAudioSubtitle, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise TypeError("subtitle field must be an array")
    subtitle_items: Final = cast(  # cast-ok: container type is checked and opaque subtitle entries are parsed below
        list[object] | tuple[object, ...], value
    )
    return tuple(subtitle for item in subtitle_items if (subtitle := _subtitle(item)) is not None)


def _usage(value: object) -> SeedAudioUsage | None:
    mapped: Final = _mapping(value)
    if mapped is None:
        return None
    duration: Final = mapped.get("duration_ms")
    final_duration: Final = mapped.get("final_duration_ms")
    return SeedAudioUsage(
        duration_ms=duration if isinstance(duration, int) and not isinstance(duration, bool) else None,
        final_duration_ms=(
            final_duration if isinstance(final_duration, int) and not isinstance(final_duration, bool) else None
        ),
    )


def _int_config(value: object) -> Mapping[str, int] | None:
    mapped: Final = _mapping(value)
    if mapped is None:
        return None
    return MappingProxyType(
        {key: item for key, item in mapped.items() if isinstance(item, int) and not isinstance(item, bool)}
    )


def parse_generation_response(
    *,
    request_body: Mapping[str, object],
    response_body: Mapping[str, object],
) -> SeedAudioGenerationResponse:
    error: Final = _mapping(response_body.get("error"))
    if error is not None:
        message: Final = error.get("message")
        raise BytePlusSeedAudioException(
            status_code=400,
            message=message if isinstance(message, str) else "BytePlus Seed Audio request failed",
            headers={},  # mutable-ok: provider exception contract requires mutable headers
        )
    content: Final = _mapping(response_body.get("content"))
    if content is None:
        raise ValueError("BytePlus Seed Audio response did not include content")
    audios: Final = _tracks(content.get("audios"))
    if not audios:
        raise ValueError("BytePlus Seed Audio response did not include audio")
    video_url: Final = content.get("video_url")
    usage: Final = _usage(response_body.get("usage"))
    created: Final = response_body.get("created")
    response_id: Final = response_body.get("id")
    model: Final = response_body.get("model")
    output_format: Final = response_body.get("output_format")
    dubbing: Final = _mapping(response_body.get("dubbing_config"))
    target_language: Final = dubbing.get("target_language") if dubbing is not None else None
    response: Final = SeedAudioGenerationResponse(
        id=response_id if isinstance(response_id, str) else None,
        created=created if isinstance(created, int) and not isinstance(created, bool) else None,
        model=model if isinstance(model, str) else None,
        content=SeedAudioContent(
            audios=audios,
            subtitles=_subtitles(content.get("subtitles")),
            subtitles_source=_subtitles(content.get("subtitles_source")),
            video_url=video_url if isinstance(video_url, str) else None,
        ),
        usage=usage,
        output_format=output_format if isinstance(output_format, str) else None,
        audio_config=_int_config(response_body.get("audio_config")),
        dubbing_config=(
            MappingProxyType({"target_language": target_language}) if isinstance(target_language, str) else None
        ),
    )
    response_cost: Final = seed_audio_response_cost(request_body, response_body)
    if response_cost is None:
        raise ValueError("BytePlus Seed Audio response did not include billable duration_ms")
    response.set_response_cost(response_cost)
    return response


@client
async def aaudio_generation(
    model: str,
    content: object,
    api_key: str | None = None,
    api_base: str | None = None,
    timeout: float | httpx.Timeout | None = None,
    custom_llm_provider: str | None = None,
    **kwargs: object,  # kwargs-ok: proxy and router forward call metadata beside the generation fields
) -> SeedAudioGenerationResponse:
    logging_obj: Final = _logging_obj(kwargs.pop("litellm_logging_obj", None))
    logging_kwargs: Final = dict(kwargs)  # mutable-ok: logging update_from_kwargs requires a mutable kwargs dictionary
    try:
        request_body: Final = parse_seed_audio_generation_request(
            model=model,
            content=content,
            output_format=kwargs.get("output_format"),
            audio_config=kwargs.get("audio_config"),
            watermark=kwargs.get("watermark"),
            include=kwargs.get("include"),
            dubbing_config=kwargs.get("dubbing_config"),
        )
        if custom_llm_provider not in (None, "byteplus"):
            raise ValueError("audio generation is only supported for the byteplus provider")
        seed_audio_model_id(model)
        resolved_key: Final = (
            api_key
            or litellm.api_key
            or get_secret_str("BYTEPLUS_API_KEY")
            or get_secret_str("BYTEPLUS_PASSTHROUGH_KEY")
        )
        if resolved_key is None:
            raise ValueError("BYTEPLUS_API_KEY is required for BytePlus Seed Audio")
        base_url: Final = api_base or get_secret_str("BYTEPLUS_API_BASE") or BytePlusSeedAudioConfig.DEFAULT_BASE_URL
        model_name: Final = seed_audio_model_id(model)
        update_logging: Final = getattr(logging_obj, "update_from_kwargs", None)
        if callable(update_logging):
            update_logging(
                kwargs=logging_kwargs,
                model=model_name,
                optional_params={  # mutable-ok: logging optional_params contract is a dictionary
                    key: kwargs[key] for key in _GENERATION_KEYS if key in kwargs
                },
                litellm_params={"api_base": base_url},  # mutable-ok: logging litellm_params contract is a dictionary
                custom_llm_provider="byteplus",
            )
        client_handler: Final = get_async_httpx_client(llm_provider=litellm.LlmProviders.BYTEPLUS)
        raw_response: Final = await client_handler.post(
            url=f"{str(base_url).rstrip('/')}/{BytePlusSeedAudioConfig.GENERATIONS_ENDPOINT}",
            headers={  # mutable-ok: the HTTP client requires mutable request headers
                "Authorization": f"Bearer {resolved_key}",
                "Content-Type": "application/json",
            },
            json=cast(  # cast-ok: the validated immutable payload is converted to the JSON object the client accepts
                dict[str, object], _json_ready(request_body)
            ),
            timeout=timeout or _DEFAULT_TIMEOUT_SECONDS,
            logging_obj=logging_obj,
        )
        if raw_response.status_code >= 400:
            raise BytePlusSeedAudioException(
                status_code=raw_response.status_code,
                message=raw_response.text,
                headers=dict(raw_response.headers),  # mutable-ok: provider exception contract requires mutable headers
            )
        parsed_json: Final = cast(  # cast-ok: provider JSON is validated as an object before fields are read
            object, json.loads(raw_response.content)
        )
        parsed_body: Final = _mapping(parsed_json)
        if parsed_body is None:
            raise ValueError("BytePlus Seed Audio response must be a JSON object")
        return parse_generation_response(request_body=request_body, response_body=parsed_body)
    except (TypeError, ValueError) as exc:
        raise litellm.exception_type(
            model=model,
            custom_llm_provider=custom_llm_provider or "byteplus",
            original_exception=BytePlusSeedAudioException(
                status_code=400,
                message=str(exc),
                headers={},  # mutable-ok: provider exception contract requires mutable headers
            ),
            completion_kwargs={  # mutable-ok: exception mapping requires a kwargs dictionary
                "model": model,
                "content": content,
            },
            extra_kwargs=kwargs,
        )
    except (BytePlusSeedAudioException, httpx.HTTPError) as exc:
        raise litellm.exception_type(
            model=model,
            custom_llm_provider=custom_llm_provider or "byteplus",
            original_exception=exc,
            completion_kwargs={  # mutable-ok: exception mapping requires a kwargs dictionary
                "model": model,
                "content": content,
            },
            extra_kwargs=kwargs,
        )
