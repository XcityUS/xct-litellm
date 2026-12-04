from __future__ import annotations

import base64
import binascii
import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, cast  # noqa: TID251  # provider JSON is runtime-validated before casts
from urllib.parse import quote
from uuid import uuid4

import httpx
from pydantic import BaseModel, ConfigDict, Field, StrictStr, ValidationError

import litellm
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.text_to_speech.transformation import (
    BaseTextToSpeechConfig,
    TextToSpeechRequestData,
)
from litellm.secret_managers.main import get_secret_str

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.llms.openai import HttpxBinaryResponseContent


SEED_TTS_30_MODEL: Final = "dola-seed-tts-3.0"
DEFAULT_SEED_TTS_VOICE: Final = "multi_female_skye_v3_uranus_bigtts"
MAX_TTS_AUDIO_BYTES: Final = 32 * 1024 * 1024

_CJK_IDEOGRAPH_RANGES: Final = (
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF),
    (0x20000, 0x2FA1F),
    (0x30000, 0x323AF),
)
_FORMAT_MAPPINGS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "mp3": "mp3",
        "wav": "wav",
        "pcm": "pcm",
        "opus": "ogg_opus",
        "ogg_opus": "ogg_opus",
    }
)
_NO_SETTINGS: Final[Mapping[str, object]] = MappingProxyType({})
_CONTENT_TYPES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "mp3": "audio/mpeg",
        "wav": "audio/wav",
        "pcm": "audio/L16",
        "ogg_opus": "audio/ogg",
    }
)


class _SeedTTSVoiceSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    speed: float | None = Field(default=None, ge=0.5, le=2.0)
    volume: float | None = Field(default=None, ge=0.5, le=2.0)
    pitch: int | None = Field(default=None, ge=-12, le=12)
    instructions: tuple[StrictStr, ...] | None = Field(default=None, strict=False)
    similarity_boost: bool | None = None


def _string_keyed_mapping(value: object) -> Mapping[str, object] | None:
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


def _bad_request(model: str, message: str) -> litellm.BadRequestError:
    return litellm.BadRequestError(message=message, model=model, llm_provider="byteplus")


def _language_code(model: str, value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise _bad_request(model, "language_code must be a non-empty string for BytePlus Seed TTS")
    return value.strip()


def _voice_settings(
    model: str, nested: object, speed: object, instructions: object
) -> dict[str, object] | None:  # mutable-ok: the provider request JSON needs a plain dict
    nested_settings: Final = _NO_SETTINGS if nested is None else _string_keyed_mapping(nested)
    if nested_settings is None:
        raise _bad_request(model, "voice_settings must be an object for BytePlus Seed TTS")
    top_level: Final = MappingProxyType(
        {
            key: value
            for key, value in (
                ("speed", speed),
                ("instructions", (instructions,) if isinstance(instructions, str) else instructions),
            )
            if value is not None
        }
    )
    merged: Final = {  # mutable-ok: strict pydantic validation only accepts a plain dict
        **nested_settings,
        **top_level,
    }
    if not merged:
        return None
    try:
        settings: Final = _SeedTTSVoiceSettings.model_validate(merged)
    except ValidationError as exc:
        details: Final = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}" for error in exc.errors()
        )
        raise _bad_request(model, f"Invalid BytePlus Seed TTS voice_settings: {details}") from exc
    return settings.model_dump(mode="json", exclude_none=True)


def _is_cjk_ideograph(character: str) -> bool:
    codepoint: Final = ord(character)
    return any(start <= codepoint <= end for start, end in _CJK_IDEOGRAPH_RANGES)


def seed_tts_billable_characters(text: str) -> int:
    return sum(2 if _is_cjk_ideograph(character) else 1 for character in text)


def _parse_event(line: bytes) -> Mapping[str, object]:
    try:
        decoded: Final = cast(  # cast-ok: json.loads returns an untyped provider value validated below
            object, json.loads(line)
        )
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise ValueError("BytePlus Seed TTS returned invalid JSONL") from exc
    event: Final = _string_keyed_mapping(decoded)
    if event is None:
        raise ValueError("BytePlus Seed TTS returned a non-object event")
    return event


def _events(response_content: bytes) -> tuple[Mapping[str, object], ...]:
    lines: Final = tuple(line for line in response_content.splitlines() if line.strip())
    if not lines:
        raise ValueError("BytePlus Seed TTS returned an empty stream")
    return tuple(_parse_event(line) for line in lines)


def _event_kind(event: Mapping[str, object]) -> str:
    kind: Final = event.get("event")
    if not isinstance(kind, str):
        raise TypeError("BytePlus Seed TTS returned an event without a type")
    return kind


def _decode_audio_event(event: Mapping[str, object]) -> bytes:
    encoded: Final = event.get("audio")
    if not isinstance(encoded, str):
        raise TypeError("BytePlus Seed TTS returned an invalid audio event")
    try:
        return base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("BytePlus Seed TTS returned invalid base64 audio") from exc


def _error_message(event: Mapping[str, object]) -> str:
    error: Final = _string_keyed_mapping(event.get("error"))
    message: Final = error.get("message") if error is not None else None
    return message if isinstance(message, str) and message else "BytePlus Seed TTS request failed"


def _response_format(raw_response: httpx.Response) -> str:
    try:
        request_json: Final = _string_keyed_mapping(
            cast(  # cast-ok: request JSON is validated by _string_keyed_mapping
                object, json.loads(raw_response.request.content)
            )
        )
    except (UnicodeDecodeError, ValueError, RecursionError):
        return "mp3"
    if request_json is None:
        return "mp3"
    output_format: Final = _string_keyed_mapping(request_json.get("output_format"))
    value: Final = output_format.get("format") if output_format is not None else None
    return value if isinstance(value, str) and value in _CONTENT_TYPES else "mp3"


class BytePlusSeedTTSException(BaseLLMException):
    pass


class BytePlusSeedTTSConfig(BaseTextToSpeechConfig):
    DEFAULT_BASE_URL: Final = "https://voice.ap-southeast-1.bytepluses.com"
    VOICE_ID_KEY: Final = "byteplus_seed_tts_voice_id"

    def get_supported_openai_params(
        self, model: str
    ) -> list[str]:  # mutable-ok: the provider base-class contract requires a list
        return [  # mutable-ok: the provider base-class contract requires a list
            "response_format",
            "speed",
            "instructions",
        ]

    def map_openai_params(
        self,
        model: str,
        optional_params: dict[str, object],  # mutable-ok: required by the provider base-class interface
        voice: str | dict[str, object] | None = None,  # mutable-ok: required by the provider base-class interface
        drop_params: bool = False,
        kwargs: Mapping[str, object] | None = None,
    ) -> tuple[str | None, dict[str, object]]:  # mutable-ok: required by the provider base-class interface
        params: Final = dict(optional_params)  # mutable-ok: a private copy is consumed while mapping parameters
        response_format: Final = params.pop("response_format", "mp3")
        speed: Final = params.pop("speed", None)
        instructions: Final = params.pop("instructions", None)
        unsupported: Final = tuple(params)
        if unsupported and not drop_params:
            raise litellm.BadRequestError(
                message=f"Unsupported BytePlus Seed TTS parameters: {', '.join(unsupported)}",
                model=model,
                llm_provider="byteplus",
            )
        if not isinstance(response_format, str) or response_format not in _FORMAT_MAPPINGS:
            raise litellm.BadRequestError(
                message=f"Unsupported response_format={response_format!r} for BytePlus Seed TTS",
                model=model,
                llm_provider="byteplus",
            )
        request_kwargs: Final = kwargs if kwargs is not None else _NO_SETTINGS
        language_code: Final = _language_code(model, request_kwargs.get("language_code"))
        voice_settings: Final = _voice_settings(model, request_kwargs.get("voice_settings"), speed, instructions)
        voice_id: Final = voice.strip() if isinstance(voice, str) and voice.strip() else DEFAULT_SEED_TTS_VOICE
        return voice_id, {  # mutable-ok: the provider base-class contract requires a dictionary
            key: value
            for key, value in (
                ("output_format", _FORMAT_MAPPINGS[response_format]),
                ("language_code", language_code),
                ("voice_settings", voice_settings),
            )
            if value is not None
        }

    def validate_environment(
        self,
        headers: dict[str, str],  # mutable-ok: required by the provider base-class interface
        model: str,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:  # mutable-ok: required by the provider base-class interface
        final_api_key: Final = api_key or litellm.api_key or get_secret_str("BYTEPLUS_API_KEY")
        if final_api_key is None:
            raise ValueError("BYTEPLUS_API_KEY is required for BytePlus Seed TTS")
        return {  # mutable-ok: the provider base-class contract requires mutable request headers
            **headers,
            "X-Api-Key": final_api_key,
            "X-Request-Id": str(uuid4()),
            "Content-Type": "application/json",
            "Accept": "text/plain",
        }

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: dict[str, object],  # mutable-ok: required by the provider base-class interface
    ) -> str:
        raw_voice_id: Final = litellm_params.get(self.VOICE_ID_KEY, DEFAULT_SEED_TTS_VOICE)
        if not isinstance(raw_voice_id, str) or not raw_voice_id.strip():
            raise ValueError("BytePlus Seed TTS voice must be a non-empty string")
        voice_id: Final = quote(raw_voice_id.strip(), safe="")
        raw_base_url: Final = api_base or get_secret_str("BYTEPLUS_API_BASE") or self.DEFAULT_BASE_URL
        base_url: Final = raw_base_url.rstrip("/")
        api_root: Final = base_url if base_url.endswith("/api/v3") else f"{base_url}/api/v3"
        return f"{api_root}/text-to-speech/{voice_id}/streaming"

    def transform_text_to_speech_request(
        self,
        model: str,
        input: str,
        voice: str | None,
        optional_params: dict[str, object],  # mutable-ok: required by the provider base-class interface
        litellm_params: dict[str, object],  # mutable-ok: required by the provider base-class interface
        headers: dict[str, str],  # mutable-ok: required by the provider base-class interface
    ) -> TextToSpeechRequestData:
        if not input.strip():
            raise litellm.BadRequestError(
                message="input must contain text for BytePlus Seed TTS",
                model=model,
                llm_provider="byteplus",
            )
        raw_format: Final = optional_params.get("output_format", "mp3")
        if not isinstance(raw_format, str) or raw_format not in _CONTENT_TYPES:
            raise ValueError("BytePlus Seed TTS output_format must be a supported string")
        sample_rate: Final = 48_000 if raw_format == "ogg_opus" else 24_000
        language_code: Final = optional_params.get("language_code")
        voice_settings: Final = _string_keyed_mapping(optional_params.get("voice_settings"))
        body_fields: Final[tuple[tuple[str, object], ...]] = (
            ("model_id", model),
            ("text", input),
            ("output_format", {"format": raw_format, "sample_rate": sample_rate}),  # mutable-ok: provider request JSON
            ("language_code", language_code if isinstance(language_code, str) else None),
            ("voice_settings", voice_settings),
        )
        return TextToSpeechRequestData(
            dict_body={  # mutable-ok: provider request JSON object
                key: value for key, value in body_fields if value is not None
            }
        )

    def transform_text_to_speech_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> HttpxBinaryResponseContent:
        from litellm.types.llms.openai import HttpxBinaryResponseContent

        if raw_response.status_code >= 400:
            raise self.get_error_class(
                error_message=raw_response.text,
                status_code=raw_response.status_code,
                headers=dict(raw_response.headers),  # mutable-ok: provider exception contract
            )
        events: Final = _events(raw_response.content)
        error_event: Final = next((event for event in events if _event_kind(event) == "error"), None)
        if error_event is not None:
            raise self.get_error_class(
                error_message=_error_message(error_event),
                status_code=400,
                headers=dict(raw_response.headers),  # mutable-ok: provider exception contract
            )
        kinds: Final = tuple(_event_kind(event) for event in events)
        if kinds[0] != "ready" or kinds[-1] != "final" or kinds.count("ready") != 1 or kinds.count("final") != 1:
            raise ValueError("BytePlus Seed TTS returned an incomplete stream")
        if any(kind not in frozenset(("ready", "audio", "alignment", "final")) for kind in kinds):
            raise ValueError("BytePlus Seed TTS returned an unknown event")
        final_event: Final = events[-1]
        if final_event.get("is_final") is not True:
            raise ValueError("BytePlus Seed TTS did not report successful completion")
        audio: Final = b"".join(_decode_audio_event(event) for event in events if _event_kind(event) == "audio")
        if not audio:
            raise ValueError("BytePlus Seed TTS returned no audio")
        if len(audio) > MAX_TTS_AUDIO_BYTES:
            raise ValueError("BytePlus Seed TTS audio exceeds the response size limit")
        response_format: Final = _response_format(raw_response)
        audio_response: Final = httpx.Response(
            200,
            content=audio,
            headers={  # mutable-ok: httpx requires a mutable header mapping
                "content-type": _CONTENT_TYPES[response_format]
            },
            request=raw_response.request,
        )
        return HttpxBinaryResponseContent(audio_response)

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, str],  # mutable-ok: required by the provider base-class interface
    ) -> BaseLLMException:
        return BytePlusSeedTTSException(status_code=status_code, message=error_message, headers=headers)
