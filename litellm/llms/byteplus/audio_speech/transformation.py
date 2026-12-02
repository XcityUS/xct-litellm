from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Final,
    Protocol,
    cast,  # noqa: TID251  # provider JSON is runtime-validated before casts
)
from urllib.parse import urlparse

import httpx

import litellm
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.text_to_speech.transformation import (
    BaseTextToSpeechConfig,
    TextToSpeechRequestData,
)
from litellm.secret_managers.main import get_secret_str

from .pricing import SEED_AUDIO_15_MODEL, seed_audio_response_cost

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.llms.openai import HttpxBinaryResponseContent


class _AudioDownloadClient(Protocol):
    def get(self, *, url: str) -> httpx.Response: ...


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


def _audio_item_url(value: object) -> str | None:
    item: Final = _string_keyed_mapping(value)
    if item is None:
        return None
    url: Final = item.get("url")
    return url if isinstance(url, str) else None


def _audio_url(response_body: Mapping[str, object]) -> str | None:
    content: Final = _string_keyed_mapping(response_body.get("content"))
    if content is None:
        return None
    audios: Final = content.get("audios")
    if not isinstance(audios, (list, tuple)):
        return None
    audio_values: Final = cast(  # cast-ok: container type is checked and opaque audio entries are parsed below
        list[object] | tuple[object, ...], audios
    )
    return next((url for value in audio_values if (url := _audio_item_url(value)) is not None), None)


class BytePlusSeedAudioException(BaseLLMException):
    pass


class BytePlusSeedAudioConfig(BaseTextToSpeechConfig):
    DEFAULT_BASE_URL: Final = "https://ark.ap-southeast.bytepluses.com/api/v3"
    GENERATIONS_ENDPOINT: Final = "contents/generations"
    DEFAULT_OUTPUT_FORMAT: Final = "mp3"
    DEFAULT_SAMPLE_RATE: Final = 24_000
    FORMAT_MAPPINGS: Final[Mapping[str, str]] = MappingProxyType(
        {
            "mp3": "mp3",
            "wav": "wav",
            "pcm": "pcm",
            "opus": "ogg_opus",
            "ogg_opus": "ogg_opus",
        }
    )

    def __init__(self, audio_download_client: _AudioDownloadClient | None = None) -> None:
        self._audio_download_client: Final = audio_download_client

    def get_supported_openai_params(
        self, model: str
    ) -> list[str]:  # mutable-ok: the provider base-class contract requires a list
        return ["response_format"]  # mutable-ok: the provider base-class contract requires a list

    def map_openai_params(
        self,
        model: str,
        optional_params: dict[str, object],  # mutable-ok: required by the provider base-class interface
        voice: str | dict[str, object] | None = None,  # mutable-ok: required by the provider base-class interface
        drop_params: bool = False,
        kwargs: Mapping[str, object] | None = None,
    ) -> tuple[str | None, dict[str, object]]:  # mutable-ok: required by the provider base-class interface
        params: Final = dict(optional_params)  # mutable-ok: a private copy is consumed while mapping parameters
        response_format: Final = params.pop("response_format", self.DEFAULT_OUTPUT_FORMAT)
        unsupported: Final = tuple(params)
        if unsupported and not drop_params:
            raise litellm.BadRequestError(
                message=f"Unsupported BytePlus Seed Audio parameters: {', '.join(unsupported)}",
                model=model,
                llm_provider="byteplus",
            )
        if not isinstance(response_format, str) or response_format not in self.FORMAT_MAPPINGS:
            raise litellm.BadRequestError(
                message=f"Unsupported response_format={response_format!r} for BytePlus Seed Audio",
                model=model,
                llm_provider="byteplus",
            )
        extra_body: Final = _string_keyed_mapping(kwargs.get("extra_body")) if kwargs is not None else None
        provider_params: Final = (  # mutable-ok: the provider request interface requires a JSON dictionary
            {key: value for key, value in extra_body.items() if value is not None}  # mutable-ok: JSON object
            if extra_body is not None
            else {}  # mutable-ok: JSON object
        )
        return None, {  # mutable-ok: the provider base-class contract requires a dictionary
            **provider_params,
            "output_format": self.FORMAT_MAPPINGS[response_format],
        }

    def validate_environment(
        self,
        headers: dict[str, str],  # mutable-ok: required by the provider base-class interface
        model: str,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:  # mutable-ok: required by the provider base-class interface
        final_api_key: Final = (
            api_key
            or litellm.api_key
            or get_secret_str("BYTEPLUS_API_KEY")
            or get_secret_str("BYTEPLUS_PASSTHROUGH_KEY")
        )
        if final_api_key is None:
            raise ValueError("BYTEPLUS_API_KEY is required for BytePlus Seed Audio")
        return {  # mutable-ok: the provider base-class contract requires mutable request headers
            **headers,
            "Authorization": f"Bearer {final_api_key}",
            "Content-Type": "application/json",
        }

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: dict[str, object],  # mutable-ok: required by the provider base-class interface
    ) -> str:
        base_url: Final = api_base or get_secret_str("BYTEPLUS_API_BASE") or self.DEFAULT_BASE_URL
        return f"{base_url.rstrip('/')}/{self.GENERATIONS_ENDPOINT}"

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
                message="input must contain text for BytePlus Seed Audio",
                model=model,
                llm_provider="byteplus",
            )
        raw_output_format: Final = optional_params.get("output_format", self.DEFAULT_OUTPUT_FORMAT)
        if not isinstance(raw_output_format, str):
            raise TypeError("BytePlus Seed Audio output_format must be a string")
        output_format: Final = raw_output_format
        configured_audio: Final = _string_keyed_mapping(optional_params.get("audio_config"))
        default_sample_rate: Final = 48_000 if output_format == "ogg_opus" else self.DEFAULT_SAMPLE_RATE
        audio_config: Final = (  # mutable-ok: the provider request interface requires a JSON dictionary
            dict(configured_audio)  # mutable-ok: JSON object
            if configured_audio is not None
            else {"sample_rate": default_sample_rate}  # mutable-ok: JSON object
        )
        provider_params: Final = {  # mutable-ok: the provider request interface requires a JSON dictionary
            key: value
            for key, value in optional_params.items()
            if key not in frozenset(("model", "content", "output_format", "audio_config"))
        }
        request_body: Final = {  # mutable-ok: the provider request interface requires a JSON dictionary
            **provider_params,
            "model": model,
            "content": [  # mutable-ok: BytePlus requires an ordered JSON content array
                {"type": "text", "text": input}  # mutable-ok: BytePlus content JSON object
            ],
            "output_format": output_format,
            "audio_config": audio_config,
        }
        return TextToSpeechRequestData(
            dict_body=request_body,
            headers={  # mutable-ok: the provider base-class response requires mutable headers
                "Content-Type": "application/json"
            },
        )

    def _download_audio(self, url: str) -> httpx.Response:
        parsed_url: Final = urlparse(url)
        if parsed_url.scheme != "https" or not parsed_url.hostname:
            raise ValueError("BytePlus Seed Audio returned an invalid audio URL")
        if self._audio_download_client is not None:
            return self._audio_download_client.get(url=url)
        return httpx.get(url=url, follow_redirects=True, timeout=60.0)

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
                headers=dict(  # mutable-ok: the provider exception contract requires mutable headers
                    raw_response.headers
                ),
            )
        try:
            raw_body: Final = cast(  # cast-ok: decoded JSON is recursively validated before any field is used
                object, raw_response.json()
            )
            response_body: Final = _string_keyed_mapping(raw_body)
        except ValueError as exc:
            raise self.get_error_class(
                error_message=f"Invalid BytePlus Seed Audio response: {exc}",
                status_code=raw_response.status_code,
                headers=dict(  # mutable-ok: the provider exception contract requires mutable headers
                    raw_response.headers
                ),
            ) from exc
        if response_body is None:
            raise ValueError("BytePlus Seed Audio response must be a JSON object")
        audio_url: Final = _audio_url(response_body)
        if audio_url is None:
            raise ValueError("BytePlus Seed Audio response did not include audio")
        audio_response: Final = self._download_audio(audio_url)
        audio_response.raise_for_status()
        binary_response: Final = HttpxBinaryResponseContent(audio_response)
        response_cost: Final = seed_audio_response_cost(
            request_body={  # mutable-ok: pricing validates this short-lived JSON request shape
                "model": SEED_AUDIO_15_MODEL,
                "content": [  # mutable-ok: pricing expects the provider's ordered content array
                    {"type": "text"}  # mutable-ok: BytePlus content JSON object
                ],
            },
            response_body=response_body,
        )
        binary_response.set_response_cost(response_cost)
        return binary_response

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, str],  # mutable-ok: required by the provider base-class interface
    ) -> BaseLLMException:
        return BytePlusSeedAudioException(
            status_code=status_code,
            message=error_message,
            headers=headers,
        )
