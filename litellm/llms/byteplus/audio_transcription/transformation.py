from __future__ import annotations

from typing import Final
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import httpx
from httpx import Headers

import litellm
from litellm.llms.base_llm.audio_transcription.transformation import (
    AudioTranscriptionRequestData,
    BaseAudioTranscriptionConfig,
)
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues, OpenAIAudioTranscriptionOptionalParams
from litellm.types.utils import FileTypes, TranscriptionResponse

SEED_ASR_STREAMING_20_MODEL: Final = "dola-seed-asr-streaming-2.0"
SEED_ASR_RESOURCE_ID: Final = "volc.seedasr.sauc.duration"
SEED_ASR_PATH: Final = "/api/v3/sauc/bigmodel_async"


class BytePlusSeedASRException(BaseLLMException):
    pass


class BytePlusSeedASRConfig(BaseAudioTranscriptionConfig):
    DEFAULT_BASE_URL: Final = "https://voice.ap-southeast-1.bytepluses.com"

    def get_supported_openai_params(
        self, model: str
    ) -> list[OpenAIAudioTranscriptionOptionalParams]:  # mutable-ok: base-class contract requires a list
        return ["response_format"]  # mutable-ok: base-class contract requires a list

    def map_openai_params(
        self,
        non_default_params: dict[str, object],  # mutable-ok: required by the provider base-class interface
        optional_params: dict[str, object],  # mutable-ok: required by the provider base-class interface
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: required by the provider base-class interface
        response_format: Final = non_default_params.get("response_format")
        unsupported: Final = tuple(
            key for key, value in non_default_params.items() if value is not None and key != "response_format"
        )
        if unsupported and not drop_params:
            raise litellm.BadRequestError(
                message=f"Unsupported BytePlus Seed ASR parameters: {', '.join(unsupported)}",
                model=model,
                llm_provider="byteplus",
            )
        if response_format not in (None, "json"):
            raise litellm.BadRequestError(
                message="BytePlus Seed ASR supports only response_format='json'",
                model=model,
                llm_provider="byteplus",
            )
        return {}  # mutable-ok: required by the provider base-class interface

    def validate_environment(
        self,
        headers: dict[str, str],  # mutable-ok: required by the provider base-class interface
        model: str,
        messages: list[AllMessageValues],  # mutable-ok: required by the provider base-class interface
        optional_params: dict[str, object],  # mutable-ok: required by the provider base-class interface
        litellm_params: dict[str, object],  # mutable-ok: required by the provider base-class interface
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:  # mutable-ok: required by the provider base-class interface
        final_api_key: Final = api_key or litellm.api_key or get_secret_str("BYTEPLUS_API_KEY")
        if final_api_key is None:
            raise ValueError("BYTEPLUS_API_KEY is required for BytePlus Seed ASR")
        return {  # mutable-ok: websocket handshake headers
            **headers,
            "X-Api-Key": final_api_key,
            "X-Api-Resource-Id": SEED_ASR_RESOURCE_ID,
            "X-Api-Connect-Id": str(uuid4()),
            "X-Api-Request-Id": str(uuid4()),
        }

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict[str, object],  # mutable-ok: required by the provider base-class interface
        litellm_params: dict[str, object],  # mutable-ok: required by the provider base-class interface
        stream: bool | None = None,
    ) -> str:
        raw_base_url: Final = api_base or get_secret_str("BYTEPLUS_API_BASE") or self.DEFAULT_BASE_URL
        parsed: Final = urlsplit(raw_base_url)
        scheme: Final = "wss" if parsed.scheme in ("https", "wss") else "ws" if parsed.scheme in ("http", "ws") else ""
        if not scheme or not parsed.hostname or parsed.username is not None or parsed.password is not None:
            raise ValueError("BytePlus Seed ASR api_base must be an HTTP(S) or WebSocket URL without credentials")
        return urlunsplit((scheme, parsed.netloc, SEED_ASR_PATH, "", ""))

    def transform_audio_transcription_request(
        self,
        model: str,
        audio_file: FileTypes,
        optional_params: dict[str, object],  # mutable-ok: required by the provider base-class interface
        litellm_params: dict[str, object],  # mutable-ok: required by the provider base-class interface
    ) -> AudioTranscriptionRequestData:
        raise RuntimeError("BytePlus Seed ASR uses its dedicated WebSocket handler")

    def transform_audio_transcription_response(self, raw_response: httpx.Response) -> TranscriptionResponse:
        raise RuntimeError("BytePlus Seed ASR uses its dedicated WebSocket handler")

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, str] | Headers,  # mutable-ok: required by the provider base-class interface
    ) -> BaseLLMException:
        return BytePlusSeedASRException(status_code=status_code, message=error_message, headers=headers)
