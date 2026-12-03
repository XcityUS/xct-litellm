from __future__ import annotations

import asyncio
import gzip
import json
import shutil
import struct
import subprocess
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from contextlib import AbstractAsyncContextManager
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Protocol, cast  # noqa: TID251  # websocket JSON is runtime-validated

from websockets.asyncio.client import connect

from litellm.litellm_core_utils.audio_utils.utils import process_audio_file
from litellm.types.utils import FileTypes, TranscriptionResponse

from .transformation import BytePlusSeedASRConfig, BytePlusSeedASRException

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj


_FULL_CLIENT_REQUEST: Final = 0x1
_AUDIO_ONLY_REQUEST: Final = 0x2
_ERROR_RESPONSE: Final = 0xF
_LAST_PACKET_FLAG: Final = 0x2
_JSON_SERIALIZATION: Final = 0x1
_GZIP_COMPRESSION: Final = 0x1
_AUDIO_CHUNK_BYTES: Final = 6_400
_AUDIO_CHUNK_INTERVAL_SECONDS: Final = 0.2
_MAX_INPUT_BYTES: Final = 100 * 1024 * 1024
_MAX_PCM_BYTES: Final = 256 * 1024 * 1024
_MAX_WEBSOCKET_MESSAGE_BYTES: Final = 8 * 1024 * 1024
_DIRECT_FORMAT_BY_EXTENSION: Final[Mapping[str, str]] = MappingProxyType(
    {
        "mp3": "mp3",
        "wav": "wav",
        "wave": "wav",
        "ogg": "ogg",
        "oga": "ogg",
        "opus": "ogg",
        "pcm": "pcm",
        "raw": "pcm",
        "s16le": "pcm",
    }
)
_DIRECT_FORMAT_BY_CONTENT_TYPE: Final[Mapping[str, str]] = MappingProxyType(
    {
        "audio/mpeg": "mp3",
        "audio/mp3": "mp3",
        "audio/wav": "wav",
        "audio/wave": "wav",
        "audio/x-wav": "wav",
        "audio/ogg": "ogg",
        "audio/opus": "ogg",
        "application/ogg": "ogg",
        "audio/l16": "pcm",
        "audio/pcm": "pcm",
        "audio/x-pcm": "pcm",
    }
)
_DIRECT_FORMATS_MESSAGE: Final = "mp3, wav, ogg/opus, and 16 kHz mono s16le pcm"


class _WebSocketConnection(Protocol):
    async def send(self, message: bytes) -> None: ...

    async def recv(self) -> str | bytes: ...


class _WebSocketConnector(Protocol):
    def __call__(
        self,
        uri: str,
        *,
        additional_headers: Mapping[str, str],
        open_timeout: float,
        close_timeout: float,
        max_size: int | None,
    ) -> AbstractAsyncContextManager[_WebSocketConnection]: ...


class _LoggingHooks(Protocol):
    def pre_call(
        self,
        *,
        input: str,
        api_key: str,
        additional_args: Mapping[str, object],
    ) -> object: ...

    def post_call(
        self,
        *,
        input: str,
        api_key: str,
        additional_args: Mapping[str, object],
        original_response: Mapping[str, object],
    ) -> object: ...


class _ParsedPacket(Protocol):
    message_type: int
    flags: int
    payload: Mapping[str, object]


class _Packet:
    def __init__(self, message_type: int, flags: int, payload: Mapping[str, object]) -> None:
        self.message_type: Final = message_type
        self.flags: Final = flags
        self.payload: Final = payload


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


def _encode_packet(message_type: int, flags: int, serialization: int, payload: bytes) -> bytes:
    compressed: Final = gzip.compress(payload)
    header: Final = bytes(
        (
            0x11,
            (message_type << 4) | flags,
            (serialization << 4) | _GZIP_COMPRESSION,
            0,
        )
    )
    return header + struct.pack(">I", len(compressed)) + compressed


def _decode_packet(message: str | bytes) -> _ParsedPacket:
    if not isinstance(message, bytes) or len(message) < 8:
        raise BytePlusSeedASRException(status_code=502, message="BytePlus Seed ASR returned an invalid packet")
    message_type: Final = message[1] >> 4
    flags: Final = message[1] & 0x0F
    compression: Final = message[2] & 0x0F
    error_prefix_bytes: Final = 4 if message_type == _ERROR_RESPONSE else 0
    sequence_bytes: Final = 4 if flags & 0x1 else 0
    length_offset: Final = 4 + error_prefix_bytes + sequence_bytes
    if len(message) < length_offset + 4:
        raise BytePlusSeedASRException(status_code=502, message="BytePlus Seed ASR returned a truncated packet")
    payload_size: Final = int.from_bytes(message[length_offset : length_offset + 4], byteorder="big")
    payload_start: Final = length_offset + 4
    payload_bytes: Final = message[payload_start : payload_start + payload_size]
    if len(payload_bytes) != payload_size or payload_size > _MAX_WEBSOCKET_MESSAGE_BYTES:
        raise BytePlusSeedASRException(status_code=502, message="BytePlus Seed ASR returned an invalid payload size")
    try:
        decoded_bytes: Final = gzip.decompress(payload_bytes) if compression == _GZIP_COMPRESSION else payload_bytes
        decoded_json: Final = cast(  # cast-ok: provider JSON is validated by _string_keyed_mapping below
            object, json.loads(decoded_bytes)
        )
    except (OSError, UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise BytePlusSeedASRException(
            status_code=502,
            message="BytePlus Seed ASR returned an invalid payload",
        ) from exc
    payload: Final = _string_keyed_mapping(decoded_json)
    if payload is None:
        raise BytePlusSeedASRException(status_code=502, message="BytePlus Seed ASR returned a non-object payload")
    return _Packet(message_type=message_type, flags=flags, payload=payload)


def _provider_error(packet: _ParsedPacket) -> BytePlusSeedASRException:
    message: Final = packet.payload.get("message")
    error: Final = _string_keyed_mapping(packet.payload.get("error"))
    nested_message: Final = error.get("message") if error is not None else None
    final_message: Final = (
        message
        if isinstance(message, str) and message
        else nested_message
        if isinstance(nested_message, str) and nested_message
        else "BytePlus Seed ASR request failed"
    )
    return BytePlusSeedASRException(status_code=502, message=final_message)


def _explicit_content_type(audio_file: FileTypes) -> str | None:
    if isinstance(audio_file, tuple) and len(audio_file) >= 3:
        tuple_content_type: Final = audio_file[2]
        if isinstance(tuple_content_type, str) and tuple_content_type:
            return tuple_content_type
    attribute_content_type: Final = getattr(audio_file, "content_type", None)
    return attribute_content_type if isinstance(attribute_content_type, str) and attribute_content_type else None


def _direct_audio_format(filename: str, content_type: str | None) -> str | None:
    extension: Final = filename.rsplit(".", maxsplit=1)[-1].lower() if "." in filename else ""
    extension_format: Final = _DIRECT_FORMAT_BY_EXTENSION.get(extension)
    if extension_format is not None:
        return extension_format
    if content_type is None:
        return None
    normalized_content_type: Final = content_type.split(";", maxsplit=1)[0].strip().lower()
    return _DIRECT_FORMAT_BY_CONTENT_TYPE.get(normalized_content_type)


def _audio_request_config(audio_format: str) -> Mapping[str, object]:
    if audio_format != "pcm":
        return {"format": audio_format}
    return {
        "format": "pcm",
        "codec": "raw",
        "rate": 16_000,
        "bits": 16,
        "channel": 1,
    }


def _ffmpeg_to_pcm(audio: bytes, timeout: float) -> bytes:
    if len(audio) > _MAX_INPUT_BYTES:
        raise BytePlusSeedASRException(status_code=400, message="Audio file exceeds the BytePlus Seed ASR size limit")
    ffmpeg: Final = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise BytePlusSeedASRException(
            status_code=400,
            message=(
                f"Unsupported audio format. Upload {_DIRECT_FORMATS_MESSAGE} directly, "
                "or install ffmpeg to convert other formats."
            ),
        )
    command: Final = (
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-i",
        "pipe:0",
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "-ac",
        "1",
        "-ar",
        "16000",
        "pipe:1",
    )
    try:
        result: Final = subprocess.run(
            command,
            input=audio,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise BytePlusSeedASRException(status_code=408, message="Audio conversion timed out") from exc
    if result.returncode != 0:
        error: Final = result.stderr.decode("utf-8", errors="replace")[:1_000]
        raise BytePlusSeedASRException(status_code=400, message=f"Audio conversion failed: {error}")
    if not result.stdout:
        raise BytePlusSeedASRException(status_code=400, message="Audio conversion produced no samples")
    if len(result.stdout) > _MAX_PCM_BYTES:
        raise BytePlusSeedASRException(status_code=400, message="Converted audio exceeds the BytePlus Seed ASR limit")
    return result.stdout


async def _send_audio(
    websocket: _WebSocketConnection,
    audio: bytes,
    sleep: Callable[[float], Awaitable[None]],
) -> None:
    chunks: Final = tuple(
        audio[offset : offset + _AUDIO_CHUNK_BYTES] for offset in range(0, len(audio), _AUDIO_CHUNK_BYTES)
    )
    for index, chunk in enumerate(chunks):
        is_last = index == len(chunks) - 1
        await websocket.send(
            _encode_packet(
                message_type=_AUDIO_ONLY_REQUEST,
                flags=_LAST_PACKET_FLAG if is_last else 0,
                serialization=0,
                payload=chunk,
            )
        )
        if not is_last:
            await sleep(_AUDIO_CHUNK_INTERVAL_SECONDS)


async def _receive_final(websocket: _WebSocketConnection) -> Mapping[str, object]:
    while True:
        packet = _decode_packet(await websocket.recv())
        if packet.message_type == _ERROR_RESPONSE:
            raise _provider_error(packet)
        if packet.flags & _LAST_PACKET_FLAG:
            return packet.payload


def _transcription_result(payload: Mapping[str, object]) -> tuple[str, float]:
    result: Final = _string_keyed_mapping(payload.get("result"))
    text: Final = result.get("text") if result is not None else None
    audio_info: Final = _string_keyed_mapping(payload.get("audio_info"))
    duration_ms: Final = audio_info.get("duration") if audio_info is not None else None
    if isinstance(duration_ms, bool) or not isinstance(duration_ms, (int, float)) or duration_ms < 0:
        raise BytePlusSeedASRException(status_code=502, message="BytePlus Seed ASR response omitted audio duration")
    if text is not None and not isinstance(text, str):
        raise BytePlusSeedASRException(status_code=502, message="BytePlus Seed ASR returned invalid result.text")
    return text or "", float(duration_ms) / 1_000


class BytePlusSeedASRHandler:
    def __init__(
        self,
        *,
        websocket_connector: _WebSocketConnector | None = None,
        audio_converter: Callable[[bytes, float], bytes] | None = None,
        sleep: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        self._websocket_connector: Final = (
            websocket_connector
            or cast(  # cast-ok: websockets.connect satisfies the protocol
                _WebSocketConnector, connect
            )
        )
        self._audio_converter: Final = audio_converter or _ffmpeg_to_pcm
        self._sleep: Final = sleep or asyncio.sleep

    def audio_transcriptions(
        self,
        model: str,
        audio_file: FileTypes,
        optional_params: dict[str, object],  # mutable-ok: signature compatibility with litellm.transcription
        litellm_params: dict[str, object],  # mutable-ok: signature compatibility with litellm.transcription
        model_response: TranscriptionResponse,
        timeout: float,
        logging_obj: LiteLLMLoggingObj,
        api_key: str | None,
        api_base: str | None,
        atranscription: bool = False,
        provider_config: BytePlusSeedASRConfig | None = None,
    ) -> TranscriptionResponse | Coroutine[object, object, TranscriptionResponse]:
        coroutine: Final = self._async_audio_transcriptions(
            model=model,
            audio_file=audio_file,
            optional_params=optional_params,
            litellm_params=litellm_params,
            model_response=model_response,
            timeout=timeout,
            logging_obj=logging_obj,
            api_key=api_key,
            api_base=api_base,
            provider_config=provider_config or BytePlusSeedASRConfig(),
        )
        if atranscription:
            return coroutine
        return asyncio.run(coroutine)

    async def _async_audio_transcriptions(
        self,
        model: str,
        audio_file: FileTypes,
        optional_params: dict[str, object],  # mutable-ok: signature compatibility with litellm.transcription
        litellm_params: dict[str, object],  # mutable-ok: signature compatibility with litellm.transcription
        model_response: TranscriptionResponse,
        timeout: float,
        logging_obj: LiteLLMLoggingObj,
        api_key: str | None,
        api_base: str | None,
        provider_config: BytePlusSeedASRConfig,
    ) -> TranscriptionResponse:
        processed_audio: Final = process_audio_file(audio_file)
        if not processed_audio.file_content:
            raise BytePlusSeedASRException(status_code=400, message="Audio file is empty")
        if len(processed_audio.file_content) > _MAX_INPUT_BYTES:
            raise BytePlusSeedASRException(
                status_code=400,
                message="Audio file exceeds the BytePlus Seed ASR size limit",
            )
        direct_format: Final = _direct_audio_format(
            processed_audio.filename,
            _explicit_content_type(audio_file),
        )
        if direct_format is None:
            audio = await asyncio.to_thread(self._audio_converter, processed_audio.file_content, timeout)
            audio_format = "pcm"
        else:
            audio = processed_audio.file_content
            audio_format = direct_format
        headers: Final = provider_config.validate_environment(
            headers={},  # mutable-ok: provider config requires a mutable header dictionary
            model=model,
            messages=[],  # mutable-ok: provider config requires the base mutable message list
            optional_params=optional_params,
            litellm_params=litellm_params,
            api_key=api_key,
            api_base=api_base,
        )
        websocket_url: Final = provider_config.get_complete_url(
            api_base=api_base,
            api_key=api_key,
            model=model,
            optional_params=optional_params,
            litellm_params=litellm_params,
        )
        request_body: Final = {  # mutable-ok: provider request JSON must remain a dictionary for logging
            "user": {"uid": "tokenhub"},  # mutable-ok: provider request JSON object
            "audio": dict(_audio_request_config(audio_format)),  # mutable-ok: provider request JSON object
            "request": {  # mutable-ok: provider request JSON object
                "model_name": "bigmodel",
                "enable_itn": True,
                "enable_punc": True,
                "result_type": "full",
            },
        }
        logging_hooks: Final = cast(  # cast-ok: the LiteLLM logger supplies these two stable hooks
            _LoggingHooks, logging_obj
        )
        logging_hooks.pre_call(
            input=processed_audio.filename,
            api_key="",
            additional_args={  # mutable-ok: logger contract requires a dictionary
                "api_base": websocket_url,
                "complete_input_dict": request_body,
            },
        )
        try:
            async with asyncio.timeout(timeout):
                async with self._websocket_connector(
                    websocket_url,
                    additional_headers=headers,
                    open_timeout=min(timeout, 15.0),
                    close_timeout=min(timeout, 10.0),
                    max_size=_MAX_WEBSOCKET_MESSAGE_BYTES,
                ) as websocket:
                    await websocket.send(
                        _encode_packet(
                            message_type=_FULL_CLIENT_REQUEST,
                            flags=0,
                            serialization=_JSON_SERIALIZATION,
                            payload=json.dumps(request_body, separators=(",", ":")).encode("utf-8"),
                        )
                    )
                    initial_packet: Final = _decode_packet(await websocket.recv())
                    if initial_packet.message_type == _ERROR_RESPONSE:
                        raise _provider_error(initial_packet)
                    sender: Final = asyncio.create_task(_send_audio(websocket, audio, self._sleep))
                    try:
                        final_payload: Final = await _receive_final(websocket)
                        await sender
                    except BaseException:
                        sender.cancel()
                        await asyncio.gather(sender, return_exceptions=True)
                        raise
        except TimeoutError as exc:
            raise BytePlusSeedASRException(status_code=408, message="BytePlus Seed ASR request timed out") from exc
        except BytePlusSeedASRException:
            raise
        except Exception as exc:
            raise BytePlusSeedASRException(
                status_code=502, message=f"BytePlus Seed ASR connection failed: {exc}"
            ) from exc

        text, duration_seconds = _transcription_result(final_payload)
        response: Final = model_response
        response.text = text
        response._hidden_params = {  # pyright: ignore[reportPrivateUsage]  # mutable-ok: LiteLLM hidden metadata
            "model": model,
            "custom_llm_provider": "byteplus",
            "audio_transcription_duration": duration_seconds,
        }
        logging_hooks.post_call(
            input=processed_audio.filename,
            api_key="",
            additional_args={  # mutable-ok: logger contract requires a dictionary
                "complete_input_dict": request_body
            },
            original_response={  # mutable-ok: logger contract requires a dictionary
                "text": text,
                "audio_duration": duration_seconds,
            },
        )
        return response
