from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final, Literal, TypeAlias, cast  # noqa: TID251  # untrusted JSON is runtime-validated before casts
from urllib.parse import urlparse

from litellm.llms.byteplus.audio_speech.pricing import SEED_AUDIO_15_MODEL

SeedAudioTask: TypeAlias = Literal["text_to_audio", "reference", "separation", "dubbing"]

_ALLOWED_REQUEST_KEYS: Final = frozenset(
    ("model", "content", "output_format", "audio_config", "watermark", "include", "dubbing_config")
)
_OUTPUT_FORMATS: Final = frozenset(("wav", "mp3", "pcm", "ogg_opus"))
_SAMPLE_RATES: Final = frozenset((8000, 16000, 24000, 32000, 44100, 48000))
_INCLUDE_VALUES: Final = frozenset(
    ("video_url", "subtitles.srt", "subtitles.jsonl", "subtitles_source.srt", "subtitles_source.jsonl")
)
_DUBBING_LANGUAGES: Final = frozenset(
    (
        "zh",
        "en",
        "ja",
        "ko",
        "de",
        "fr",
        "pt-BR",
        "th",
        "id",
        "vi",
        "ms",
        "fil",
        "it",
        "ru",
        "nl",
        "pl",
        "tr",
        "sv",
        "es-ES",
        "es-MX",
        "ar",
        "pt-PT",
        "fi",
        "da",
        "no",
        "cs",
        "hu",
        "el",
        "ro",
        "hi",
    )
)
_DIALOGUE_ENHANCEMENT: Final = frozenset(("off", "low", "medium", "high"))
_AUDIO_CONFIG_KEYS: Final = frozenset(("sample_rate", "speech_rate", "loudness_rate", "pitch_rate"))
_RATE_LIMITS: Final[Mapping[str, tuple[int, int]]] = MappingProxyType(
    {"speech_rate": (-50, 100), "loudness_rate": (-50, 100), "pitch_rate": (-12, 12)}
)
_REFERENCE_AUDIO_MAX_BYTES: Final = 15 * 1024 * 1024
_SEPARATION_AUDIO_MAX_BYTES: Final = 90 * 1024 * 1024
_IMAGE_MAX_BYTES: Final = 10 * 1024 * 1024
_MAX_PROMPT_CHARS: Final = 10_000
_MAX_REFERENCE_AUDIO: Final = 6


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be an object")
    raw_mapping: Final = cast(  # cast-ok: the Mapping runtime check establishes opaque key and value types
        Mapping[object, object], value
    )
    if not all(isinstance(key, str) for key in raw_mapping):
        raise TypeError(f"{label} keys must be strings")
    return cast(  # cast-ok: every key is validated as a string before this mapping crosses the boundary
        Mapping[str, object], raw_mapping
    )


def _sequence(value: object, label: str) -> Sequence[object]:
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{label} must be an array")
    return cast(  # cast-ok: container type is checked and each opaque element is parsed below
        Sequence[object], value
    )


def _required_string(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a non-empty string")
    if not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _optional_int(value: object, label: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    return value


def _decoded_data_uri_bytes(url: str) -> int | None:
    if not url.startswith("data:"):
        return None
    header, separator, payload = url.partition(",")
    if separator != "," or ";base64" not in header.lower():
        raise ValueError("data URI must use base64 encoding")
    padding: Final = payload.endswith("==") + payload.endswith("=")
    return max((len(payload) * 3) // 4 - padding, 0)


def _assert_size(url: str, limit: int, label: str) -> None:
    decoded: Final = _decoded_data_uri_bytes(url)
    if decoded is not None and decoded > limit:
        raise ValueError(f"{label} exceeds {limit} bytes")


def _http_or_tos_url(url: str, label: str) -> str:
    parsed: Final = urlparse(url)
    if parsed.scheme in ("http", "https") and parsed.netloc:
        return url
    if parsed.scheme == "tos" and parsed.netloc:
        return url
    raise ValueError(f"{label} must be an http(s) or tos URL")


def _audio_url(url: str, *, allow_voice_id: bool, size_limit: int) -> str:
    if allow_voice_id and url.startswith(("speaker://", "file://")):
        if url in ("speaker://", "file://"):
            raise ValueError("audio voice id is incomplete")
        return url
    if url.startswith("data:audio/"):
        _assert_size(url, size_limit, "audio")
        return url
    return _http_or_tos_url(url, "audio url")


def _image_url(url: str) -> str:
    if url.startswith("data:image/"):
        _assert_size(url, _IMAGE_MAX_BYTES, "image")
        return url
    return _http_or_tos_url(url, "image url")


def _nested_url(item: Mapping[str, object], field: str) -> str:
    nested: Final = _mapping(item.get(field), field)
    return _required_string(nested.get("url"), f"{field}.url")


def _present_fields(fields: tuple[tuple[str, object | None], ...]) -> Mapping[str, object]:
    return MappingProxyType(
        {
            key: value for key, value in fields if value is not None
        }  # mutable-ok: provider request bodies are JSON objects
    )


def seed_audio_model_id(model: str) -> str:
    normalized: Final = model.removeprefix("byteplus/")
    if normalized != SEED_AUDIO_15_MODEL:
        raise ValueError(f"audio generation requires model {SEED_AUDIO_15_MODEL}")
    return normalized


def _audio_config(value: object, task: SeedAudioTask) -> Mapping[str, object] | None:
    if value is None:
        return None
    config: Final = _mapping(value, "audio_config")
    unknown: Final = tuple(key for key in config if key not in _AUDIO_CONFIG_KEYS)
    if unknown:
        raise ValueError(f"unsupported audio_config fields: {', '.join(unknown)}")
    sample_rate: Final = _optional_int(config.get("sample_rate"), "audio_config.sample_rate")
    if sample_rate is not None and sample_rate not in _SAMPLE_RATES:
        raise ValueError("audio_config.sample_rate is not supported")
    present_rates: Final = tuple(name for name in _RATE_LIMITS if config.get(name) is not None)
    if task in ("separation", "dubbing") and present_rates:
        raise ValueError(f"{task} does not support speech_rate, loudness_rate, or pitch_rate")
    for name, bounds in _RATE_LIMITS.items():
        rate = _optional_int(config.get(name), f"audio_config.{name}")
        if rate is None:
            continue
        low, high = bounds
        if rate < low or rate > high:
            raise ValueError(f"audio_config.{name} is out of range")
    return MappingProxyType({key: config[key] for key in config if config[key] is not None})


def _include(value: object, task: SeedAudioTask, has_video: bool) -> tuple[str, ...] | None:
    if value is None:
        return None
    items: Final = tuple(_required_string(item, "include item") for item in _sequence(value, "include"))
    unknown: Final = tuple(item for item in items if item not in _INCLUDE_VALUES)
    if unknown:
        raise ValueError(f"unsupported include values: {', '.join(unknown)}")
    if "video_url" in items and not has_video:
        raise ValueError("include video_url requires a video input")
    source_items: Final = tuple(item for item in items if item.startswith("subtitles_source."))
    if source_items and task != "dubbing":
        raise ValueError("source subtitles are only available for video dubbing")
    if task == "separation" and items:
        raise ValueError("audio separation does not return subtitles or video")
    return items


def _glossary_entry(value: object) -> Mapping[str, object]:
    glossary: Final = _mapping(value, "glossary")
    source: Final = _required_string(glossary.get("source"), "glossary.source")
    target: Final = glossary.get("target")
    if target is None:
        return MappingProxyType({"source": source})
    if not isinstance(target, str) or not target.strip():
        raise ValueError("glossary.target must be a non-empty string")
    return MappingProxyType({"source": source, "target": target})


def _glossary(value: object) -> tuple[Mapping[str, object], ...]:
    entries: Final = _sequence(value, "dubbing_config.glossaries")
    if len(entries) > 20:
        raise ValueError("dubbing_config.glossaries supports at most 20 entries")
    return tuple(_glossary_entry(entry) for entry in entries)


def _dubbing_config(value: object, task: SeedAudioTask) -> Mapping[str, object] | None:
    if task != "dubbing":
        if value is not None:
            raise ValueError("dubbing_config is only valid for video dubbing")
        return None
    config: Final = _mapping(value, "dubbing_config")
    language: Final = _required_string(config.get("target_language"), "dubbing_config.target_language")
    if language not in _DUBBING_LANGUAGES:
        raise ValueError("dubbing_config.target_language is not supported")
    custom_subtitle: Final = config.get("custom_subtitle")
    glossaries: Final = config.get("glossaries")
    if custom_subtitle is not None and glossaries is not None:
        raise ValueError("custom_subtitle and glossaries cannot be used together")
    enhancement: Final = config.get("dialogue_enhancement")
    if enhancement is not None and enhancement not in _DIALOGUE_ENHANCEMENT:
        raise ValueError("dubbing_config.dialogue_enhancement is not supported")
    subtitle_payload: Final = (
        None
        if custom_subtitle is None
        else MappingProxyType(
            {
                "format": "srt",
                "url": _http_or_tos_url(
                    _required_string(_mapping(custom_subtitle, "custom_subtitle").get("url"), "custom_subtitle.url"),
                    "custom_subtitle.url",
                ),
            }
        )
    )
    if custom_subtitle is not None:
        subtitle_format: Final = _mapping(custom_subtitle, "custom_subtitle").get("format", "srt")
        if subtitle_format != "srt":
            raise ValueError("custom_subtitle.format must be srt")
    return _present_fields(
        (
            ("target_language", language),
            ("custom_subtitle", subtitle_payload),
            ("glossaries", None if glossaries is None else _glossary(glossaries)),
            ("dialogue_enhancement", enhancement if isinstance(enhancement, str) else None),
        )
    )


def _task_from_roles(roles: frozenset[str]) -> SeedAudioTask:
    if "dubbing_video" in roles:
        if roles != frozenset(("dubbing_video",)):
            raise ValueError("video dubbing cannot be combined with other roles")
        return "dubbing"
    if "separate_audio" in roles:
        if roles != frozenset(("separate_audio",)):
            raise ValueError("audio separation cannot be combined with other roles")
        return "separation"
    if roles:
        allowed: Final = frozenset(("reference_audio", "reference_image", "reference_video"))
        if not roles <= allowed:
            raise ValueError("unsupported content role")
        return "reference"
    return "text_to_audio"


def _parse_content_item(item: Mapping[str, object]) -> tuple[Mapping[str, object], str | None]:
    item_type: Final = item.get("type")
    if item_type == "text":
        if item.get("role") is not None:
            raise ValueError("text content cannot set a role")
        text: Final = _required_string(item.get("text"), "content.text")
        if len(text) > _MAX_PROMPT_CHARS:
            raise ValueError("content.text exceeds 10000 characters")
        return MappingProxyType({"type": "text", "text": text}), None
    role: Final = _required_string(item.get("role"), "content.role")
    if item_type == "audio_url":
        size_limit: Final = _SEPARATION_AUDIO_MAX_BYTES if role == "separate_audio" else _REFERENCE_AUDIO_MAX_BYTES
        return (
            MappingProxyType(
                {
                    "type": "audio_url",
                    "role": role,
                    "audio_url": MappingProxyType(
                        {
                            "url": _audio_url(
                                _nested_url(item, "audio_url"),
                                allow_voice_id=role == "reference_audio",
                                size_limit=size_limit,
                            )
                        }
                    ),
                }
            ),
            role,
        )
    if item_type == "image_url":
        return (
            MappingProxyType(
                {
                    "type": "image_url",
                    "role": role,
                    "image_url": MappingProxyType({"url": _image_url(_nested_url(item, "image_url"))}),
                }
            ),
            role,
        )
    if item_type == "video_url":
        return (
            MappingProxyType(
                {
                    "type": "video_url",
                    "role": role,
                    "video_url": MappingProxyType(
                        {"url": _http_or_tos_url(_nested_url(item, "video_url"), "video url")}
                    ),
                }
            ),
            role,
        )
    raise ValueError(f"unsupported content type: {item_type}")


def _validate_task_shape(
    *,
    task: SeedAudioTask,
    text_count: int,
    audio_count: int,
    image_count: int,
    video_count: int,
) -> None:
    if text_count > 1:
        raise ValueError("content can include only one text prompt")
    if task == "text_to_audio" and text_count != 1:
        raise ValueError("text-to-audio requires one text prompt")
    if task == "reference":
        if text_count != 1:
            raise ValueError("reference generation requires one text prompt")
        if audio_count > _MAX_REFERENCE_AUDIO or image_count > 1 or video_count > 1:
            raise ValueError("reference generation accepts up to 6 audio clips, 1 image, and 1 video")
        if image_count and (audio_count or video_count):
            raise ValueError("a reference image cannot be combined with audio or video")
        if not (audio_count or image_count or video_count):
            raise ValueError("reference generation requires a reference asset")
        return
    if task == "separation" and (text_count != 1 or audio_count != 1 or image_count or video_count):
        raise ValueError("audio separation requires one text prompt and one audio clip")
    if task == "dubbing" and (text_count or audio_count or image_count or video_count != 1):
        raise ValueError("video dubbing requires one video and no prompt, image, or audio")


def parse_seed_audio_generation_request(
    *,
    model: object,
    content: object,
    output_format: object = None,
    audio_config: object = None,
    watermark: object = None,
    include: object = None,
    dubbing_config: object = None,
    extra_keys: Sequence[str] = (),
) -> Mapping[str, object]:
    unknown_keys: Final = tuple(key for key in extra_keys if key not in _ALLOWED_REQUEST_KEYS)
    if unknown_keys:
        raise ValueError(f"unsupported audio generation fields: {', '.join(unknown_keys)}")
    if not isinstance(model, str):
        raise TypeError("model must be a string")
    provider_model: Final = seed_audio_model_id(model)
    parsed_pairs: Final = tuple(
        _parse_content_item(item)
        for item in (_mapping(value, "content item") for value in _sequence(content, "content"))
    )
    if not parsed_pairs:
        raise ValueError("content must not be empty")
    parsed_items: Final = tuple(item for item, _role in parsed_pairs)
    roles: Final = tuple(role for _item, role in parsed_pairs if role is not None)
    text_count: Final = sum(1 for item in parsed_items if item.get("type") == "text")
    audio_count: Final = sum(1 for item in parsed_items if item.get("type") == "audio_url")
    image_count: Final = sum(1 for item in parsed_items if item.get("type") == "image_url")
    video_count: Final = sum(1 for item in parsed_items if item.get("type") == "video_url")
    task: Final = _task_from_roles(frozenset(roles))
    _validate_task_shape(
        task=task,
        text_count=text_count,
        audio_count=audio_count,
        image_count=image_count,
        video_count=video_count,
    )
    if output_format is not None and output_format not in _OUTPUT_FORMATS:
        raise ValueError("output_format is not supported")
    if watermark is not None and not isinstance(watermark, bool):
        raise TypeError("watermark must be a boolean")
    parsed_audio_config: Final = _audio_config(audio_config, task)
    parsed_include: Final = _include(include, task, video_count == 1)
    parsed_dubbing: Final = _dubbing_config(dubbing_config, task)
    return _present_fields(
        (
            ("model", provider_model),
            ("content", parsed_items),
            ("output_format", output_format if isinstance(output_format, str) else None),
            ("audio_config", parsed_audio_config),
            ("watermark", watermark if isinstance(watermark, bool) else None),
            ("include", parsed_include),
            ("dubbing_config", parsed_dubbing),
        )
    )
