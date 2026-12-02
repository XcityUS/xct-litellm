from collections.abc import Mapping
from math import isfinite
from types import MappingProxyType
from typing import Final, Literal, TypeAlias, cast  # noqa: TID251  # untrusted JSON is runtime-validated before casts

SEED_AUDIO_15_MODEL: Final = "dola-seed-audio-1-5-261128"
SeedAudioBillingMode: TypeAlias = Literal["audio_generation", "video_voice_over", "video_dubbing", "audio_separation"]

PRICE_PER_MINUTE_USD: Final[Mapping[SeedAudioBillingMode, float]] = MappingProxyType(
    {
        "audio_generation": 0.15,
        "video_voice_over": 0.9,
        "video_dubbing": 0.6,
        "audio_separation": 0.05,
    }
)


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


def _content_items(request_body: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    content: Final = request_body.get("content")
    if not isinstance(content, (list, tuple)):
        return ()
    content_values: Final = cast(  # cast-ok: container type is checked and each opaque element is parsed below
        list[object] | tuple[object, ...], content
    )
    return tuple(item for value in content_values if (item := _string_keyed_mapping(value)) is not None)


def seed_audio_billing_mode(request_body: Mapping[str, object]) -> SeedAudioBillingMode:
    content: Final = _content_items(request_body)
    roles: Final = frozenset(item.get("role") for item in content if isinstance(item.get("role"), str))
    if isinstance(request_body.get("dubbing_config"), Mapping) or "dubbing_video" in roles:
        return "video_dubbing"
    if "separate_audio" in roles:
        return "audio_separation"
    if any(item.get("type") == "video_url" for item in content):
        return "video_voice_over"
    return "audio_generation"


def _duration_ms(response_body: Mapping[str, object]) -> float | None:
    usage: Final = _string_keyed_mapping(response_body.get("usage"))
    if usage is None:
        return None

    final_duration: Final = usage.get("final_duration_ms")
    if not isinstance(final_duration, bool) and isinstance(final_duration, (int, float)):
        duration: Final = float(final_duration)
        if isfinite(duration) and duration >= 0:
            return duration

    raw_duration: Final = usage.get("duration_ms")
    if not isinstance(raw_duration, bool) and isinstance(raw_duration, (int, float)):
        duration_fallback: Final = float(raw_duration)
        if isfinite(duration_fallback) and duration_fallback >= 0:
            return duration_fallback
    return None


def seed_audio_cost_usd(duration_ms: float, mode: SeedAudioBillingMode) -> float:
    return duration_ms * PRICE_PER_MINUTE_USD[mode] / 60_000


def seed_audio_response_cost(
    request_body: object,
    response_body: object,
) -> float | None:
    parsed_request: Final = _string_keyed_mapping(request_body)
    parsed_response: Final = _string_keyed_mapping(response_body)
    if parsed_request is None or parsed_response is None:
        return None
    model: Final = parsed_request.get("model")
    if not isinstance(model, str) or model.removeprefix("byteplus/") != SEED_AUDIO_15_MODEL:
        return None
    duration_ms: Final = _duration_ms(parsed_response)
    if duration_ms is None:
        return None
    return seed_audio_cost_usd(duration_ms=duration_ms, mode=seed_audio_billing_mode(parsed_request))
