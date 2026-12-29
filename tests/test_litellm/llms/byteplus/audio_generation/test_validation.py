from typing import Final

import pytest

from litellm.llms.byteplus.audio_generation.validation import parse_seed_audio_generation_request
from litellm.llms.byteplus.audio_speech.pricing import SEED_AUDIO_15_MODEL


def test_accepts_text_to_audio() -> None:
    request: Final = parse_seed_audio_generation_request(
        model=f"byteplus/{SEED_AUDIO_15_MODEL}",
        content=[{"type": "text", "text": "Rain on a quiet street."}],
        output_format="mp3",
    )

    assert request["model"] == SEED_AUDIO_15_MODEL
    assert request["content"] == ({"type": "text", "text": "Rain on a quiet street."},)
    assert request["output_format"] == "mp3"


def test_accepts_reference_audio_and_video() -> None:
    request: Final = parse_seed_audio_generation_request(
        model=SEED_AUDIO_15_MODEL,
        content=[
            {"type": "text", "text": "Dub this clip with the reference voice."},
            {
                "type": "audio_url",
                "role": "reference_audio",
                "audio_url": {"url": "data:audio/wav;base64,UklGRg=="},
            },
            {
                "type": "video_url",
                "role": "reference_video",
                "video_url": {"url": "https://studio.xcity.ai/clip.mp4"},
            },
        ],
        include=["video_url", "subtitles.srt"],
    )

    assert request["include"] == ("video_url", "subtitles.srt")


def test_accepts_separation_and_dubbing() -> None:
    separation: Final = parse_seed_audio_generation_request(
        model=SEED_AUDIO_15_MODEL,
        content=[
            {"type": "text", "text": "Split vocals and background."},
            {
                "type": "audio_url",
                "role": "separate_audio",
                "audio_url": {"url": "https://example.com/mix.wav"},
            },
        ],
    )
    dubbing: Final = parse_seed_audio_generation_request(
        model=SEED_AUDIO_15_MODEL,
        content=[
            {
                "type": "video_url",
                "role": "dubbing_video",
                "video_url": {"url": "https://example.com/source.mp4"},
            }
        ],
        dubbing_config={"target_language": "en"},
    )

    assert separation["content"][1]["role"] == "separate_audio"
    assert dubbing["dubbing_config"] == {"target_language": "en"}


@pytest.mark.parametrize(
    ("payload", "match"),
    (
        (
            {
                "model": SEED_AUDIO_15_MODEL,
                "content": [
                    {"type": "text", "text": "mix"},
                    {
                        "type": "image_url",
                        "role": "reference_image",
                        "image_url": {"url": "https://example.com/face.png"},
                    },
                    {
                        "type": "audio_url",
                        "role": "reference_audio",
                        "audio_url": {"url": "https://example.com/voice.wav"},
                    },
                ],
            },
            "cannot be combined",
        ),
        (
            {
                "model": SEED_AUDIO_15_MODEL,
                "content": [
                    {
                        "type": "video_url",
                        "role": "dubbing_video",
                        "video_url": {"url": "data:video/mp4;base64,AAAA"},
                    }
                ],
                "dubbing_config": {"target_language": "en"},
            },
            "video url",
        ),
        (
            {
                "model": "other-model",
                "content": [{"type": "text", "text": "hello"}],
            },
            "requires model",
        ),
        (
            {
                "model": SEED_AUDIO_15_MODEL,
                "content": [{"type": "text", "text": "hello"}],
                "extra_keys": ("temperature",),
            },
            "unsupported audio generation fields",
        ),
    ),
)
def test_rejects_invalid_generation_requests(payload: dict[str, object], match: str) -> None:
    extra_keys = payload.get("extra_keys", ())
    with pytest.raises((TypeError, ValueError), match=match):
        parse_seed_audio_generation_request(
            model=payload.get("model"),
            content=payload.get("content"),
            dubbing_config=payload.get("dubbing_config"),
            extra_keys=extra_keys if isinstance(extra_keys, tuple) else (),
        )
