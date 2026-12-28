import math
import re
from collections.abc import Mapping, Sized
from types import MappingProxyType
from typing import Any, Final

import litellm
from litellm.types.utils import ImageResponse

SEEDREAM_55_MODEL: Final = "dola-seedream-5-5-261028"

# https://ai.byteplus.com/ark/region:ap-southeast-1/docs/model-pricing (Image generation models), read 2026-12-28:
# each input image is billed, and each output image by the tier its pixel count falls in.
SEEDREAM_55_INPUT_IMAGE_USD: Final = 0.008
SEEDREAM_55_OUTPUT_TIERS_USD: Final = ((1536**2 * 1.05**2, 0.02), (2048**2 * 1.05**2, 0.035), (2880**2, 0.079))
_SEEDREAM_55_PRESET_PIXELS: Final = MappingProxyType({"1K": 1024**2, "1.5K": 1536**2, "2K": 2048**2})
_PIXEL_SIZE: Final = re.compile(r"(\d+)x(\d+)")


def _pixels(size: object) -> float | None:
    if not isinstance(size, str):
        return None
    if size in _SEEDREAM_55_PRESET_PIXELS:
        return _SEEDREAM_55_PRESET_PIXELS[size]
    match: Final = _PIXEL_SIZE.fullmatch(size)
    return int(match.group(1)) * int(match.group(2)) if match else None


def _output_image_usd(pixels: float) -> float:
    return next(
        (price for limit, price in SEEDREAM_55_OUTPUT_TIERS_USD if pixels <= limit), SEEDREAM_55_OUTPUT_TIERS_USD[-1][1]
    )


def _input_image_count(optional_params: Mapping[str, object] | None) -> int:
    match optional_params.get("image") if optional_params else None:
        case str():
            return 1
        case Sized() as images:
            return len(images)
        case _:
            return 0


def _returned_size(image: object) -> str | None:
    match getattr(image, "provider_specific_fields", None):
        case {"size": str() as size}:
            return size
        case _:
            return None


def _seedream_55_cost(
    image_response: ImageResponse, optional_params: Mapping[str, object] | None, size: str | None
) -> float:
    requested_size: Final = optional_params.get("size") if optional_params else None
    requested_pixels: Final = _pixels(size) or _pixels(requested_size) or _SEEDREAM_55_PRESET_PIXELS["2K"]
    outputs: Final = tuple(_pixels(_returned_size(image)) or requested_pixels for image in image_response.data or ())
    if not outputs:
        return 0.0
    return _input_image_count(optional_params) * SEEDREAM_55_INPUT_IMAGE_USD + sum(
        _output_image_usd(pixels) for pixels in outputs
    )


def cost_calculator(
    model: str,
    image_response: Any,
    output_rate: float | None = None,
    optional_params: Mapping[str, object] | None = None,
    size: str | None = None,
) -> float:
    """
    BytePlus (seedream) image generation cost calculator.

    Cost is per generated image (output_cost_per_image from the model cost map)
    multiplied by the number of images returned. Seedream 5.5 also bills its input
    images and prices each output image by its pixel tier.
    """
    if not isinstance(image_response, ImageResponse):
        raise ValueError(f"image_response must be of type ImageResponse got type={type(image_response)}")
    if output_rate is None and model.removeprefix("byteplus/") == SEEDREAM_55_MODEL:
        return _seedream_55_cost(image_response, optional_params, size)

    rate: Final = (
        output_rate
        if output_rate is not None
        else litellm.get_model_info(model=model, custom_llm_provider=litellm.LlmProviders.BYTEPLUS.value).get(
            "output_cost_per_image"
        )
    )
    if rate is None or not math.isfinite(rate) or rate < 0:
        raise ValueError("Missing or invalid BytePlus output image rate")

    num_images: Final = len(image_response.data) if image_response.data else 0
    return rate * num_images
