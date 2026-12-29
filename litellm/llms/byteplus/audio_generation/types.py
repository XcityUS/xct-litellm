from collections.abc import Mapping

from pydantic import ConfigDict, PrivateAttr

from litellm.types.llms.base import LiteLLMPydanticObjectBase


class SeedAudioTrack(LiteLLMPydanticObjectBase):
    url: str
    type: str | None = None
    description: str | None = None


class SeedAudioSubtitle(LiteLLMPydanticObjectBase):
    format: str
    url: str


class SeedAudioContent(LiteLLMPydanticObjectBase):
    audios: tuple[SeedAudioTrack, ...] = ()
    subtitles: tuple[SeedAudioSubtitle, ...] = ()
    subtitles_source: tuple[SeedAudioSubtitle, ...] = ()
    video_url: str | None = None


class SeedAudioUsage(LiteLLMPydanticObjectBase):
    duration_ms: int | None = None
    final_duration_ms: int | None = None


class SeedAudioGenerationResponse(LiteLLMPydanticObjectBase):
    id: str | None = None
    created: int | None = None
    model: str | None = None
    content: SeedAudioContent
    usage: SeedAudioUsage | None = None
    output_format: str | None = None
    audio_config: Mapping[str, int] | None = None
    dubbing_config: Mapping[str, str] | None = None

    model_config = ConfigDict(extra="ignore", protected_namespaces=())
    _hidden_params: dict[str, object] = PrivateAttr(  # mutable-ok: logging reads a mutable hidden-params dictionary
        default_factory=dict
    )

    def set_response_cost(self, response_cost: float) -> None:
        self._hidden_params["response_cost"] = response_cost
