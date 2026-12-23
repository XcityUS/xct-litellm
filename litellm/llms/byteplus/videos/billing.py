"""Request-scoped bridge to the gateway's persistent video ledger."""

from contextvars import ContextVar
from typing import Final, Protocol

from litellm.types.videos.main import VideoObject


class VideoBilling(Protocol):
    async def ensure_available(self, model: str) -> "VideoBilling": ...

    async def process(
        self,
        video: VideoObject,
        *,
        task_id: str,
        submitted_model: str | None,
        has_video_input: bool,
        resolution: str | None,
        download: bool = False,
    ) -> None: ...


video_billing: Final[ContextVar[VideoBilling | None]] = ContextVar("byteplus_video_billing", default=None)
