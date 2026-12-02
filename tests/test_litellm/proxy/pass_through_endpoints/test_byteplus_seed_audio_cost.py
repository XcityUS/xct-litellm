from typing import Final
from unittest.mock import MagicMock

import pytest

from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.proxy.pass_through_endpoints.success_handler import (
    PassThroughEndpointLogging,
)
from litellm.types.passthrough_endpoints.pass_through_endpoints import (
    PassthroughStandardLoggingPayload,
)


def test_set_cost_per_request_prices_byteplus_seed_audio_usage() -> None:
    handler: Final = PassThroughEndpointLogging()
    logging_obj: Final = MagicMock(spec=LiteLLMLoggingObj)
    logging_obj.model_call_details = {}
    payload: Final = PassthroughStandardLoggingPayload(
        url="https://ark.ap-southeast.bytepluses.com/api/v3/contents/generations",
        request_body={
            "model": "dola-seed-audio-1-5-261128",
            "content": [{"type": "text", "text": "Say exactly: billed."}],
        },
        response_body={"usage": {"duration_ms": 4160, "final_duration_ms": 3930}},
        request_method="POST",
        cost_per_request=0.0,
    )

    result_kwargs: Final = handler._set_cost_per_request(
        logging_obj=logging_obj,
        passthrough_logging_payload=payload,
        kwargs={},
    )

    assert result_kwargs["response_cost"] == pytest.approx(0.009825)
    assert logging_obj.model_call_details["response_cost"] == pytest.approx(0.009825)
