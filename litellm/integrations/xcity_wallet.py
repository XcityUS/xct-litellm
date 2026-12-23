"""
Xcity wallet billing callback (XCT-322 / S3).

Canonical system reference: xct-wallet `docs/kwh-credit-system.md`.

Debits the authenticated owner's wallet. Proxy admin calls stay in gateway
spend accounting and never target a personal wallet. KWH is a
display layer over the wallet's integer `credit` unit (1 KWH = 100 credits =
$0.10). The per-call charge carries a flat markup over upstream cost:

    billed_credits = round(response_cost_usd * 1000 * markup)   # markup=1.4

The wallet debit is idempotent on the LiteLLM call id, so retries / duplicate
callback fires never double-charge. This is post-hoc accounting that runs
alongside LiteLLM's own key budgets — it never blocks the (already completed)
request, and any failure is swallowed so billing can never break inference.

Enable by setting WALLET_BASE_URL + WALLET_SERVICE_TOKEN and registering in the
proxy config:

    litellm_settings:
      callbacks: litellm.integrations.xcity_wallet.xcity_wallet_billing_instance
"""

import math
import os
import re
from collections.abc import Mapping
from typing import Final, TypeGuard, cast
from uuid import NAMESPACE_URL, uuid5

import httpx

from litellm._logging import verbose_logger
from litellm.constants import LITELLM_PROXY_ADMIN_NAME
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.core_helpers import get_litellm_metadata_from_kwargs
from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
from litellm.types.llms.custom_http import httpxSpecialProvider
from litellm.types.videos.main import VideoObject

# 1 USD = 1000 credits (wallet internal peg); KWH is credits/100.
CREDITS_PER_USD = 1000
DEFAULT_MARKUP = 1.4

# Wallet debit product must be one of the wallet's allowed enum values.
_PRODUCT = "tokenhub"
_METER = "model_call"
_WALLET_USER: Final = re.compile(r"[\da-f]{8}-(?:[\da-f]{4}-){3}[\da-f]{12}", re.ASCII | re.IGNORECASE)


def is_wallet_user(user: object) -> TypeGuard[str]:
    return isinstance(user, str) and _WALLET_USER.fullmatch(user) is not None


def record_internal_cost(cost: float) -> None:
    verbose_logger.info("[xcity_wallet] internal_usage owner=proxy_admin cost_usd=%.10f", cost)


def _fields(value: object) -> Mapping[str, object]:
    return cast(Mapping[str, object], value) if isinstance(value, Mapping) else {}


class XcityWalletBilling(CustomLogger):
    def __init__(self) -> None:
        self.base_url = (os.getenv("WALLET_BASE_URL") or "").rstrip("/")
        self.service_token = os.getenv("WALLET_SERVICE_TOKEN") or ""
        try:
            self.markup = float(os.getenv("KWH_MARKUP") or DEFAULT_MARKUP)
        except (TypeError, ValueError):
            self.markup = DEFAULT_MARKUP
        self.enabled = bool(self.base_url and self.service_token)
        self.async_http_handler = (
            get_async_httpx_client(
                llm_provider=httpxSpecialProvider.LoggingCallback,
                params={"timeout": 5.0},  # mutable-ok: shared HTTP client factory requires a dict
            )
            if self.enabled
            else None
        )
        if not self.enabled:
            verbose_logger.info("[xcity_wallet] disabled — WALLET_BASE_URL / WALLET_SERVICE_TOKEN unset")

    def debit_payload(self, user: str, request_id: str, cost: float) -> dict[str, object] | None:
        if not is_wallet_user(user) or not request_id or not math.isfinite(cost):
            return None
        billed: Final = round(cost * CREDITS_PER_USD * self.markup)
        if billed <= 0:
            return None
        return {
            "user_id": user,
            "request_id": request_id if len(request_id) <= 128 else f"tokenhub:{uuid5(NAMESPACE_URL, request_id)}",
            "amount_credits": billed,
            "product": _PRODUCT,
            "meter": _METER,
            "upstream_cost_usd": float(cost),
        }

    async def send_debit(self, payload: dict[str, object]) -> int:
        if self.async_http_handler is None:
            raise RuntimeError("Wallet HTTP client is unavailable")
        resp: Final = await self.async_http_handler.post(
            f"{self.base_url}/v1/wallet/debit",
            json=payload,
            headers={"Authorization": f"Bearer {self.service_token}"},
        )
        return resp.status_code

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        if not self.enabled:
            return
        # The persistent BytePlus ledger queues this debit atomically with the usage claim.
        if isinstance(response_obj, VideoObject) and response_obj.wallet_debit_queued:
            return
        try:
            sl: Final = _fields(kwargs.get("standard_logging_object"))

            raw_cost: Final = sl.get("response_cost")
            response_cost: Final = kwargs.get("response_cost") if raw_cost is None else raw_cost
            # Cache hits / zero-cost calls: nothing to bill.
            if not isinstance(response_cost, (int, float)) or not math.isfinite(response_cost) or response_cost <= 0:
                return

            # end_user can come from the client. Only a gateway-authenticated owner can select a wallet.
            metadata: Final = _fields(get_litellm_metadata_from_kwargs(kwargs=kwargs))
            xct_user: Final = metadata.get("user_api_key_user_id")
            if xct_user == LITELLM_PROXY_ADMIN_NAME:
                if not isinstance(response_obj, VideoObject) or response_obj.settled_usage is None:
                    record_internal_cost(response_cost)
                return
            if not is_wallet_user(xct_user):
                verbose_logger.error("[xcity_wallet] unassigned cost_usd=%.10f invalid wallet owner", response_cost)
                return

            request_id = sl.get("id") or kwargs.get("litellm_call_id")
            if not request_id:
                return

            payload: Final = self.debit_payload(xct_user, str(request_id), response_cost)
            if payload is None:
                return
            model = sl.get("model") or kwargs.get("model")
            if model:
                payload["upstream_model"] = str(model)[:128]
            for k, src in (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens")):
                v = sl.get(src)
                if isinstance(v, int) and v >= 0:
                    payload[k] = v

            status: Final = await self.send_debit(payload)
            # 402 = insufficient credits: expected under post-paid accounting
            # (LiteLLM's key budget is the real-time gate); log, don't raise.
            if status not in (200, 402):
                verbose_logger.warning("[xcity_wallet] debit failed HTTP %s", status)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 402:
                verbose_logger.warning("[xcity_wallet] debit failed HTTP %s", exc.response.status_code)
        except Exception as e:  # never break inference on a billing error
            verbose_logger.warning("[xcity_wallet] debit failed: %s", type(e).__name__)


xcity_wallet_billing_instance = XcityWalletBilling()
