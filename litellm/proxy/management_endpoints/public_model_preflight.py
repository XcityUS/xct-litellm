from typing import Any, Final

from fastapi import HTTPException

from litellm.constants import LITELLM_PROXY_ADMIN_NAME
from litellm.integrations.xcity_wallet import xcity_wallet_billing_instance
from litellm.proxy.video_endpoints.byteplus_billing import BytePlusLedger, writer_db

_MINI: Final = "dreamina-seedance-2-0-mini-260615"


async def publication_preflight(models: list[dict[str, Any]]) -> dict[str, Any]:
    db = writer_db()
    wallet = xcity_wallet_billing_instance
    if db is None or not wallet.enabled:
        raise HTTPException(status_code=503, detail="Wallet or model inventory unavailable")
    inventory = await db.query_raw(
        """SELECT model_id AS id, model_name AS name, blocked,
                  model_info->'access_groups' AS groups,
                  coalesce(model_info->>'team_id','') <> '' AS scoped
           FROM "LiteLLM_ProxyModelTable" """
    )
    ledger = BytePlusLedger(db, wallet, LITELLM_PROXY_ADMIN_NAME)
    unready: set[str] = set()
    for item in models:
        name = item["model_name"]
        params = item.get("litellm_params") or {}
        model = params.get("model") or ""
        if (item.get("model_info") or {}).get("mode") != "video_generation":
            continue
        if not model.startswith("byteplus/") and params.get("custom_llm_provider") != "byteplus" and name != _MINI:
            continue
        try:
            if name == _MINI:
                rows = await db.query_raw(
                    """SELECT 1 FROM "LiteLLM_CredentialsTable" WHERE credential_name = 'Byteplus_video' LIMIT 1"""
                )
                if not rows or model != f"byteplus/{_MINI}" or params.get("litellm_credential_name") != "Byteplus_video":
                    unready.add(name)
                    continue
            await ledger.ensure_available(model)
        except Exception:
            unready.add(name)
    return {"inventory": inventory, "unready": sorted(unready), "markup": wallet.markup}
