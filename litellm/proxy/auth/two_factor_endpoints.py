"""
Xcity TokenHub: self-service TOTP two-factor enrollment for Admin UI users.

    GET  /xct/2fa/status          -> {"enabled": bool, "pending": bool, "managed_by_env": bool}
    POST /xct/2fa/setup           -> {"secret": str, "otpauth_uri": str}   (starts enrollment)
    POST /xct/2fa/enable  {code}  -> {"enabled": true}                      (finishes enrollment)
    POST /xct/2fa/disable {code}  -> {"enabled": false}
    POST /xct/2fa/admin/reset {user_id}  (proxy admin only, recovery for a lost device)

Every call acts on the caller's own user (from its UI session key). Wrong codes count
toward the same lockout as failed logins.
"""

from __future__ import annotations

from typing import Final

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel

from litellm.proxy._types import LitellmUserRoles, ProxyErrorTypes, ProxyException, UserAPIKeyAuth
from litellm.proxy.auth import login_security
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

router: Final = APIRouter()

_TAGS: Final = ["Xcity security"]  # mutable-ok: FastAPI's route decorator only accepts a list


class TwoFactorCodeRequest(BaseModel):
    code: str


class TwoFactorResetRequest(BaseModel):
    user_id: str


def _prisma():
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise ProxyException(
            message="No database connected",
            type=ProxyErrorTypes.internal_server_error,
            param="DATABASE_URL",
            code=500,
        )
    return prisma_client


def _caller_user_id(auth: UserAPIKeyAuth) -> str:
    if not auth.user_id:
        raise ProxyException(
            message="This key is not linked to a user",
            type=ProxyErrorTypes.auth_error,
            param="user_id",
            code=400,
        )
    # Only a dashboard session (or the proxy admin) may change 2FA, never a plain API key.
    if auth.team_id != "litellm-dashboard" and auth.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise ProxyException(
            message="Two-factor settings can only be changed from a signed-in dashboard session",
            type=ProxyErrorTypes.auth_error,
            param="session",
            code=403,
        )
    return auth.user_id


async def _check_code(user_id: str, secret: str, code: str, request: Request) -> None:
    client_ip = login_security.get_client_ip(request)
    subject = f"2fa-settings:{user_id}"
    await login_security.ensure_not_locked(subject, client_ip)
    if not await login_security.verify_totp_once(user_id, secret, code):
        await login_security.record_failure(subject, client_ip, reason="totp_settings")
        raise ProxyException(
            message=login_security.INVALID_TOTP_MESSAGE,
            type=ProxyErrorTypes.auth_error,
            param="totp_invalid",
            code=400,
        )


@router.get("/xct/2fa/status", tags=_TAGS)
async def two_factor_status(auth: UserAPIKeyAuth = Depends(user_api_key_auth)) -> dict:
    user_id = auth.user_id or ""
    row = await login_security.get_user_row(_prisma(), user_id) if user_id else None
    state = login_security.two_factor_state(row) if row is not None else {}
    from litellm.constants import LITELLM_PROXY_ADMIN_NAME

    return {
        "user_id": user_id,
        "enabled": state.get("enabled") is True,
        "pending": bool(state.get("pending_secret")),
        "managed_by_env": user_id == LITELLM_PROXY_ADMIN_NAME and login_security.env_admin_totp_secret() is not None,
    }


@router.post("/xct/2fa/setup", tags=_TAGS)
async def two_factor_setup(auth: UserAPIKeyAuth = Depends(user_api_key_auth)) -> dict:
    user_id = _caller_user_id(auth)
    prisma = _prisma()
    row = await login_security.get_user_row(prisma, user_id)
    if row is None:
        raise ProxyException(
            message=f"User {user_id} not found", type=ProxyErrorTypes.not_found_error, param="user_id", code=404
        )
    state = login_security.two_factor_state(row)
    if state.get("enabled") is True:
        raise ProxyException(
            message="Two-factor authentication is already enabled. Disable it first.",
            type=ProxyErrorTypes.bad_request_error,
            param="enabled",
            code=400,
        )
    secret = login_security.generate_totp_secret()
    await login_security.save_two_factor_state(prisma, user_id, login_security.new_pending_state(state, secret))
    account = getattr(row, "user_email", None) or user_id
    return {"secret": secret, "otpauth_uri": login_security.otpauth_uri(secret, str(account))}


@router.post("/xct/2fa/enable", tags=_TAGS)
async def two_factor_enable(
    body: TwoFactorCodeRequest, request: Request, auth: UserAPIKeyAuth = Depends(user_api_key_auth)
) -> dict:
    user_id = _caller_user_id(auth)
    prisma = _prisma()
    row = await login_security.get_user_row(prisma, user_id)
    state = login_security.two_factor_state(row) if row is not None else {}
    secret = login_security.pending_secret(state)
    if not secret:
        raise ProxyException(
            message="Start setup first", type=ProxyErrorTypes.bad_request_error, param="pending", code=400
        )
    await _check_code(user_id, secret, body.code, request)
    await login_security.save_two_factor_state(prisma, user_id, login_security.enabled_state(secret))
    return {"enabled": True}


@router.post("/xct/2fa/disable", tags=_TAGS)
async def two_factor_disable(
    body: TwoFactorCodeRequest, request: Request, auth: UserAPIKeyAuth = Depends(user_api_key_auth)
) -> dict:
    user_id = _caller_user_id(auth)
    prisma = _prisma()
    row = await login_security.get_user_row(prisma, user_id)
    secret = login_security.enabled_secret_for_user(row) if row is not None else None
    if not secret:
        raise ProxyException(
            message="Two-factor authentication is not enabled",
            type=ProxyErrorTypes.bad_request_error,
            param="enabled",
            code=400,
        )
    await _check_code(user_id, secret, body.code, request)
    await login_security.save_two_factor_state(prisma, user_id, None)
    return {"enabled": False}


@router.post("/xct/2fa/admin/reset", tags=_TAGS)
async def two_factor_admin_reset(
    body: TwoFactorResetRequest, auth: UserAPIKeyAuth = Depends(user_api_key_auth)
) -> dict:
    if auth.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise ProxyException(
            message="Only a proxy admin can reset two-factor authentication",
            type=ProxyErrorTypes.auth_error,
            param="user_role",
            code=403,
        )
    await login_security.save_two_factor_state(_prisma(), body.user_id, None)
    return {"user_id": body.user_id, "enabled": False}
