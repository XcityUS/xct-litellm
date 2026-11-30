"""
Xcity TokenHub login hardening.

Two protections for the Admin UI username/password login (``/login``, ``/v2/login``,
``/v3/login``):

1. Brute-force / credential-replay lockout. Failed attempts are counted per account
   and per client IP inside a sliding window. Once a limit is hit, every login for
   that account (or from that IP) is refused with HTTP 429 until the lockout expires,
   even when the password is right, so a replayed or guessed password cannot get in.

2. TOTP two-factor authentication (RFC 6238, compatible with Google Authenticator,
   1Password, Authy, ...). A user who enrolled must send a 6-digit code with the
   password. Each code is accepted once: a code that was already used (or an older
   one) is rejected, so an intercepted code cannot be replayed.

Counters and used-code markers live in Redis when the proxy has one, otherwise in
process memory.

Environment variables (all optional):
    XCT_LOGIN_MAX_FAILURES_PER_ACCOUNT   default 5
    XCT_LOGIN_MAX_FAILURES_PER_IP        default 20
    XCT_LOGIN_FAILURE_WINDOW_SECONDS     default 900
    XCT_LOGIN_LOCKOUT_SECONDS            default 900
    XCT_CLIENT_IP_HEADER                 header holding the real client IP (e.g. cf-connecting-ip)
    UI_TOTP_SECRET                       base32 TOTP secret for the UI_USERNAME admin login
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import os
import secrets
import struct
import time
from datetime import datetime, timezone
from typing import Any, Final
from urllib.parse import quote

from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import ProxyErrorTypes, ProxyException

TOTP_PERIOD_SECONDS: Final = 30
TOTP_DIGITS: Final = 6
TOTP_ALLOWED_DRIFT_STEPS: Final = 1
TOTP_ISSUER: Final = "Xcity TokenHub"
TWO_FACTOR_METADATA_KEY: Final = "xct_2fa"

TOTP_REQUIRED_MESSAGE: Final = "Two-factor authentication code required"
GENERIC_INVALID_MESSAGE: Final = "Invalid credentials used to access UI."
INVALID_TOTP_MESSAGE: Final = "Invalid or already used two-factor authentication code"

_KEY_PREFIX: Final = "xct:login"


def _env_int(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
        return value if value > 0 else default
    except ValueError:
        return default


def max_failures_per_account() -> int:
    return _env_int("XCT_LOGIN_MAX_FAILURES_PER_ACCOUNT", 5)


def max_failures_per_ip() -> int:
    return _env_int("XCT_LOGIN_MAX_FAILURES_PER_IP", 20)


def failure_window_seconds() -> int:
    return _env_int("XCT_LOGIN_FAILURE_WINDOW_SECONDS", 900)


def lockout_seconds() -> int:
    return _env_int("XCT_LOGIN_LOCKOUT_SECONDS", 900)


# --------------------------------------------------------------------------- store


class _MemoryStore:
    """Tiny TTL store used when no Redis is configured."""

    def __init__(self) -> None:
        self._data: dict[str, tuple[Any, float]] = {}
        self._lock = asyncio.Lock()

    def _purge(self, now: float) -> None:
        if len(self._data) < 10_000:
            return
        for k in [k for k, (_, exp) in self._data.items() if exp <= now]:
            self._data.pop(k, None)

    async def incr(self, key: str, ttl: int) -> int:
        async with self._lock:
            now = time.time()
            self._purge(now)
            value, exp = self._data.get(key, (0, 0.0))
            if exp <= now:
                value, exp = 0, now + ttl
            value = int(value) + 1
            self._data[key] = (value, exp)
            return value

    async def get(self, key: str) -> Any:
        value, exp = self._data.get(key, (None, 0.0))
        if exp <= time.time():
            self._data.pop(key, None)
            return None
        return value

    async def set(self, key: str, value: Any, ttl: int) -> None:
        async with self._lock:
            self._data[key] = (value, time.time() + ttl)

    async def delete(self, key: str) -> None:
        self._data.pop(key, None)

    def clear(self) -> None:
        self._data.clear()


_memory_store: Final = _MemoryStore()


def _redis() -> Any:
    try:
        from litellm.proxy.proxy_server import redis_usage_cache

        return redis_usage_cache
    except Exception:  # noqa: BLE001
        return None


async def _incr(key: str, ttl: int) -> int:
    redis = _redis()
    if redis is not None:
        try:
            return int(await redis.async_increment(key=key, value=1, ttl=ttl))
        except Exception as e:  # noqa: BLE001
            verbose_proxy_logger.warning("login_security: redis incr failed, using memory: %s", e)
    return await _memory_store.incr(key, ttl)


async def _get(key: str) -> Any:
    redis = _redis()
    if redis is not None:
        try:
            return await redis.async_get_cache(key=key)
        except Exception as e:  # noqa: BLE001
            verbose_proxy_logger.warning("login_security: redis get failed, using memory: %s", e)
    return await _memory_store.get(key)


async def _set(key: str, value: Any, ttl: int) -> None:
    redis = _redis()
    if redis is not None:
        try:
            await redis.async_set_cache(key=key, value=value, ttl=ttl)
            return
        except Exception as e:  # noqa: BLE001
            verbose_proxy_logger.warning("login_security: redis set failed, using memory: %s", e)
    await _memory_store.set(key, value, ttl)


async def _delete(key: str) -> None:
    redis = _redis()
    if redis is not None:
        try:
            await redis.async_delete_cache(key=key)
        except Exception as e:  # noqa: BLE001
            verbose_proxy_logger.warning("login_security: redis delete failed: %s", e)
    await _memory_store.delete(key)


# --------------------------------------------------------------------------- client ip


def get_client_ip(request: Any) -> str:
    """Best-effort client IP.

    ``XCT_CLIENT_IP_HEADER`` names a header set by a trusted edge (for example
    ``cf-connecting-ip``). Otherwise the right-most ``X-Forwarded-For`` entry is used,
    which is the one appended by the platform edge and cannot be forged by the client.
    """
    try:
        headers = request.headers
        configured = os.getenv("XCT_CLIENT_IP_HEADER")
        if configured:
            value = headers.get(configured)
            if value:
                return value.split(",")[0].strip()
        forwarded = headers.get("x-forwarded-for")
        if forwarded:
            parts = [p.strip() for p in forwarded.split(",") if p.strip()]
            if parts:
                return parts[-1]
        if request.client is not None and request.client.host:
            return str(request.client.host)
    except Exception:  # noqa: BLE001
        pass
    return "unknown"


# --------------------------------------------------------------------------- lockout


def _account_id(username: str) -> str:
    return hashlib.sha256(username.strip().lower().encode("utf-8")).hexdigest()[:32]


def _keys(username: str, client_ip: str | None) -> dict[str, str]:
    acct = _account_id(username)
    keys = {
        "acct_fail": f"{_KEY_PREFIX}:fail:acct:{acct}",
        "acct_lock": f"{_KEY_PREFIX}:lock:acct:{acct}",
    }
    if client_ip:
        ip = hashlib.sha256(client_ip.encode("utf-8")).hexdigest()[:32]
        keys["ip_fail"] = f"{_KEY_PREFIX}:fail:ip:{ip}"
        keys["ip_lock"] = f"{_KEY_PREFIX}:lock:ip:{ip}"
    return keys


def _locked_exception(until_ts: float) -> ProxyException:
    minutes = max(1, int((until_ts - time.time() + 59) // 60))
    return ProxyException(
        message=f"Too many failed login attempts. Try again in {minutes} minute(s).",
        type=ProxyErrorTypes.auth_error,
        param="login_locked",
        code=429,
    )


async def ensure_not_locked(username: str, client_ip: str | None) -> None:
    keys = _keys(username, client_ip)
    for lock_key in (keys["acct_lock"], keys.get("ip_lock")):
        if lock_key is None:
            continue
        until = await _get(lock_key)
        if until is not None:
            try:
                until_ts = float(until)
            except (TypeError, ValueError):
                until_ts = time.time() + lockout_seconds()
            if until_ts > time.time():
                raise _locked_exception(until_ts)


async def record_failure(username: str, client_ip: str | None, reason: str) -> None:
    keys = _keys(username, client_ip)
    window = failure_window_seconds()
    lock_for = lockout_seconds()
    acct_failures = await _incr(keys["acct_fail"], window)
    ip_failures = await _incr(keys["ip_fail"], window) if "ip_fail" in keys else 0
    verbose_proxy_logger.warning(
        "xct.login_failure reason=%s account=%s ip=%s account_failures=%s ip_failures=%s",
        reason,
        _account_id(username),
        client_ip,
        acct_failures,
        ip_failures,
    )
    until = time.time() + lock_for
    if acct_failures >= max_failures_per_account():
        await _set(keys["acct_lock"], until, lock_for)
        await _delete(keys["acct_fail"])
        verbose_proxy_logger.warning("xct.login_lockout scope=account account=%s", _account_id(username))
    if "ip_lock" in keys and ip_failures >= max_failures_per_ip():
        await _set(keys["ip_lock"], until, lock_for)
        await _delete(keys["ip_fail"])
        verbose_proxy_logger.warning("xct.login_lockout scope=ip ip=%s", client_ip)


async def record_success(username: str, client_ip: str | None) -> None:
    keys = _keys(username, client_ip)
    await _delete(keys["acct_fail"])
    verbose_proxy_logger.info("xct.login_success account=%s ip=%s", _account_id(username), client_ip)


# --------------------------------------------------------------------------- totp


def generate_totp_secret() -> str:
    return base64.b32encode(secrets.token_bytes(20)).decode("ascii").rstrip("=")


def _b32decode(secret: str) -> bytes:
    cleaned = secret.strip().replace(" ", "").upper()
    cleaned += "=" * (-len(cleaned) % 8)
    return base64.b32decode(cleaned)


def totp_code(secret: str, step: int) -> str:
    digest = hmac.new(_b32decode(secret), struct.pack(">Q", step), hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    binary = struct.unpack(">I", digest[offset : offset + 4])[0] & 0x7FFFFFFF
    return str(binary % (10**TOTP_DIGITS)).zfill(TOTP_DIGITS)


def current_step(now: float | None = None) -> int:
    return int((time.time() if now is None else now) // TOTP_PERIOD_SECONDS)


def match_totp_step(secret: str, code: str, now: float | None = None) -> int | None:
    """Return the matching time step for ``code`` within the allowed drift, else None."""
    code = (code or "").strip().replace(" ", "")
    if len(code) != TOTP_DIGITS or not code.isdigit():
        return None
    base = current_step(now)
    for drift in range(-TOTP_ALLOWED_DRIFT_STEPS, TOTP_ALLOWED_DRIFT_STEPS + 1):
        step = base + drift
        if hmac.compare_digest(totp_code(secret, step), code):
            return step
    return None


async def verify_totp_once(subject: str, secret: str, code: str) -> bool:
    """Verify a TOTP code and burn it, so the same (or an older) code is never accepted again."""
    step = match_totp_step(secret, code)
    if step is None:
        return False
    last_key = f"{_KEY_PREFIX}:totp_last:{hashlib.sha256(subject.encode()).hexdigest()[:32]}"
    last = await _get(last_key)
    try:
        if last is not None and step <= int(last):
            return False
    except (TypeError, ValueError):
        pass
    ttl = TOTP_PERIOD_SECONDS * (2 * TOTP_ALLOWED_DRIFT_STEPS + 4)
    await _set(last_key, step, ttl)
    return True


def otpauth_uri(secret: str, account_name: str) -> str:
    label = quote(f"{TOTP_ISSUER}:{account_name}")
    return f"otpauth://totp/{label}?secret={secret}&issuer={quote(TOTP_ISSUER)}&digits={TOTP_DIGITS}&period={TOTP_PERIOD_SECONDS}"


# --------------------------------------------------------------------------- storage


def _encrypt(value: str) -> str:
    from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper

    return encrypt_value_helper(value)


def _decrypt(value: str) -> str | None:
    from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_value_helper

    return decrypt_value_helper(value, key=TWO_FACTOR_METADATA_KEY, exception_type="debug")


def _metadata_of(user_row: Any) -> dict:
    metadata = getattr(user_row, "metadata", None)
    if isinstance(metadata, str):
        import json

        try:
            metadata = json.loads(metadata)
        except ValueError:
            metadata = {}
    return dict(metadata) if isinstance(metadata, dict) else {}


def two_factor_state(user_row: Any) -> dict:
    state = _metadata_of(user_row).get(TWO_FACTOR_METADATA_KEY)
    return dict(state) if isinstance(state, dict) else {}


def enabled_secret_for_user(user_row: Any) -> str | None:
    state = two_factor_state(user_row)
    if state.get("enabled") is not True or not state.get("secret"):
        return None
    secret = _decrypt(str(state["secret"]))
    if not secret:
        # Fail closed: 2FA is on but the secret cannot be read (e.g. salt key changed).
        raise ProxyException(
            message="Two-factor authentication is enabled but its secret cannot be read. Ask an admin to reset it.",
            type=ProxyErrorTypes.auth_error,
            param="totp_unreadable",
            code=500,
        )
    return secret


def env_admin_totp_secret() -> str | None:
    secret = os.getenv("UI_TOTP_SECRET")
    return secret.strip() if secret and secret.strip() else None


async def get_user_row(prisma_client: Any, user_id: str) -> Any:
    if prisma_client is None:
        return None
    import inspect

    from litellm.repositories.user_repository import UserRepository

    row = UserRepository(prisma_client).table.find_unique(where={"user_id": user_id})
    return await row if inspect.isawaitable(row) else row


async def save_two_factor_state(prisma_client: Any, user_id: str, state: dict | None) -> None:
    import json

    from litellm.repositories.user_repository import UserRepository

    row = await get_user_row(prisma_client, user_id)
    if row is None:
        raise ProxyException(
            message=f"User {user_id} not found",
            type=ProxyErrorTypes.not_found_error,
            param="user_id",
            code=404,
        )
    metadata = _metadata_of(row)
    if state is None:
        metadata.pop(TWO_FACTOR_METADATA_KEY, None)
    else:
        metadata[TWO_FACTOR_METADATA_KEY] = state
    await UserRepository(prisma_client).table.update(
        where={"user_id": user_id},
        data={"metadata": json.dumps(metadata)},
    )


def new_pending_state(existing: dict, secret: str) -> dict:
    state = dict(existing)
    state["pending_secret"] = _encrypt(secret)
    state["pending_created_at"] = datetime.now(timezone.utc).isoformat()
    return state


def pending_secret(state: dict) -> str | None:
    value = state.get("pending_secret")
    return _decrypt(str(value)) if value else None


def enabled_state(secret: str) -> dict:
    return {
        "enabled": True,
        "secret": _encrypt(secret),
        "enabled_at": datetime.now(timezone.utc).isoformat(),
    }


# --------------------------------------------------------------------------- login hook


async def enforce_second_factor(
    *,
    subject: str,
    secret: str | None,
    totp_code_value: str | None,
) -> None:
    """Raise unless ``totp_code_value`` is a fresh valid code for ``secret`` (no-op if no secret)."""
    if secret is None:
        return
    if not totp_code_value or not str(totp_code_value).strip():
        raise ProxyException(
            message=TOTP_REQUIRED_MESSAGE,
            type=ProxyErrorTypes.auth_error,
            param="totp_required",
            code=401,
        )
    if not await verify_totp_once(subject, secret, str(totp_code_value)):
        raise ProxyException(
            message=INVALID_TOTP_MESSAGE,
            type=ProxyErrorTypes.auth_error,
            param="totp_invalid",
            code=401,
        )
