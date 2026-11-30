"""Tests for the Xcity login hardening: lockout, TOTP 2FA and code replay protection."""

import json
import os
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from litellm.constants import LITELLM_PROXY_ADMIN_NAME
from litellm.proxy._types import LiteLLM_UserTable, LitellmUserRoles, ProxyException, hash_token
from litellm.proxy.auth import login_security
from litellm.proxy.auth.login_utils import authenticate_user

ENV = {
    "DATABASE_URL": "postgresql://test:test@localhost/test",
    "UI_USERNAME": "admin",
    "UI_PASSWORD": "admin-password",
    "XCT_LOGIN_MAX_FAILURES_PER_ACCOUNT": "3",
    "XCT_LOGIN_MAX_FAILURES_PER_IP": "5",
}


@pytest.fixture(autouse=True)
def _clean_store():
    login_security._memory_store.clear()
    with patch.object(login_security, "_redis", return_value=None):
        yield
    login_security._memory_store.clear()


def _prisma(user_row=None, unique_row=None):
    prisma = MagicMock()
    prisma.db.litellm_usertable.find_first = AsyncMock(return_value=user_row)
    prisma.db.litellm_usertable.find_unique = AsyncMock(return_value=unique_row)
    prisma.db.litellm_usertable.update = AsyncMock(return_value=None)
    return prisma


def _patches():
    return (
        patch(
            "litellm.proxy.auth.login_utils.generate_key_helper_fn",
            new_callable=AsyncMock,
            return_value={"token": "sk-ui", "user_id": LITELLM_PROXY_ADMIN_NAME},
        ),
        patch("litellm.proxy.auth.login_utils.user_update", new_callable=AsyncMock, return_value=None),
        patch("litellm.proxy.auth.login_utils.get_secret_bool", return_value=False),
    )


async def _admin_login(password, totp=None, ip="1.1.1.1", prisma=None):
    p1, p2, p3 = _patches()
    with p1, p2, p3:
        return await authenticate_user(
            username="admin",
            password=password,
            master_key="sk-master",
            prisma_client=prisma or _prisma(),
            totp_code=totp,
            client_ip=ip,
        )


# ----------------------------------------------------------------- totp primitives


def test_totp_matches_rfc6238_vector():
    # RFC 6238 SHA1 test secret "12345678901234567890", T=59 -> 94287082 (8 digits) -> 287082 (6 digits)
    import base64

    secret = base64.b32encode(b"12345678901234567890").decode()
    assert login_security.totp_code(secret, 59 // 30) == "287082"


def test_match_totp_step_accepts_drift_and_rejects_garbage():
    secret = login_security.generate_totp_secret()
    now = time.time()
    step = login_security.current_step(now)
    assert login_security.match_totp_step(secret, login_security.totp_code(secret, step - 1), now) == step - 1
    assert login_security.match_totp_step(secret, login_security.totp_code(secret, step - 3), now) is None
    assert login_security.match_totp_step(secret, "abcdef", now) is None
    assert login_security.match_totp_step(secret, "", now) is None


@pytest.mark.asyncio
async def test_totp_code_cannot_be_replayed():
    secret = login_security.generate_totp_secret()
    code = login_security.totp_code(secret, login_security.current_step())
    assert await login_security.verify_totp_once("u1", secret, code) is True
    assert await login_security.verify_totp_once("u1", secret, code) is False
    # an older code is also refused once a newer one was used
    older = login_security.totp_code(secret, login_security.current_step() - 1)
    assert await login_security.verify_totp_once("u1", secret, older) is False


# ----------------------------------------------------------------- lockout


@pytest.mark.asyncio
async def test_account_locks_after_repeated_failures_even_with_right_password():
    with patch.dict(os.environ, ENV):
        for _ in range(3):
            with pytest.raises(ProxyException) as e:
                await _admin_login("wrong")
            assert e.value.code == "401"
        with pytest.raises(ProxyException) as e:
            await _admin_login("admin-password")
        assert e.value.code == "429"
        assert e.value.param == "login_locked"


@pytest.mark.asyncio
async def test_ip_locks_across_accounts():
    with patch.dict(os.environ, ENV):
        prisma = _prisma()
        for i in range(5):
            p1, p2, p3 = _patches()
            with p1, p2, p3, pytest.raises(ProxyException):
                await authenticate_user(
                    username=f"user{i}@x.com",
                    password="nope",
                    master_key="sk-master",
                    prisma_client=prisma,
                    client_ip="9.9.9.9",
                )
        with pytest.raises(ProxyException) as e:
            await _admin_login("admin-password", ip="9.9.9.9")
        assert e.value.code == "429"
        # another IP is not affected
        result = await _admin_login("admin-password", ip="8.8.8.8")
        assert result.key == "sk-ui"


@pytest.mark.asyncio
async def test_success_resets_account_failures():
    with patch.dict(os.environ, ENV):
        for _ in range(2):
            with pytest.raises(ProxyException):
                await _admin_login("wrong")
        await _admin_login("admin-password")
        for _ in range(2):
            with pytest.raises(ProxyException):
                await _admin_login("wrong")
        assert (await _admin_login("admin-password")).key == "sk-ui"


@pytest.mark.asyncio
async def test_error_message_does_not_reveal_username():
    user = LiteLLM_UserTable(
        user_id="u-1", user_email="a@b.com", password=hash_token("right"), user_role=LitellmUserRoles.INTERNAL_USER
    )
    with patch.dict(os.environ, ENV):
        with pytest.raises(ProxyException) as e:
            await authenticate_user(
                username="a@b.com", password="bad", master_key="sk-master", prisma_client=_prisma(user)
            )
        assert "a@b.com" not in e.value.message


# ----------------------------------------------------------------- 2FA on login


@pytest.mark.asyncio
async def test_env_admin_totp_required_and_single_use():
    secret = login_security.generate_totp_secret()
    with patch.dict(os.environ, {**ENV, "UI_TOTP_SECRET": secret}):
        with pytest.raises(ProxyException) as e:
            await _admin_login("admin-password")
        assert e.value.param == "totp_required"
        with pytest.raises(ProxyException) as e:
            await _admin_login("admin-password", totp="000000")
        assert e.value.param == "totp_invalid"
        code = login_security.totp_code(secret, login_security.current_step())
        assert (await _admin_login("admin-password", totp=code)).key == "sk-ui"
        with pytest.raises(ProxyException) as e:
            await _admin_login("admin-password", totp=code)
        assert e.value.param == "totp_invalid"


@pytest.mark.asyncio
async def test_missing_totp_does_not_count_as_failure_but_wrong_totp_does():
    secret = login_security.generate_totp_secret()
    with patch.dict(os.environ, {**ENV, "UI_TOTP_SECRET": secret}):
        for _ in range(5):
            with pytest.raises(ProxyException) as e:
                await _admin_login("admin-password")
            assert e.value.param == "totp_required"
        for _ in range(3):
            with pytest.raises(ProxyException):
                await _admin_login("admin-password", totp="123456")
        with pytest.raises(ProxyException) as e:
            await _admin_login("admin-password")
        assert e.value.code == "429"


@pytest.mark.asyncio
async def test_db_user_with_enrolled_totp():
    secret = login_security.generate_totp_secret()
    with patch("litellm.proxy.common_utils.encrypt_decrypt_utils._get_salt_key", return_value="test-salt-key-value"):
        metadata = {login_security.TWO_FACTOR_METADATA_KEY: login_security.enabled_state(secret)}
        user = LiteLLM_UserTable(
            user_id="u-2",
            user_email="c@d.com",
            password=hash_token("right"),
            user_role=LitellmUserRoles.INTERNAL_USER,
            metadata=metadata,
        )
        with (
            patch.dict(os.environ, ENV),
            patch(
                "litellm.proxy.auth.login_utils.generate_key_helper_fn",
                new_callable=AsyncMock,
                return_value={"token": "sk-user", "user_id": "u-2"},
            ),
            patch("litellm.proxy.auth.login_utils._rehash_password_if_needed", new_callable=AsyncMock),
        ):
            with pytest.raises(ProxyException) as e:
                await authenticate_user(
                    username="c@d.com", password="right", master_key="sk-master", prisma_client=_prisma(user)
                )
            assert e.value.param == "totp_required"
            code = login_security.totp_code(secret, login_security.current_step())
            result = await authenticate_user(
                username="c@d.com",
                password="right",
                master_key="sk-master",
                prisma_client=_prisma(user),
                totp_code=code,
            )
            assert result.key == "sk-user"


@pytest.mark.asyncio
async def test_save_two_factor_state_merges_metadata():
    user = LiteLLM_UserTable(user_id="u-3", metadata={"keep": 1})
    prisma = _prisma(unique_row=user)
    await login_security.save_two_factor_state(prisma, "u-3", {"enabled": True, "secret": "x"})
    data = prisma.db.litellm_usertable.update.call_args.kwargs["data"]
    saved = json.loads(data["metadata"])
    assert saved["keep"] == 1
    assert saved[login_security.TWO_FACTOR_METADATA_KEY]["enabled"] is True


def test_client_ip_uses_rightmost_forwarded_for():
    req = MagicMock()
    req.headers = {"x-forwarded-for": "6.6.6.6, 203.0.113.9"}
    assert login_security.get_client_ip(req) == "203.0.113.9"
    with patch.dict(os.environ, {"XCT_CLIENT_IP_HEADER": "cf-connecting-ip"}):
        req.headers = {"cf-connecting-ip": "198.51.100.1", "x-forwarded-for": "1.2.3.4"}
        assert login_security.get_client_ip(req) == "198.51.100.1"
