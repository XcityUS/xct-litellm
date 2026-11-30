"""Tests for the Xcity 2FA self-enrollment endpoints."""

from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from litellm.proxy._types import LiteLLM_UserTable, LitellmUserRoles, ProxyException, UserAPIKeyAuth
from litellm.proxy.auth import login_security
from litellm.proxy.auth.two_factor_endpoints import router
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth


class _Rows:
    def __init__(self, row):
        self.row = row

    async def find_unique(self, where):
        return self.row

    async def update(self, where, data):
        import json

        self.row = LiteLLM_UserTable(**{**self.row.model_dump(), "metadata": json.loads(data["metadata"])})


@pytest.fixture
def setup():
    login_security._memory_store.clear()
    rows = _Rows(LiteLLM_UserTable(user_id="u-1", user_email="a@b.com", metadata={}))
    prisma = MagicMock()
    prisma.db.litellm_usertable = rows
    app = FastAPI()

    @app.exception_handler(ProxyException)
    async def _h(request, exc):  # noqa: ANN001
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=int(exc.code), content={"error": exc.message})

    app.include_router(router)
    auth = {"obj": UserAPIKeyAuth(user_id="u-1", team_id="litellm-dashboard", user_role=LitellmUserRoles.INTERNAL_USER)}
    app.dependency_overrides[user_api_key_auth] = lambda: auth["obj"]
    with (
        patch("litellm.proxy.proxy_server.prisma_client", prisma),
        patch.object(login_security, "_redis", return_value=None),
        patch("litellm.proxy.common_utils.encrypt_decrypt_utils._get_salt_key", return_value="test-salt-key-value"),
    ):
        yield TestClient(app), rows, auth
    login_security._memory_store.clear()


def _code(secret, offset=0):
    return login_security.totp_code(secret, login_security.current_step() + offset)


def test_full_enrollment_flow(setup):
    client, rows, _ = setup
    assert client.get("/xct/2fa/status").json()["enabled"] is False
    secret = client.post("/xct/2fa/setup").json()["secret"]
    assert client.get("/xct/2fa/status").json()["pending"] is True
    assert client.post("/xct/2fa/enable", json={"code": "000000"}).status_code == 400
    assert client.post("/xct/2fa/enable", json={"code": _code(secret)}).json() == {"enabled": True}
    assert client.get("/xct/2fa/status").json()["enabled"] is True
    assert login_security.enabled_secret_for_user(rows.row) == secret
    # setting up again while enabled is refused
    assert client.post("/xct/2fa/setup").status_code == 400
    # the code used to enable cannot be replayed to disable
    assert client.post("/xct/2fa/disable", json={"code": _code(secret)}).status_code == 400
    assert client.post("/xct/2fa/disable", json={"code": _code(secret, 1)}).json() == {"enabled": False}
    assert client.get("/xct/2fa/status").json()["enabled"] is False


def test_plain_api_key_cannot_change_2fa(setup):
    client, _, auth = setup
    auth["obj"] = UserAPIKeyAuth(user_id="u-1", team_id="some-team", user_role=LitellmUserRoles.INTERNAL_USER)
    assert client.post("/xct/2fa/setup").status_code == 403


def test_only_admin_can_reset(setup):
    client, _, auth = setup
    assert client.post("/xct/2fa/admin/reset", json={"user_id": "u-1"}).status_code == 403
    auth["obj"] = UserAPIKeyAuth(user_id="default_user_id", user_role=LitellmUserRoles.PROXY_ADMIN)
    assert client.post("/xct/2fa/admin/reset", json={"user_id": "u-1"}).json()["enabled"] is False
