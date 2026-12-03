"""#4969: uploads of a person through the gateway (login, OAuth connector
such as ChatGPT) belong to that person.

The gateway sends the e-mail of the verified human token as X-Caller-Person;
storage-api binds the upload to cloud-user:<n> of an existing principal.
share_with works for a person too (agents of the person's tenants), reading
stays restricted. Agents are unchanged.
"""
import asyncio
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

PERSON = "alex@example.org"


@pytest.fixture
def als_person():
    import auth
    toks = (auth._current_person.set(PERSON), auth._current_agent_name.set("2"),
            auth._current_is_agent.set(False), auth._current_jwt.set("jwt-of-person"),
            auth._current_tenants.set(("arkturian",)), auth._current_is_superadmin.set(False))
    yield
    auth._current_person.reset(toks[0]); auth._current_agent_name.reset(toks[1])
    auth._current_is_agent.reset(toks[2]); auth._current_jwt.reset(toks[3])
    auth._current_tenants.reset(toks[4]); auth._current_is_superadmin.reset(toks[5])


@pytest.fixture
def als_agent():
    import auth
    toks = (auth._current_person.set(""), auth._current_agent_name.set("Cloud"), auth._current_is_agent.set(True))
    yield
    auth._current_person.reset(toks[0]); auth._current_agent_name.reset(toks[1]); auth._current_is_agent.reset(toks[2])


def _calls(monkeypatch):
    import server
    calls = []

    async def _f(method, url, **kw):
        calls.append((url, kw))
        return {"ok": True}
    monkeypatch.setattr(server, "_fetch_json", _f)
    return calls


@pytest.mark.parametrize("claims,erwartet", [
    ({"type": "user", "email": "Alex@Example.org"}, "alex@example.org"),
    ({"type": "oauth_access", "email": "alex@example.org"}, "alex@example.org"),
    ({"type": "delegated", "email": "alex@example.org"}, "alex@example.org"),
    ({"type": "agent", "agent_name": "Cloud", "email": "alex@example.org"}, ""),
    ({"type": "service", "email": "svc@example.org"}, ""),
    ({"email": "alex@example.org"}, ""),
    ({"type": "user", "email": "kein-at"}, ""),
    ({"type": "user", "email": "a@b,c@d"}, ""),
])
def test_person_nur_aus_menschen_token(claims, erwartet):
    import auth
    assert auth.person_aus_claims(claims) == erwartet


def test_person_kopf_geht_mit_und_ist_nicht_faelschbar(als_person):
    import server
    h = server._storage_headers({"X-Caller-Person": "fremd@example.org", "x-caller-person": "x@y.z"})
    assert h["X-Caller-Person"] == PERSON
    assert [k for k in h if k.lower() == "x-caller-person"] == ["X-Caller-Person"]
    assert h["X-Grant-Scope-Restrict"] == server.STORAGE_RESTRICT_OHNE_SCOPE  # Lesen bleibt eng


def test_agent_schickt_keinen_person_kopf(als_agent):
    import server
    h = server._storage_headers({"X-Caller-Person": "fremd@example.org"})
    assert "X-Caller-Person" not in h and "x-caller-person" not in {k.lower() for k in h}


def test_person_upload_mit_share_with_bindet_den_agenten(monkeypatch, als_person):
    import server
    calls = _calls(monkeypatch)

    async def _scopes(sw):
        return ["cloud-session:CloudV2"] if sw else []
    monkeypatch.setattr(server, "_share_with_scopes", _scopes)
    asyncio.run(server.storage_assets_upload_ticket(filename="a.zip", share_with=["CloudV2"]))
    asyncio.run(server.storage_assets_fetch(url="https://x/y.zip", share_with=["CloudV2"]))
    asyncio.run(server.storage_assets_upload_ticket(filename="b.zip"))
    assert calls[0][1]["params"]["grant_scope"] == "cloud-session:CloudV2"
    assert calls[1][1]["json_body"]["grant_scope"] == "cloud-session:CloudV2"
    assert "grant_scope" not in calls[2][1]["params"]  # den eigenen setzt storage-api
    assert all(c[1]["headers"]["X-Caller-Person"] == PERSON for c in calls)


def _fake_auth(monkeypatch, agenten):
    import server
    from urllib.parse import unquote

    class _R:
        def __init__(self, row):
            self.row, self.status_code = row, (200 if row else 404)

        def raise_for_status(self):
            pass

        def json(self):
            return self.row

    class _Client:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, headers=None):
            assert headers == {"Authorization": "Bearer jwt-of-person"}
            return _R(agenten.get(unquote(url.rsplit("/", 1)[1])))

    monkeypatch.setattr(server.httpx, "AsyncClient", _Client)
    monkeypatch.setattr(server, "AUTH_API_BASE", "http://127.0.0.1:8010")


def test_person_teilt_nur_mit_agenten_eigener_mandanten(monkeypatch, als_person):
    import server
    _fake_auth(monkeypatch, {
        "CloudV2": {"name": "CloudV2", "tenant_id": "arkturian", "is_active": True},
        "Kunde": {"name": "Kunde", "tenant_id": "ele", "is_active": True},
    })
    assert asyncio.run(server._share_with_scopes(["CloudV2"])) == ["cloud-session:CloudV2"]
    with pytest.raises(ValueError, match="share_with_foreign_tenant: Kunde"):
        asyncio.run(server._share_with_scopes(["Kunde"]))
    with pytest.raises(ValueError, match="share_with_unknown_agent: Niemand"):
        asyncio.run(server._share_with_scopes(["Niemand"]))


def test_ohne_person_und_ohne_agent_kein_teilen():
    import server
    with pytest.raises(ValueError, match="share_with_requires_agent"):
        asyncio.run(server._share_with_scopes(["CloudV2"]))
