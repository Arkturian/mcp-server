"""#5095: Eine Kundeninstanz pflegt ihre Firmendaten über das business-MCP.

- tenant_get und tenant_update rufen /api/v1/tenants/me der eigenen business-api, mit dem
  Schlüssel des eigenen Mandanten (#5046).
- tenant_update ändert auch die Bankverbindung auf allen Rechnungen. Darum öffnet es nur das
  ausdrückliche Recht mcp:business:tenant_update, kein Platzhalter (NUR_AUSDRUECKLICH, #4188).
Gateway gegen die echte JWTAuthMiddleware mit gefälschtem JWT, Werkzeuge ohne business-api.
"""
import asyncio
import json
import os

import httpx
import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

import auth  # noqa: E402
from pruef_helfer import claims_fest  # noqa: E402
from rollensperre import GESPERRT, code  # noqa: E402
import server  # noqa: E402


# ── Werkzeuge ───────────────────────────────────────────────────────────────

@pytest.fixture
def anfragen(monkeypatch):
    gesehen = []

    async def _fetch(method, url, **kw):
        gesehen.append({"method": method, "url": url, **kw})
        return {"id": 1}
    monkeypatch.setattr(server, "_fetch_json", _fetch)
    monkeypatch.setattr(server, "BUSINESS_API_BASE", "https://business.test")
    monkeypatch.setattr(server, "BUSINESS_API_KEYS", {"kunde": "KEY-KUNDE"}, raising=False)
    monkeypatch.setattr(auth, "current_caller_home_tenant", lambda: "kunde")
    monkeypatch.setattr(auth, "current_caller_verified_agent", lambda: None)
    return gesehen


def test_werkzeuge_sind_registriert():
    namen = {t.name for t in asyncio.run(server.business_mcp.list_tools())}
    assert {"tenant_get", "tenant_update"} <= namen


def test_tenant_get_liest_den_eigenen_mandanten(anfragen):
    asyncio.run(server.business_mcp.call_tool("tenant_get", {}))
    assert anfragen[0]["method"] == "GET"
    assert anfragen[0]["url"] == "https://business.test/api/v1/tenants/me"
    assert anfragen[0]["headers"]["X-API-Key"] == "KEY-KUNDE"


def test_tenant_update_schickt_nur_die_genannten_felder(anfragen):
    asyncio.run(server.business_mcp.call_tool("tenant_update", {
        "firmenbuch_nummer": "123456a", "firmenbuch_gericht": "Landesgericht Testort",
        "next_invoice_number": 450, "is_kleinunternehmer": False}))
    a = anfragen[0]
    assert a["method"] == "PATCH" and a["url"] == "https://business.test/api/v1/tenants/me"
    assert a["json_body"] == {"firmenbuch_nummer": "123456a", "firmenbuch_gericht": "Landesgericht Testort",
                              "next_invoice_number": 450, "is_kleinunternehmer": False}
    assert a["headers"]["X-API-Key"] == "KEY-KUNDE"


def test_tenant_update_ohne_feld_ruft_nichts(anfragen):
    with pytest.raises(Exception, match="kein Feld"):
        asyncio.run(server.business_mcp.call_tool("tenant_update", {}))
    assert anfragen == []


# ── Gateway: Ändern nur mit ausdrücklichem Recht ─────────────────────────────

def _app():
    async def ok(request):
        return JSONResponse({"ok": 1})
    app = Starlette(routes=[Route("/{srv}/", ok, methods=["POST"])])
    app.add_middleware(auth.JWTAuthMiddleware)
    return app


def _call(werkzeug, srv="business"):
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": werkzeug, "arguments": {}}}

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=_app()), base_url="http://gw") as c:
            return await c.post(f"/{srv}/", content=json.dumps(body),
                                headers={"Content-Type": "application/json", "Authorization": "Bearer t"})
    return code(asyncio.run(go()))


@pytest.fixture
def rechte(monkeypatch):
    # Bewusst NICHT NUR_AUSDRUECKLICH_WERKZEUGE setzen: geprüft wird die Vorgabe im Code.
    monkeypatch.setattr(auth, "EXPLICIT_ONLY_SERVERS", set())
    monkeypatch.setattr(auth, "OFFENE_SERVER", set())

    def setze(perms):
        monkeypatch.setattr(auth, "_pruefen", claims_fest(lambda token: {
            "type": "agent", "agent_name": "Buchhalter", "role": "customer-agent",
            "tenant": "kunde", "permissions": perms}))
    return setze


@pytest.mark.parametrize("perms", [["mcp:business:*"], ["mcp:*"], ["*"], ["mcp:*:*"]])
def test_platzhalter_oeffnet_tenant_update_nicht(rechte, perms):
    rechte(perms)
    assert _call("tenant_update") == GESPERRT
    assert _call("tenant_get") == 200, "Lesen bleibt mit dem Platzhalter offen"
    assert _call("clients_list") == 200, "die übrigen business-Werkzeuge bleiben wie bisher"


@pytest.mark.parametrize("perms", [["mcp:business:*", "mcp:business:tenant_update"],
                                   ["mcp:business:tenant_update"]])
def test_ausdrueckliches_recht_oeffnet_tenant_update(rechte, perms):
    rechte(perms)
    assert _call("tenant_update") == 200


def test_ohne_business_recht_kein_lesen(rechte):
    rechte(["mcp:content:*"])
    assert _call("tenant_get") == 403
    assert _call("tenant_update") in (403, GESPERRT)


def test_vorgabe_behaelt_session_rename():
    paare = {tuple(t.split(":", 1)) for t in auth._NUR_AUSDRUECKLICH_VORGABE.split(",")}
    assert {("cloud", "session_rename"), ("business", "tenant_update")} <= paare
