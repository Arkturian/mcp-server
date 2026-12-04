"""#5096 (Befund Cloud-Operator 04.12.2026, CW2 S1): der oeffentliche Weg /svc/mcp/ einer Instanz.

nginx sperrt dort Anfragen ohne Bearer und die Pfade „/“ und /health. Ein erfundenes „Bearer x“ kam aber an der
Formpruefung vorbei, und das Gateway liess den Handshake (initialize, notifications/initialized, ping) ohne
Tokenpruefung durch: serverInfo und Instructions jeder gemounteten Instanz waren abrufbar, Servernamen ueber 200/404
durchprobierbar. nginx setzt auf diesem Weg fest `X-AgentOS-Weg: oeffentlich`. Mit dem Kopf braucht jetzt jede
Anfrage ausser OPTIONS ein gueltiges JWT, auch bei AUTH_REQUIRE_JWT=false. Ohne den Kopf bleibt alles wie bisher.

Am Middleware-Pfad wie test_anmeldung_2893 (httpx gegen eine Starlette-App mit JWTAuthMiddleware). Die Pruefung des
Tokens ist ersetzt: „gut“ ist gueltig, jedes andere wird abgewiesen wie ein falsch signiertes.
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

import agentos_jwt  # noqa: E402
import auth  # noqa: E402

WEG = {"X-AgentOS-Weg": "oeffentlich"}


def _rpc(method):
    return json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": {}})


def _app():
    async def ok(request):
        return JSONResponse({"ok": 1})
    app = Starlette(routes=[Route("/", ok, methods=["GET"]), Route("/health", ok, methods=["GET"]),
                            Route("/{srv}/", ok, methods=["GET", "POST", "OPTIONS"]),
                            Route("/.well-known/{x}", ok, methods=["GET"])])
    app.add_middleware(auth.JWTAuthMiddleware)
    return app


@pytest.fixture
def gw(monkeypatch):
    monkeypatch.setattr(auth, "AUTH_REQUIRE_JWT", True)
    stand = {"schluessel_da": True}

    async def pruefen(token):
        if not stand["schluessel_da"]:
            raise agentos_jwt.KeysUnavailable("auth-api nicht erreichbar")
        if token != "gut":
            raise agentos_jwt.TokenRejected("bad_signature")
        return {"type": "agent", "agent_name": "AlterLaptop", "permissions": ["mcp:cloud:*"]}
    monkeypatch.setattr(auth, "_pruefen", pruefen)

    def ruf(verb, pfad, body=None, token=None, weg=True):
        kopf = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        if token:
            kopf["Authorization"] = f"Bearer {token}"
        if weg:
            kopf.update(WEG)

        async def go():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=_app()), base_url="http://gw") as c:
                return await c.request(verb, pfad, content=body, headers=kopf)
        return asyncio.run(go()).status_code
    ruf.stand = stand
    return ruf


# ── Ueber den oeffentlichen Weg ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("methode", ["initialize", "notifications/initialized", "ping"])
def test_handshake_braucht_ein_gueltiges_token(gw, methode):
    assert gw("POST", "/cloud/", _rpc(methode)) == 403                 # ohne Token
    assert gw("POST", "/cloud/", _rpc(methode), token="x") == 401      # erfundenes Token
    assert gw("POST", "/cloud/", _rpc(methode), token="gut") == 200


@pytest.mark.parametrize("pfad", ["/", "/health", "/.well-known/mcp.json"])
def test_oeffentliche_pfade_sind_es_von_aussen_nicht(gw, pfad):
    assert gw("GET", pfad) == 405                                      # GET ohne Token, wie bisher 405
    assert gw("GET", pfad, token="x") == 401


def test_mit_gueltigem_token_gilt_die_rechtepruefung(gw):
    """Ueber den Weg sind /health und /.well-known/ keine Ausnahmen mehr: der erste Pfadteil gilt als Server, ohne
    Recht darauf 403. nginx laesst beide ohnehin nicht durch (Pfadsperre bzw. 404); „/“ nennt keinen Server."""
    assert gw("GET", "/", token="gut") == 200
    assert gw("GET", "/health", token="gut") == 403
    assert gw("GET", "/.well-known/mcp.json", token="gut") == 403


def test_options_bleibt_offen(gw):
    assert gw("OPTIONS", "/cloud/") == 200


def test_streng_auch_ohne_auth_require_jwt(gw, monkeypatch):
    """Ein altes Gateway mit AUTH_REQUIRE_JWT=false liess anonym durch; ueber den oeffentlichen Weg nie."""
    monkeypatch.setattr(auth, "AUTH_REQUIRE_JWT", False)
    assert gw("POST", "/cloud/", _rpc("tools/call")) == 403
    assert gw("POST", "/cloud/", _rpc("initialize")) == 403
    gw.stand["schluessel_da"] = False
    assert gw("POST", "/cloud/", _rpc("tools/list"), token="gut") == 503


def test_jeder_wert_des_kopfs_macht_streng(gw):
    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=_app()), base_url="http://gw") as c:
            return (await c.post("/cloud/", content=_rpc("initialize"),
                                 headers={"Content-Type": "application/json", "X-AgentOS-Weg": "irgendwas"})).status_code
    assert asyncio.run(go()) == 403


# ── Ohne den Kopf (am Ort: require_health, mcp_katalog, Agenten) wie bisher ──────────────────────────────────

@pytest.mark.parametrize("methode", ["initialize", "notifications/initialized", "ping"])
def test_am_ort_handshake_ohne_token_wie_bisher(gw, methode):
    assert gw("POST", "/cloud/", _rpc(methode), weg=False) == 200


@pytest.mark.parametrize("pfad", ["/", "/health", "/.well-known/mcp.json"])
def test_am_ort_oeffentliche_pfade_wie_bisher(gw, pfad):
    assert gw("GET", pfad, weg=False) == 200


def test_am_ort_ohne_auth_require_jwt_wie_bisher(gw, monkeypatch):
    monkeypatch.setattr(auth, "AUTH_REQUIRE_JWT", False)
    assert gw("POST", "/cloud/", _rpc("tools/list"), weg=False) == 200
