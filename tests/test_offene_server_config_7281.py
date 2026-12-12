"""7281/I2a (#6315): Die offenen Server kommen aus dem Schnappschuss der Config-API.

Parameter mcp.offene_server (Config 2253a476), Liste nach Namen, Vorgabe []. Datei
<MCP_CONFIG_FAKTEN_DIR>/schnappschuss-mcp-gateway.json. Bedingungen SWFME (1ee42cfd): `[]` heisst nichts
offen; MCP_OFFENE_SERVER gilt nur, wenn der Schluessel fehlt oder nicht lesbar ist; EXPLICIT_ONLY geht vor.

Geprueft am echten Aufrufweg: JWTAuthMiddleware vor einer Attrappe des Upstreams, ein Agent ohne eigenes Recht
fuer den Server.
"""
import asyncio
import json
import logging
import os

import httpx
import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

import auth
import config_schnappschuss as cs
from pruef_helfer import claims_fest  # noqa: E402

CALL = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                   "params": {"name": "drive_liste", "arguments": {}}})


def _app():
    async def ok(request):
        return JSONResponse({"ok": 1})
    app = Starlette(routes=[Route("/{srv}/", ok, methods=["POST"])])
    app.add_middleware(auth.JWTAuthMiddleware)
    return app


def _post(path):
    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=_app()), base_url="http://gw") as c:
            return await c.post(path, content=CALL, headers={
                "Authorization": "Bearer t", "Content-Type": "application/json"})
    return asyncio.run(go()).status_code


@pytest.fixture
def gw(monkeypatch, tmp_path):
    """Gateway mit Schnappschuss-Ordner im tmp; der Agent hat nur mcp:issue:*, keine Rechte an drive/llmtime."""
    monkeypatch.setattr(auth, "EXPLICIT_ONLY_SERVERS", set())
    monkeypatch.setattr(auth, "MANDANTEN_SCHRANKE", {})
    ordner = tmp_path / "fakten"
    monkeypatch.setenv("MCP_CONFIG_FAKTEN_DIR", str(ordner))
    monkeypatch.setattr(auth, "_OFFEN_LESER", cs.SchnappschussLeser())
    monkeypatch.setattr(auth, "OFFENE_SERVER", set())
    monkeypatch.setattr(auth, "_pruefen", claims_fest(lambda token: {
        "type": "agent", "agent_name": "X", "role": "developer", "permissions": ["mcp:issue:*"]}))

    class G:
        datei = ordner / cs.DATEI

        @staticmethod
        def env(*namen):
            monkeypatch.setattr(auth, "OFFENE_SERVER", set(namen))

        @staticmethod
        def schreiben(werte=None, roh=None):
            ordner.mkdir(exist_ok=True)
            d = {"format": 1, "dienst": "mcp-gateway", "werte": werte if werte is not None else {}}
            G.datei.write_text(roh if roh is not None else json.dumps(d))
            st = G.datei.stat()
            os.utime(G.datei, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    return G


# --- Schnappschuss fuehrt ------------------------------------------------------------------------------

def test_liste_aus_der_config_api_oeffnet_drive(gw):
    """Am Hub heute: [drive, llmtime, projekt]. Die .env kennt drive nicht, offen ist es trotzdem."""
    gw.env("llmtime")
    gw.schreiben({auth.OFFEN_SCHLUESSEL: ["drive", "llmtime", "projekt"]})
    assert _post("/drive/") == 200
    assert _post("/projekt/") == 200
    assert _post("/storage/") == 403                    # nicht in der Liste: eigenes Recht noetig


def test_gueltige_liste_gilt_allein(gw):
    """Steht eine gueltige Liste im Schnappschuss, oeffnet die .env nichts mehr dazu."""
    gw.env("llmtime", "storage")
    gw.schreiben({auth.OFFEN_SCHLUESSEL: ["drive"]})
    assert _post("/drive/") == 200
    assert _post("/llmtime/") == 403 and _post("/storage/") == 403


def test_leere_liste_heisst_nichts_offen(gw, caplog):
    """SWFME 1ee42cfd, Bedingung 1: [] ist kein Rueckfall."""
    gw.env("llmtime")
    gw.schreiben({auth.OFFEN_SCHLUESSEL: []})
    with caplog.at_level(logging.WARNING, logger="mcp-auth"):
        assert _post("/llmtime/") == 403
    assert not any("MCP_OFFENE_SERVER" in r.getMessage() for r in caplog.records)


def test_aenderung_der_datei_wirkt_ohne_neustart(gw):
    gw.schreiben({auth.OFFEN_SCHLUESSEL: ["llmtime"]})
    assert _post("/drive/") == 403
    gw.schreiben({auth.OFFEN_SCHLUESSEL: ["drive", "llmtime"]})
    assert _post("/drive/") == 200
    gw.schreiben({auth.OFFEN_SCHLUESSEL: []})
    assert _post("/drive/") == 403


def test_explicit_only_geht_vor(gw, monkeypatch):
    gw.schreiben({auth.OFFEN_SCHLUESSEL: ["drive"]})
    monkeypatch.setattr(auth, "EXPLICIT_ONLY_SERVERS", {"drive"})
    assert _post("/drive/") == 403


def test_projektleitung_bleibt_ohne_offene_server(gw):
    assert "projektleitung" in auth.ROLLEN_OHNE_OFFENE_SERVER
    gw.schreiben({auth.OFFEN_SCHLUESSEL: ["projekt"]})
    assert auth._offen("projekt") and not auth._offen("projekt", "projektleitung")


# --- Rueckfall auf MCP_OFFENE_SERVER ---------------------------------------------------------------------

def test_ohne_schnappschuss_gilt_env(gw, caplog):
    gw.env("llmtime")
    with caplog.at_level(logging.WARNING, logger="mcp-auth"):
        assert _post("/llmtime/") == 200
        assert _post("/llmtime/") == 200
        assert _post("/drive/") == 403
    assert sum("Kein Schnappschuss der Config-API" in r.getMessage() and str(gw.datei) in r.getMessage()
               for r in caplog.records) == 1


def test_schnappschuss_ohne_schluessel_gilt_env(gw, caplog):
    gw.env("llmtime")
    gw.schreiben({"mcp.mandanten_schranke": {"tree": {"mandanten": "arkturian"}}})
    with caplog.at_level(logging.WARNING, logger="mcp-auth"):
        assert _post("/llmtime/") == 200
        assert _post("/llmtime/") == 200
    assert sum("Schnappschuss ohne mcp.offene_server" in r.getMessage() for r in caplog.records) == 1


@pytest.mark.parametrize("roh", ["drive,llmtime", ["drive", 7], ["drive", "Drive"], ["drive", "../x"], [""],
                                 {"drive": True}])
def test_unlesbare_liste_gilt_env(gw, caplog, roh):
    """Ein kaputter Eintrag macht die ganze Liste unlesbar; dann gilt die .env, nicht halb die Liste."""
    gw.env("llmtime")
    gw.schreiben({auth.OFFEN_SCHLUESSEL: roh})
    with caplog.at_level(logging.WARNING, logger="mcp-auth"):
        assert _post("/llmtime/") == 200
        assert _post("/drive/") == 403
    assert sum("mcp.offene_server nicht lesbar" in r.getMessage() for r in caplog.records) == 1


def test_kaputte_datei_gilt_env(gw):
    gw.env("llmtime")
    gw.schreiben(roh="{kein json")
    assert _post("/llmtime/") == 200 and _post("/drive/") == 403


def test_nach_rueckfall_wieder_liste(gw):
    """Liefert Config den Schluessel wieder, gilt er sofort wieder allein."""
    gw.env("llmtime")
    gw.schreiben({})
    assert _post("/llmtime/") == 200
    gw.schreiben({auth.OFFEN_SCHLUESSEL: ["drive"]})
    assert _post("/llmtime/") == 403 and _post("/drive/") == 200
