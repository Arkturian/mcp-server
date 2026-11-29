"""#4378: Die Mandanten-Schranke kommt aus dem Schnappschuss der Config-API.

Parameter mcp.mandanten_schranke (Config c8488a7f/6c7592bf), dieselbe Ableitung wie
cloud.mcp_mandanten_schranke der cloud-api: Beide lesen dieselbe Liste, die cloud-api streicht
damit die Server aus der Serverliste eines Agenten, die der Gateway ihm sperrt. Datei
<MCP_CONFIG_FAKTEN_DIR>/schnappschuss-mcp-gateway.json. Ein gueltiger Wert gilt allein, sonst
MCP_MANDANTEN_SCHRANKE aus der .env, mit einer Warnung je Zustand.

Geprueft am echten Aufrufweg: JWTAuthMiddleware vor einer Attrappe des Upstreams.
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
                   "params": {"name": "documents_list", "arguments": {}}})
TABELLE = {"artrack": {"mandanten": "arkturian"}, "tree": {"mandanten": "arkturian"},
           "oneal-storage": {"mandanten": "arkturian,oneal,oneal-europe"}}
ENV_SPEC = "artrack,tree:arkturian;oneal-storage:arkturian,oneal,oneal-europe"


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
    """Gateway mit Schnappschuss-Ordner im tmp und einem Agenten-Token je Mandant."""
    monkeypatch.setattr(auth, "EXPLICIT_ONLY_SERVERS", set())
    ordner = tmp_path / "fakten"
    monkeypatch.setenv("MCP_CONFIG_FAKTEN_DIR", str(ordner))
    monkeypatch.setattr(auth, "_SCHRANKE_LESER", cs.SchnappschussLeser())
    monkeypatch.setattr(auth, "MANDANTEN_SCHRANKE", {})
    stand = {"tenant": "lesser"}
    claims = lambda token: {"type": "agent", "agent_name": "X", "role": "developer", "permissions": ["*"],
                            "tenant": stand["tenant"]}
    monkeypatch.setattr(auth, "_pruefen", claims_fest(claims))

    class G:
        datei = ordner / cs.DATEI

        @staticmethod
        def mandant(t):
            stand["tenant"] = t

        @staticmethod
        def env(spec):
            monkeypatch.setattr(auth, "MANDANTEN_SCHRANKE", auth._schranke_laden(spec))

        @staticmethod
        def schreiben(werte=None, roh=None, dienst="mcp-gateway"):
            ordner.mkdir(exist_ok=True)
            d = {"format": 1, "werte": werte if werte is not None else {}}
            if dienst is not None:
                d["dienst"] = dienst
            G.datei.write_text(roh if roh is not None else json.dumps(d))
            st = G.datei.stat()
            os.utime(G.datei, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    return G


# --- Schnappschuss fuehrt ------------------------------------------------------------------------------

def test_schnappschuss_sperrt_fremden_mandanten_auch_ohne_env(gw):
    gw.schreiben({auth.SCHRANKE_SCHLUESSEL: TABELLE})
    assert _post("/artrack/") == 403
    assert _post("/tree/") == 403
    assert _post("/cloud/") == 200                       # ohne Zeile offen


def test_schnappschuss_laesst_eigenen_mandanten_durch(gw):
    gw.schreiben({auth.SCHRANKE_SCHLUESSEL: TABELLE})
    gw.mandant("arkturian")
    assert _post("/artrack/") == 200
    gw.mandant("oneal-europe")
    assert _post("/oneal-storage/") == 200 and _post("/artrack/") == 403


def test_gueltiger_schnappschuss_gilt_allein(gw):
    """Steht ein gueltiger Wert im Schnappschuss, zaehlt die .env nicht mehr, auch nicht strenger."""
    gw.env(ENV_SPEC)
    gw.schreiben({auth.SCHRANKE_SCHLUESSEL: {"tree": {"mandanten": "arkturian,lesser"}}})
    assert _post("/artrack/") == 200
    assert _post("/tree/") == 200
    assert _post("/oneal-storage/") == 200


def test_aenderung_der_datei_wirkt_ohne_neustart(gw):
    gw.schreiben({auth.SCHRANKE_SCHLUESSEL: {"artrack": {"mandanten": "arkturian,lesser"}}})
    assert _post("/artrack/") == 200
    gw.schreiben({auth.SCHRANKE_SCHLUESSEL: {"artrack": {"mandanten": "arkturian"}}})
    assert _post("/artrack/") == 403


def test_agent_ohne_tenant_bleibt_durchgelassen(gw, monkeypatch):
    gw.schreiben({auth.SCHRANKE_SCHLUESSEL: TABELLE})
    monkeypatch.setattr(auth, "_pruefen", claims_fest(
        lambda token: {"type": "agent", "agent_name": "X", "role": "developer", "permissions": ["*"]}))
    assert _post("/artrack/") == 200


# --- Rueckfall auf die .env ------------------------------------------------------------------------------

def test_ohne_schnappschuss_gilt_env(gw, caplog):
    gw.env(ENV_SPEC)
    with caplog.at_level(logging.WARNING, logger="mcp-auth"):
        assert _post("/artrack/") == 403
        assert _post("/artrack/") == 403
    assert sum("Kein Schnappschuss der Config-API" in r.getMessage() for r in caplog.records) == 1
    gw.mandant("arkturian")
    assert _post("/artrack/") == 200


def test_ohne_schnappschuss_und_ohne_env_offen(gw):
    assert _post("/artrack/") == 200


def test_schnappschuss_ohne_wert_gilt_env(gw, caplog):
    gw.env(ENV_SPEC)
    gw.schreiben({"anderer.wert": "x"})
    with caplog.at_level(logging.WARNING, logger="mcp-auth"):
        assert _post("/artrack/") == 403
        assert _post("/artrack/") == 403
    assert sum(f"Schnappschuss ohne {auth.SCHRANKE_SCHLUESSEL}" in r.getMessage() for r in caplog.records) == 1


@pytest.mark.parametrize("wert", [
    {},                                              # Cloud-Security 15229, A1: leer schaltet nie still ab
    {"artrack": {"mandanten": ""}}, {"artrack": "arkturian"}, {"artrack": {"mandanten": ["arkturian"]}},
    {"art track": {"mandanten": "arkturian"}}, {"artrack": {"mandanten": "ark turian"}},
    {"tree": {"mandanten": "arkturian,lesser"}, "artrack": {}}, ["artrack"], "artrack:arkturian",
])
def test_unlesbarer_wert_gilt_env(gw, caplog, wert):
    """Eine kaputte Zeile macht den ganzen Wert unlesbar: es gilt die .env, nicht eine halbe Tabelle."""
    gw.env(ENV_SPEC)
    gw.schreiben({auth.SCHRANKE_SCHLUESSEL: wert})
    with caplog.at_level(logging.WARNING, logger="mcp-auth"):
        assert _post("/artrack/") == 403
        assert _post("/tree/") == 403
    assert sum(f"Schnappschuss: {auth.SCHRANKE_SCHLUESSEL} nicht lesbar" in r.getMessage()
               for r in caplog.records) == 1


OFFEN_OHNE_ARTRACK = {"tree": {"mandanten": "arkturian,lesser"}}


@pytest.mark.parametrize("roh, dienst", [
    ("{kaputt", "mcp-gateway"), (None, "cloud-api"),
    (json.dumps({"format": 2, "dienst": "mcp-gateway", "werte": {"mcp.mandanten_schranke": OFFEN_OHNE_ARTRACK}}),
     "mcp-gateway"),
])
def test_fremde_oder_kaputte_datei_gilt_env(gw, roh, dienst):
    """Die Tabelle ohne artrack-Zeile oeffnete artrack; aus einer fremden oder kaputten Datei gilt sie nicht."""
    gw.env(ENV_SPEC)
    gw.schreiben({auth.SCHRANKE_SCHLUESSEL: OFFEN_OHNE_ARTRACK}, roh=roh, dienst=dienst)
    assert _post("/artrack/") == 403


# --- Tabelle und Ort -------------------------------------------------------------------------------------

def test_tabelle_klein_geschrieben():
    assert auth._schranke_aus_tabelle({"Oneal-Storage": {"mandanten": " Arkturian, oneal ,"}}) == {
        "oneal-storage": frozenset({"arkturian", "oneal"})}


def test_doppelte_zeile_unlesbar():
    assert auth._schranke_aus_tabelle({"tree": {"mandanten": "a"}, "TREE": {"mandanten": "b"}}) is None


def test_ort_aus_umgebung(monkeypatch, tmp_path):
    monkeypatch.setenv("MCP_CONFIG_FAKTEN_DIR", str(tmp_path / "x"))
    assert cs.standard_pfad() == tmp_path / "x" / "schnappschuss-mcp-gateway.json"
    monkeypatch.delenv("MCP_CONFIG_FAKTEN_DIR")
    assert str(cs.standard_pfad()) == "/var/lib/mcp-server/config-fakten/schnappschuss-mcp-gateway.json"


def test_meldungen_bleiben_begrenzt():
    """Cloud-Security 15229, K1: Die Zustaende wechseln mit jeder Lieferung; die Menge waechst nicht ohne Grenze."""
    leser = cs.SchnappschussLeser(lambda: None)
    for i in range(1500):
        leser.einmal(f"zustand:{i}", "Probe %s", i)
    assert len(leser._gemeldet) <= 1001
