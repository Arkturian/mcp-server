"""#4809: Rechte-Werkzeuge für den Rechte-Agenten der Instanz (Anlass #4765, AuthAPI 891e5410).

Echter Pfad: JWTAuthMiddleware (Claims fest, pruef_helfer) -> der echte Low-Level-Server von `server.cloud_mcp`
-> Werkzeug -> Transport `_antwort_als_aufrufer` -> httpx. Oben antwortet eine Attrappe für auth-api und cloud-api.
Eingehängt wird `cloud_mcp` mit einem eigenen zustandslosen Sitzungsverwalter, unabhängig von MCP_SERVERS (die CI
importiert server mit MCP_SERVERS=comm) und davon, ob ein anderer Test den Verwalter von cloud_mcp schon gestartet
hat. Antworten als JSON statt SSE; das ändert nur die Rahmung.

Gegenprobe: Am alten Stand gibt es die Werkzeuge nicht. tools/list zeigt sie auch dem Rechte-Agenten nicht, und
tools/call endet mit „Unknown tool“.
"""
import asyncio
import json
import os

import httpx
import pytest
from starlette.applications import Starlette
from starlette.routing import Mount

for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

import auth  # noqa: E402
from pruef_helfer import claims_fest  # noqa: E402
import server  # noqa: E402

WERKZEUGE = {"rechte_anfordern", "rechte_entziehen", "rechte_rolle", "rechte_vermerke",
             "rbac_freigabe_anlegen", "rechte_nach_ja_setzen"}
AUTH, CLOUD = "http://auth.test", "http://cloud.test"
KOPF = {"host": "gw.test", "content-type": "application/json", "accept": "application/json, text/event-stream",
        "authorization": "Bearer steward-token"}


async def _anfrage(app, rumpf: bytes, kopf=None):
    kopf = {**KOPF, **(kopf or {})}
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
             "path": "/cloud/", "raw_path": b"/cloud/", "query_string": b"", "root_path": "",
             "headers": [(k.encode(), v.encode()) for k, v in kopf.items() if v is not None],
             "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8004)}
    gesendet, status, teile = [False], [], []

    async def receive():
        if not gesendet[0]:
            gesendet[0] = True
            return {"type": "http.request", "body": rumpf, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(msg):
        if msg["type"] == "http.response.start":
            status.append(msg["status"])
        elif msg["type"] == "http.response.body":
            teile.append(msg.get("body", b""))
    await app(scope, receive, send)
    return status[0], b"".join(teile)


@pytest.fixture
def gateway(monkeypatch):
    """Liefert rufe(methode, params, rechte, kopf) -> (HTTP-Status, JSON) und die Liste der Anfragen nach oben."""
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager

    monkeypatch.setattr(auth, "AUTH_REQUIRE_JWT", True)
    monkeypatch.setattr(auth, "_verifier_obj", None)
    monkeypatch.setattr(auth, "EXPLICIT_ONLY_SERVERS", set())
    monkeypatch.setattr(auth, "OFFENE_SERVER", set())
    monkeypatch.setattr(auth, "_auth_api_basis", lambda: AUTH)
    monkeypatch.setattr(server, "CLOUD_API_BASE", CLOUD)

    oben, antworten = [], {}

    def handler(request: httpx.Request) -> httpx.Response:
        rumpf = json.loads(request.content) if request.content else None
        oben.append({"methode": request.method, "url": str(request.url), "rumpf": rumpf,
                     "auth": request.headers.get("authorization")})
        pfad = request.url.raw_path.decode().split("?")[0]          # ungedeutet: a%2Fb bleibt a%2Fb
        status, inhalt = antworten.get((request.method, pfad), (200, {"ok": True}))
        return httpx.Response(status, json=inhalt)

    echt = httpx.AsyncClient

    def mit_attrappe(*a, **kw):
        kw["transport"] = httpx.MockTransport(handler)
        return echt(*a, **kw)
    monkeypatch.setattr(httpx, "AsyncClient", mit_attrappe)

    def rufe(methode, params=None, rechte=("mcp:cloud:*", "rechte:verwalten"), kopf=None):
        monkeypatch.setattr(auth, "_pruefen", claims_fest(lambda token: {
            "type": "agent", "agent_name": "Steward", "permissions": list(rechte)}))
        verwalter = StreamableHTTPSessionManager(app=server.cloud_mcp._mcp_server, stateless=True,
                                                 json_response=True)

        async def asgi(scope, receive, send):
            await verwalter.handle_request(scope, receive, send)
        app = Starlette(routes=[Mount("/cloud", app=asgi)])
        app.add_middleware(auth.JWTAuthMiddleware)
        rumpf = json.dumps({"jsonrpc": "2.0", "id": 1, "method": methode, "params": params or {}}).encode()

        async def go():
            async with verwalter.run():
                return await _anfrage(app, rumpf, kopf)
        status, roh = asyncio.run(go())
        return status, (json.loads(roh) if roh else None)

    rufe.oben, rufe.antworten = oben, antworten
    return rufe


def _werkzeug(rufe, name, argumente, **kw):
    status, antwort = rufe("tools/call", {"name": name, "arguments": argumente}, **kw)
    assert status == 200, (status, antwort)
    ergebnis = antwort["result"]
    assert not ergebnis.get("isError"), ergebnis
    return ergebnis.get("structuredContent", {}).get("result", ergebnis.get("structuredContent"))


# ── Sichtbarkeit ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("recht", ["rechte:verwalten", "rbac:approvals:request"])
def test_rechte_agent_sieht_die_sechs_werkzeuge(gateway, recht):
    status, antwort = gateway("tools/list", rechte=("mcp:cloud:*", recht))
    namen = {t["name"] for t in antwort["result"]["tools"]}
    assert status == 200 and WERKZEUGE <= namen, sorted(WERKZEUGE - namen)


@pytest.mark.parametrize("rechte", [("mcp:cloud:*",), ("*",), ("mcp:*",), ("mcp:cloud:*", "rechte:*")])
def test_ohne_woertliches_recht_ausgeblendet(gateway, rechte):
    """Gewollt gleich zum alten Stand: Wer das Recht nicht wörtlich trägt, sieht sie nicht; der Rest bleibt."""
    status, antwort = gateway("tools/list", rechte=rechte)
    namen = {t["name"] for t in antwort["result"]["tools"]}
    assert status == 200 and not (WERKZEUGE & namen)
    assert {"send_message", "health"} <= namen


# ── Durchreichen ──────────────────────────────────────────────────────────────

def test_anfordern_reicht_rumpf_und_ausweis_durch_und_409_kommt_unveraendert(gateway):
    gateway.antworten[("POST", "/api/v1/auth/rbac/rechte/anfordern")] = (
        409, {"error": "inhaber_entscheidet", "entscheidet": "mensch:inhaber@neo.example"})
    erg = _werkzeug(gateway, "rechte_anfordern", {
        "ressource": "agent:Heinz", "recht": "comm:quellen:einrichten", "im_auftrag_von": "mensch:heinz@neo.example",
        "fuer": "Postfach einrichten", "auftrag": "#4785"})
    assert erg == {"http_status": 409, "antwort": {"error": "inhaber_entscheidet",
                                                   "entscheidet": "mensch:inhaber@neo.example"}}
    [a] = gateway.oben
    assert (a["methode"], a["url"]) == ("POST", f"{AUTH}/api/v1/auth/rbac/rechte/anfordern")
    assert a["auth"] == "Bearer steward-token"
    assert a["rumpf"] == {"ressource": "agent:Heinz", "recht": "comm:quellen:einrichten",
                          "im_auftrag_von": "mensch:heinz@neo.example", "fuer": "Postfach einrichten",
                          "auftrag": "#4785"}


@pytest.mark.parametrize("werkzeug, argumente, pfad, rumpf", [
    ("rechte_entziehen", {"ressource": "agent:Heinz", "recht": "x:y", "im_auftrag_von": "agent:Steward",
                          "auftrag": "#1", "begruendung": "nicht mehr noetig"},
     "/api/v1/auth/rbac/rechte/entziehen",
     {"ressource": "agent:Heinz", "recht": "x:y", "im_auftrag_von": "agent:Steward", "auftrag": "#1",
      "begruendung": "nicht mehr noetig"}),
    ("rechte_rolle", {"agent": "Heinz", "rolle": "engineering/developer", "im_auftrag_von": "agent:Steward",
                      "auftrag": "#2"},
     "/api/v1/auth/rbac/rechte/rolle",
     {"agent": "Heinz", "rolle": "engineering/developer", "im_auftrag_von": "agent:Steward", "auftrag": "#2"}),
])
def test_entziehen_und_rolle_mit_201(gateway, werkzeug, argumente, pfad, rumpf):
    gateway.antworten[("POST", pfad)] = (201, {"status": "eingetragen", "vermerk_id": "v1"})
    erg = _werkzeug(gateway, werkzeug, argumente)
    assert erg == {"http_status": 201, "antwort": {"status": "eingetragen", "vermerk_id": "v1"}}
    assert [(a["methode"], a["url"], a["rumpf"]) for a in gateway.oben] == [("POST", f"{AUTH}{pfad}", rumpf)]


def test_vermerke_mit_seit_und_403_mit_grund(gateway):
    gateway.antworten[("GET", "/api/v1/auth/rbac/rechte/vermerke")] = (403, {"detail": {"error": "forbidden"}})
    erg = _werkzeug(gateway, "rechte_vermerke", {"seit": "2026-12-02T00:00:00Z"})
    assert erg == {"http_status": 403, "antwort": {"detail": {"error": "forbidden"}}}
    [a] = gateway.oben
    assert a["url"] == f"{AUTH}/api/v1/auth/rbac/rechte/vermerke?seit=2026-12-02T00%3A00%3A00Z"


def test_freigabe_geht_an_die_cloud_api_mit_202(gateway):
    gateway.antworten[("POST", "/api/rbac-freigaben")] = (202, {"state": "freigabe_angefragt", "interaction_id": "i"})
    erg = _werkzeug(gateway, "rbac_freigabe_anlegen", {"target": "agent:Heinz", "change": "add_permission:geld:x",
                                                       "an": "inhaber@neo.example"})
    assert erg["http_status"] == 202 and erg["antwort"]["interaction_id"] == "i"
    [a] = gateway.oben
    assert (a["url"], a["auth"]) == (f"{CLOUD}/api/rbac-freigaben", "Bearer steward-token")
    assert a["rumpf"] == {"target": "agent:Heinz", "change": "add_permission:geld:x", "an": "inhaber@neo.example"}


def test_aufruf_ohne_sichtbarkeit_geht_trotzdem_nach_oben(gateway):
    """Keine Schranke im Gateway: Auch ohne das Recht im Token entscheidet die auth-api (hier 403)."""
    gateway.antworten[("POST", "/api/v1/auth/rbac/rechte/rolle")] = (
        403, {"detail": {"error": "nur_rechte_agent_der_instanz"}})
    erg = _werkzeug(gateway, "rechte_rolle", {"agent": "Heinz", "rolle": "a/b", "im_auftrag_von": "agent:X",
                                              "auftrag": "#3"}, rechte=("mcp:cloud:*",))
    assert erg["http_status"] == 403 and len(gateway.oben) == 1


# ── Nach dem Ja ───────────────────────────────────────────────────────────────

PERMS = "/api/v1/auth/rbac/agents/Heinz/permissions"


@pytest.mark.parametrize("change, neu", [
    ("add_permission:geld:x", ["a:b", "c:d", "geld:x"]),
    ("remove_permission:c:d", ["a:b"]),
])
def test_nach_ja_genau_eine_aenderung(gateway, change, neu):
    gateway.antworten[("GET", PERMS)] = (200, {"agent": "Heinz", "extra_permissions": ["a:b", "c:d"]})
    gateway.antworten[("PUT", PERMS)] = (200, {"agent": "Heinz", "extra_permissions": neu})
    erg = _werkzeug(gateway, "rechte_nach_ja_setzen", {"agent": "Heinz", "change": change})
    assert erg["http_status"] == 200
    assert [(a["methode"], a["rumpf"]) for a in gateway.oben] == [("GET", None), ("PUT", {"extra_permissions": neu})]


@pytest.mark.parametrize("change", ["add_permission:a:b", "remove_permission:z:z"])
def test_nach_ja_schon_erreicht_ohne_put(gateway, change):
    gateway.antworten[("GET", PERMS)] = (200, {"agent": "Heinz", "extra_permissions": ["a:b"]})
    erg = _werkzeug(gateway, "rechte_nach_ja_setzen", {"agent": "Heinz", "change": change})
    assert erg == {"gesendet": False, "status": "unveraendert", "extra_permissions": ["a:b"]}
    assert [a["methode"] for a in gateway.oben] == ["GET"]


def test_nach_ja_lesefehler_kommt_unveraendert(gateway):
    gateway.antworten[("GET", PERMS)] = (404, {"detail": "agent_not_found:Heinz"})
    erg = _werkzeug(gateway, "rechte_nach_ja_setzen", {"agent": "Heinz", "change": "add_permission:a:b"})
    assert erg == {"http_status": 404, "antwort": {"detail": "agent_not_found:Heinz"}}


@pytest.mark.parametrize("change", ["set_permissions:[]", "add_permission:", "add_permission:a b", "geld:x"])
def test_nach_ja_ungueltiger_change_ohne_anfrage(gateway, change):
    status, antwort = gateway("tools/call", {"name": "rechte_nach_ja_setzen",
                                             "arguments": {"agent": "Heinz", "change": change}})
    assert status == 200 and antwort["result"]["isError"] is True
    assert "change_ungueltig" in antwort["result"]["content"][0]["text"]
    assert gateway.oben == []


def test_agentenname_bleibt_ein_segment(gateway):
    gateway.antworten[("GET", "/api/v1/auth/rbac/agents/a%2Fb/permissions")] = (404, {"detail": "nein"})
    erg = _werkzeug(gateway, "rechte_nach_ja_setzen", {"agent": "a/b", "change": "add_permission:a:b"})
    assert erg["http_status"] == 404
    [a] = gateway.oben
    assert a["url"] == f"{AUTH}/api/v1/auth/rbac/agents/a%2Fb/permissions"
    status, antwort = gateway("tools/call", {"name": "rechte_nach_ja_setzen",
                                             "arguments": {"agent": "..", "change": "add_permission:a:b"}})
    assert antwort["result"]["isError"] is True and len(gateway.oben) == 1, "Punkt-Segment geht nie hinaus"


# ── Ohne Ausweis ──────────────────────────────────────────────────────────────

def test_ohne_ausweis_keine_anfrage(gateway, monkeypatch):
    """Am Werkzeug selbst: Ohne JWT des Aufrufers geht nichts hinaus, auch kein Dienstschlüssel."""
    monkeypatch.setattr(auth, "_current_jwt", auth.contextvars.ContextVar("leer", default=""))
    with pytest.raises(ValueError, match="caller_identity_required"):
        asyncio.run(server.call_auth_api_antwort("GET", "/api/v1/auth/rbac/rechte/vermerke"))
    with pytest.raises(ValueError, match="caller_identity_required"):
        asyncio.run(server.call_cloud_api_antwort("POST", "/api/rbac-freigaben", json_body={}))
    assert gateway.oben == []
