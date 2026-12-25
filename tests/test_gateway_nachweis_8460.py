"""#8460: Das Gateway merkt selbst, wenn die cloud-api seinen Nachweis nicht annimmt.

Vom 18. bis 24.12.2026 stand ein ueberholter IACP_TOKEN in der Umgebung (#8458). Werkzeuge scheiterten still, und
`send_to_role` meldete die Absage als gewoehnliches Ergebnis. Echter Weg: ASGI-Anfragen an `server.app` und
`tools/call` am MCP-Server, die cloud-api ist eine httpx-Attrappe.
"""
import asyncio
import json
import logging
import os

import httpx
import pytest

for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

import auth  # noqa: E402
import gateway_nachweis as gn  # noqa: E402
import server  # noqa: E402
from tests.test_health_storage_4826 import _get  # noqa: E402

RICHTIG, FALSCH = "richtig-4711-geheim", "ueberholt-0815-geheim"
CLOUD = "http://cloud.test"


@pytest.fixture
def cloud(monkeypatch):
    """cloud-api, die nur RICHTIG kennt. `antwort`: abweichender Status oder Ausnahme. `rufe`: gesehene Anfragen."""
    stand = {"antwort": None, "rolle": {"id": "m1", "status": "queued"}, "rufe": []}

    def handler(r: httpx.Request) -> httpx.Response:
        stand["rufe"].append((r.method, r.url.path, r.headers.get("x-iacp-token")))
        if isinstance(stand["antwort"], Exception):
            raise stand["antwort"]
        if isinstance(stand["antwort"], httpx.Response):
            return stand["antwort"]
        if stand["antwort"]:
            return httpx.Response(stand["antwort"], json={"detail": "x"})
        gilt = r.headers.get("x-iacp-token") == RICHTIG
        if r.url.path.startswith("/api/iacp/send/"):            # wie die cloud-api: Absage mit HTTP 200
            return httpx.Response(200, json=stand["rolle"] if gilt else {"error": "invalid or missing X-IACP-Token"})
        return httpx.Response(200 if gilt else 401, json={"modus": "scharf"} if gilt else {"detail": "authentication required"})
    echt = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: echt(*a, **{**k, "transport": httpx.MockTransport(handler)}))
    monkeypatch.setattr(server, "CLOUD_API_BASE", CLOUD)
    monkeypatch.setattr(server, "ENABLED_MCPS", {"cloud"})
    monkeypatch.setattr(server, "_HEALTH_CACHE", {"bis": 0.0, "wert": None})
    monkeypatch.setattr(server._nachweis, "stand", gn.NICHT_GEPRUEFT)

    def token(wert):
        monkeypatch.setattr(server, "IACP_TOKEN", wert)
    stand["token"] = token
    return stand


def holen(pfad):
    return asyncio.run(_get(server.app, pfad))


@pytest.mark.parametrize("token, antwort, urteil, health", [
    (RICHTIG, None, "gilt", (200, {"status": "healthy", "checks": {"cloud_nachweis": "ok"}})),
    (FALSCH, None, "ungueltig", (207, {"status": "degraded", "checks": {"cloud_nachweis": "fehler"}})),
    (RICHTIG, 403, "ungueltig", (207, {"status": "degraded", "checks": {"cloud_nachweis": "fehler"}})),
    ("", None, "nicht_geprueft", (200, {"status": "healthy", "checks": {}})),
    (FALSCH, 404, "nicht_geprueft", (200, {"status": "healthy", "checks": {}})),                # cloud-api ohne die Route
    (FALSCH, 502, "nicht_geprueft", (200, {"status": "healthy", "checks": {}})),
    (FALSCH, httpx.ConnectError("weg"), "nicht_geprueft", (200, {"status": "healthy", "checks": {}}))])
def test_urteil_steht_in_health_und_auf_der_startseite(cloud, caplog, token, antwort, urteil, health):
    caplog.set_level(logging.DEBUG)
    cloud["token"](token); cloud["antwort"] = antwort
    assert holen("/")[1]["nachweis"] == "nicht_geprueft"
    assert holen("/health") == health
    code, start = holen("/")
    assert code == 200 and start["nachweis"] == urteil
    fehler = [r for r in caplog.records if r.levelno >= logging.ERROR and r.name == "gateway_nachweis"]
    assert len(fehler) == (urteil == "ungueltig")
    alles = caplog.text + json.dumps(start) + json.dumps(health)
    assert RICHTIG not in alles and FALSCH not in alles
    assert cloud["rufe"] == ([("GET", "/api/sendetor/stand", token)] if token else [])          # genau eine lesende Frage


def test_fehlerzeile_nur_beim_wechsel_und_heilt_von_selbst(cloud, caplog):
    caplog.set_level(logging.INFO, logger="gateway_nachweis")
    n = gn.GatewayNachweis(lambda: CLOUD, lambda: server.IACP_TOKEN)
    cloud["token"](FALSCH)
    assert [asyncio.run(n.pruefen()) for _ in range(3)] == ["ungueltig"] * 3
    cloud["token"](RICHTIG)
    assert asyncio.run(n.pruefen()) == "gilt"
    assert [r.levelname for r in caplog.records] == ["ERROR", "INFO"]


def test_beim_start_fragt_es_bis_zum_urteil(cloud):
    cloud["token"](RICHTIG)
    folge = [httpx.ConnectError("startet noch"), 502, None]
    n = gn.GatewayNachweis(lambda: CLOUD, lambda: RICHTIG)
    echt = n._holen

    async def mit_folge(url, kopf):
        cloud["antwort"] = folge.pop(0)
        return await echt(url, kopf)
    n._holen = mit_folge
    asyncio.run(n.beim_start(versuche=5, pause_s=0))
    assert n.stand == "gilt" and folge == []


@pytest.mark.parametrize("token, rufe", [("", 0), (FALSCH, 1)])
def test_beim_start_kein_wiederholen_ohne_wert_oder_mit_urteil(cloud, token, rufe):
    n = gn.GatewayNachweis(lambda: CLOUD, lambda: token)
    asyncio.run(n.beim_start(versuche=5, pause_s=0))
    assert len(cloud["rufe"]) == rufe


def test_der_dienst_fragt_beim_start_und_wartet_nicht_darauf(cloud, monkeypatch):
    """Am echten Startweg: Haengt die cloud-api, startet das Gateway trotzdem."""
    gefragt = asyncio.Event()

    async def haengt(url, kopf):
        gefragt.set()
        await asyncio.Event().wait()
    monkeypatch.setattr(server._nachweis, "_holen", haengt)
    monkeypatch.setattr(server, "_all_mcps", lambda: [])
    cloud["token"](RICHTIG)

    async def lauf():
        await asyncio.wait_for(server.startup(), 5)
        await asyncio.wait_for(gefragt.wait(), 5)
        server._nachweis_aufgabe.cancel()
    asyncio.run(lauf())


# ── send_to_role: eine Absage ist ein Werkzeugfehler ────────────────────────
def rolle_rufen(rolle="finance", agent=True):
    """tools/call am MCP-Server der cloud, also mit der Uebersetzung von Ausnahmen in isError."""
    from mcp import types
    t = auth._current_jwt.set("signed.jwt"), auth._current_agent_name.set("AppDev"), auth._current_is_agent.set(agent)
    try:
        ruf = types.CallToolRequest(method="tools/call", params=types.CallToolRequestParams(
            name="send_to_role", arguments={"role": rolle, "text": "hallo"}))
        r = asyncio.run(server.cloud_mcp._mcp_server.request_handlers[types.CallToolRequest](ruf)).root
    finally:
        auth._current_jwt.reset(t[0]); auth._current_agent_name.reset(t[1]); auth._current_is_agent.reset(t[2])
    return bool(r.isError), " ".join(c.text for c in r.content)


@pytest.mark.parametrize("token, rolle, agent, rolle_antwort, text", [
    (FALSCH, "finance", True, None, "nachweis_ungueltig"), ("", "finance", True, None, "IACP_TOKEN env not configured"),
    (RICHTIG, "a/b", True, None, "role_invalid"), (RICHTIG, "finance", False, None, "send_to_role_nur_fuer_agenten"),
    (RICHTIG, "finance", True, {"error": "no session found for role 'finance' on any node"}, "rolle_ohne_sitzung"),
    (RICHTIG, "finance", True, {"error": "RBAC: 'AppDev' is not permitted to contact 'X' (role 'finance')"}, "kontakt_nicht_erlaubt"),
    (RICHTIG, "finance", True, {"error": "Absender passt nicht", "code": "absender_nicht_gedeckt"}, "absender_nicht_gedeckt")])
def test_absage_ist_ein_werkzeugfehler(cloud, token, rolle, agent, rolle_antwort, text):
    cloud["token"](token)
    if rolle_antwort:
        cloud["rolle"] = rolle_antwort
    fehler, inhalt = rolle_rufen(rolle, agent)
    assert fehler and text in inhalt and FALSCH not in inhalt and RICHTIG not in inhalt


@pytest.mark.parametrize("antwort, text", [
    (httpx.Response(200, json={"error": f"kaputt {RICHTIG}"}), "abgelehnt: Die cloud-api hat die Nachricht nicht angenommen (HTTP 200)"),
    (httpx.Response(200, json={"error": {"wert": RICHTIG}}), "HTTP 200"),
    (httpx.Response(200, json={"error": f"no session found for role '{RICHTIG}'"}), "rolle_ohne_sitzung"),
    (httpx.Response(503, json={"detail": f"weg {RICHTIG}"}), "HTTP 503"), (httpx.Response(500, text=f"<html>{RICHTIG}"), "HTTP 500"),
    (httpx.Response(422, json={"detail": {"error": "geheimnis_im_text", "art": "x", "message": RICHTIG}}), "geheimnis_im_text"),
    (httpx.ReadTimeout(f"zu lang {RICHTIG}"), "nicht_erreichbar: Die Gegenstelle antwortet nicht (ReadTimeout)"),
    (httpx.ConnectError(f"weg {RICHTIG}"), "ConnectError")])
def test_wiederholter_nachweis_steht_weder_im_ergebnis_noch_im_journal(cloud, caplog, antwort, text):
    """46297 M1: Eine Gegenstelle, die den Ausweis im Fehlertext wiederholt."""
    caplog.set_level(logging.DEBUG)
    cloud["token"](RICHTIG)
    cloud["antwort"] = antwort
    fehler, inhalt = rolle_rufen()
    protokoll = "\n".join(logging.Formatter().format(r) for r in caplog.records)           # samt Ausnahmetexten
    assert fehler and text in inhalt and RICHTIG not in inhalt and RICHTIG not in protokoll


def test_zustellung_bleibt_ein_ergebnis(cloud):
    cloud["token"](RICHTIG)
    fehler, inhalt = rolle_rufen()
    assert not fehler and json.loads(inhalt)["status"] == "queued"
