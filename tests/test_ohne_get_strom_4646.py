"""#4646: Zustandslose MCP-Server bieten keinen GET-Strom, und der Stopp schliesst die Sitzungen gleichzeitig.

Befund 01.12.2026 am Hub: ~2000 offene GET-Stroeme ohne Inhalt (mcp 1.21 legt im zustandslosen Modus je GET einen
eigenen Transport an), 1657 abgebrochene Aufgaben beim Stopp, Sitzungsverwalter nacheinander geschlossen (je ~2,5 s)
und deshalb SIGKILL nach der Stopp-Frist; nach jedem Rollout bauten alle Clients ihre Stroeme zugleich neu auf.

Gegenprobe: Am alten Stand oeffnet GET einen Strom (200, text/event-stream), und `shutdown()` schliesst nacheinander
ohne Frist.
"""
import asyncio
import json
import logging
import os
import time

import pytest
from starlette.applications import Starlette
from starlette.routing import Mount

for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

import auth  # noqa: E402
from pruef_helfer import claims_fest  # noqa: E402
import server  # noqa: E402

HOST = "127.0.0.1:8004"


async def _anfrage(app, verb, pfad, kopf=None, rumpf=b"", ganz=False, frist=3.0):
    """Ein ASGI-Aufruf von Hand: Status und Koepfe der Antwort, bei `ganz` auch der Rumpf. Ein Strom, der nie
    endet (alter Stand), blockiert so nicht: Ohne `ganz` endet der Aufruf nach dem Antwortkopf."""
    kopf = {"host": HOST, **(kopf or {})}
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": verb, "scheme": "http",
             "path": pfad, "raw_path": pfad.encode(), "query_string": b"", "root_path": "",
             "headers": [(k.lower().encode(), v.encode()) for k, v in kopf.items()],
             "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8004)}
    gesendet = {"fertig": False}
    start = asyncio.get_running_loop().create_future()
    teile = []
    ende = asyncio.Event()

    async def receive():
        if not gesendet["fertig"]:
            gesendet["fertig"] = True
            return {"type": "http.request", "body": rumpf, "more_body": False}
        await ende.wait()
        return {"type": "http.disconnect"}

    async def send(msg):
        if msg["type"] == "http.response.start" and not start.done():
            start.set_result(msg)
        elif msg["type"] == "http.response.body":
            teile.append(msg.get("body", b""))
            if not msg.get("more_body"):
                ende.set()

    lauf = asyncio.ensure_future(app(scope, receive, send))
    try:
        kopf_msg = await asyncio.wait_for(start, frist)
        if ganz:
            await asyncio.wait_for(ende.wait(), frist)
    finally:
        ende.set()
        lauf.cancel()
        try:
            await lauf
        except BaseException:  # noqa: BLE001 - abgebrochener Testaufruf
            pass
    koepfe = {k.decode().lower(): v.decode() for k, v in kopf_msg.get("headers", [])}
    return kopf_msg["status"], koepfe, b"".join(teile)


def _probe_mcp():
    mcp = server.FastMCP("probe", stateless_http=True, streamable_http_path="/", json_response=True)

    @mcp.tool()
    def ping() -> str:
        return "pong"
    return mcp


def _rpc(methode, params=None, id_=1):
    return json.dumps({"jsonrpc": "2.0", "id": id_, "method": methode, "params": params or {}}).encode()


_POST_KOPF = {"content-type": "application/json", "accept": "application/json, text/event-stream"}


def test_get_auf_zustandslosen_server_gibt_405():
    mcp = _probe_mcp()
    app = Starlette(routes=[Mount("/probe", mcp.streamable_http_app())])

    async def go():
        async with mcp.session_manager.run():
            return await _anfrage(app, "GET", "/probe/", {"accept": "text/event-stream"})
    status, koepfe, _ = asyncio.run(go())
    assert status == 405, (status, koepfe.get("content-type"))
    assert koepfe.get("allow") == "POST, DELETE"


def test_post_geht_unveraendert_durch():
    mcp = _probe_mcp()
    app = Starlette(routes=[Mount("/probe", mcp.streamable_http_app())])

    async def go():
        async with mcp.session_manager.run():
            init = await _anfrage(app, "POST", "/probe/", _POST_KOPF, _rpc("initialize", {
                "protocolVersion": "2025-06-18", "capabilities": {},
                "clientInfo": {"name": "t", "version": "1"}}), ganz=True)
            liste = await _anfrage(app, "POST", "/probe/", _POST_KOPF, _rpc("tools/list", id_=2), ganz=True)
            return init, liste
    (s1, _, b1), (s2, _, b2) = asyncio.run(go())
    assert s1 == 200 and json.loads(b1)["result"]["serverInfo"]["name"] == "probe"
    assert s2 == 200 and [t["name"] for t in json.loads(b2)["result"]["tools"]] == ["ping"]


def test_alle_eingebauten_server_ohne_get_strom():
    """Jeder FastMCP-Server des Gateways ist zustandslos und liefert seine App mit der Huelle; jeder tatsaechlich
    eingehaengte traegt sie. Unabhaengig von MCP_SERVERS (andere Tests importieren server mit einer Auswahl)."""
    import strom_sperre
    alle = list(server._all_mcps())
    assert len(alle) >= 20
    for name, _stack, mcp in alle:
        assert isinstance(mcp, server._GatewayFastMCP), name
        assert mcp.settings.stateless_http, name
        assert isinstance(mcp.streamable_http_app(), strom_sperre.OhneGetStrom), name
    namen = {n for n, _s, _m in alle}
    eingehaengt = {str(r.path).strip("/"): r.app for r in server.app.routes if isinstance(r, Mount)}
    geprueft = [n for n in namen if n in eingehaengt]
    assert geprueft, sorted(eingehaengt)
    for n in geprueft:
        assert isinstance(eingehaengt[n], strom_sperre.OhneGetStrom), n


def _eingehaengter_server():
    """Ein Server, den server.app beim Import wirklich eingehaengt hat: lokal alle, in der CI nur MCP_SERVERS=comm.
    Bevorzugt cloud, sonst der erste."""
    namen = {n for n, _s, _m in server._all_mcps()}
    eingehaengt = sorted({str(r.path).strip("/") for r in server.app.routes if isinstance(r, Mount)} & namen)
    assert eingehaengt, "kein MCP-Server eingehaengt"
    return "cloud" if "cloud" in eingehaengt else eingehaengt[0]


def test_get_durch_das_gateway_mit_ausweis_gibt_405(monkeypatch):
    """Echter Weg durch server.app samt JWT-Tor und echtem Start (nur ein eingehaengter Server, wie
    test_aufruf_protokoll): mit gueltigem Ausweis 405 statt Strom (alt: 200 text/event-stream); ohne Token weiter 405."""
    name = _eingehaengter_server()
    monkeypatch.setattr(auth, "AUTH_REQUIRE_JWT", True)
    monkeypatch.setattr(auth, "_pruefen", claims_fest(
        lambda token: {"type": "agent", "agent_name": "A", "permissions": [f"mcp:{name}:*"]}))
    monkeypatch.setattr(auth, "_verifier_obj", None)
    monkeypatch.setattr(server, "ENABLED_MCPS", {name})
    monkeypatch.setattr(server, "_started_mcps", [])

    async def go():
        await server.startup()
        try:
            mit = await _anfrage(server.app, "GET", f"/{name}/", {"accept": "text/event-stream",
                                                                  "authorization": "Bearer t"})
            ohne = await _anfrage(server.app, "GET", f"/{name}/", {"accept": "text/event-stream"})
        finally:
            await server.shutdown()
        return mit, ohne
    (s1, k1, _), (s2, _k2, _) = asyncio.run(go())
    assert s1 == 405 and k1.get("allow") == "POST, DELETE"
    assert s2 == 405


class _Stapel:
    def __init__(self, dauer):
        self.dauer = dauer
        self.geschlossen = False

    async def aclose(self):
        await asyncio.sleep(self.dauer)
        self.geschlossen = True


def test_stopp_schliesst_alle_in_umgekehrter_reihenfolge(monkeypatch):
    """Waechter: alle Verwalter zu, in umgekehrter Startreihenfolge und in der Aufgabe von shutdown()."""
    reihe = []

    class _S:
        def __init__(self, name):
            self.name = name

        async def aclose(self):
            reihe.append((self.name, asyncio.current_task()))
    stapel = [("a", _S("a")), ("b", _S("b")), ("c", _S("c"))]
    monkeypatch.setattr(server, "_started_mcps", list(stapel))

    async def go():
        await server.shutdown()
        return asyncio.current_task()
    aufgabe = asyncio.run(go())
    assert [n for n, _t in reihe] == ["c", "b", "a"]
    assert all(t is aufgabe for _n, t in reihe)


def test_stopp_haengt_nicht_ueber_die_frist(monkeypatch, caplog):
    stapel = [("haengt", _Stapel(3600)), ("schnell", _Stapel(0.05))]     # geschlossen wird umgekehrt
    monkeypatch.setattr(server, "_started_mcps", list(stapel))
    monkeypatch.setattr(server, "BEENDEN_FRIST_S", 0.5, raising=False)
    caplog.set_level(logging.WARNING)
    t0 = time.monotonic()
    asyncio.run(asyncio.wait_for(server.shutdown(), 5))   # alt: haengt bis zum Abbruch hier
    assert time.monotonic() - t0 < 2.0
    assert stapel[1][1].geschlossen and not stapel[0][1].geschlossen
    zeilen = [r.getMessage() for r in caplog.records if "nicht geschlossen" in r.getMessage()]
    assert len(zeilen) == 1 and zeilen[0].endswith(": haengt")
