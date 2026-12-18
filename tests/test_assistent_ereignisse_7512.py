"""#7512 Stufe 2: MCP-Events am Server assistent (Vorbau vor FastMCP)."""
import asyncio
import json
import os

import httpx
import pytest

for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

import assistent_ereignisse as ae  # noqa: E402
import server  # noqa: E402

KOPF = {"content-type": "application/json", "accept": "application/json, text/event-stream"}


def _rpc(method, params=None, id_=1):
    return json.dumps({"jsonrpc": "2.0", "id": id_, "method": method, "params": params or {}}).encode()


async def _post(app, body):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8000") as c:
        return await c.post("/", content=body, headers=KOPF)


class Innen:
    def __init__(self):
        self.gesehen = []

    async def __call__(self, scope, receive, send):
        m = await receive()
        self.gesehen.append(json.loads(m["body"]))
        k = b'{"jsonrpc":"2.0","id":1,"result":{"tools":[]}}'
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": k})


def _vorbau(antwort=None):
    gerufen = []

    async def rufen(method, pfad, json_body=None, **k):
        gerufen.append((method, pfad, json_body))
        return antwort if antwort is not None else {"id": "sub_1", "refreshBefore": "2026-12-25T00:00:00+00:00",
                                                    "cursor": None, "truncated": False}
    innen = Innen()
    return ae.EreignisVorbau(innen, rufen), innen, gerufen


def test_events_list():
    v, innen, gerufen = _vorbau()
    r = asyncio.run(_post(v, _rpc("events/list")))
    d = r.json()
    assert r.status_code == 200 and [e["name"] for e in d["result"]["events"]] == ["nachricht"]
    assert d["result"]["events"][0]["delivery"] == ["webhook"] and innen.gesehen == [] and gerufen == []


def test_subscribe_geht_an_die_cloud_api():
    v, innen, gerufen = _vorbau()
    p = {"name": "nachricht", "arguments": {"von": "Cloud"}, "ttlMs": 60000,
         "delivery": {"mode": "webhook", "url": "https://x.example/h", "secret": "whsec_x"}, "cursor": None}
    d = asyncio.run(_post(v, _rpc("events/subscribe", p, id_=7))).json()
    assert d == {"jsonrpc": "2.0", "id": 7, "result": {"id": "sub_1", "refreshBefore": "2026-12-25T00:00:00+00:00",
                                                         "cursor": None, "truncated": False}}
    assert gerufen == [("POST", "/api/assistent/abos", {"name": "nachricht", "arguments": {"von": "Cloud"},
                                                         "delivery": p["delivery"], "ttlMs": 60000})]


@pytest.mark.parametrize("antwort,code,reason", [
    ({"status": 422, "error": "abo_abgelehnt", "grund": "challenge_failed"}, -32015, "challenge_failed"),
    ({"status": 422, "error": "abo_abgelehnt", "grund": "timeout"}, -32015, "timeout"),
    ({"status": 422, "error": "abo_abgelehnt", "grund": "adresse_ungueltig"}, -32602, "adresse_ungueltig"),
    ({"status": 403, "error": "kein_assistent"}, -32001, "kein_assistent"),
    ({"status": 404, "error": "nicht_hier"}, -32603, "nicht_hier")])
def test_absagen_als_json_rpc_fehler(antwort, code, reason):
    v, _, _ = _vorbau(antwort)
    d = asyncio.run(_post(v, _rpc("events/subscribe", {"name": "nachricht"}))).json()
    assert d["error"]["code"] == code and d["error"]["data"] == {"reason": reason}


def test_unsubscribe_ohne_schluessel():
    v, _, gerufen = _vorbau({})
    d = asyncio.run(_post(v, _rpc("events/unsubscribe", {"name": "nachricht", "delivery": {"mode": "webhook",
                                                                                            "url": "https://x.example/h"}})))
    assert d.json()["result"] == {} and gerufen[0][1] == "/api/assistent/abos/abbestellen"


def test_unbekannte_events_methode():
    v, innen, _ = _vorbau()
    assert asyncio.run(_post(v, _rpc("events/poll"))).json()["error"]["code"] == -32601 and innen.gesehen == []


def test_andere_methoden_unveraendert_durch():
    v, innen, gerufen = _vorbau()
    r = asyncio.run(_post(v, _rpc("tools/list", id_=3)))
    assert r.json()["result"] == {"tools": []} and innen.gesehen[0]["method"] == "tools/list" and gerufen == []


def test_initialize_am_echten_server_meldet_events(monkeypatch):
    # Der Session-Manager laesst run() nur einmal je Instanz zu; der Zustand geht nach dem Test zurueck, damit
    # test_rc_vergleich_7512 in derselben Suite laufen kann (Dev-CI 50351705123).
    monkeypatch.setattr(server.assistent_mcp.session_manager, "_has_started", False)

    async def go():
        async with server.assistent_mcp.session_manager.run():
            r = await _post(server.assistent_app, _rpc("initialize", {
                "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}))
            liste = await _post(server.assistent_app, _rpc("tools/list", id_=2))
            return r, liste
    r, liste = asyncio.run(go())
    d = r.json()
    assert r.status_code == 200 and d["result"]["capabilities"]["events"] == {}
    assert "tools" in d["result"]["capabilities"]
    assert int(r.headers["content-length"]) == len(r.content)
    assert {t["name"] for t in liste.json()["result"]["tools"]} == {"nachrichten_lesen", "nachricht_senden",
                                                                     "agenten_auflisten"}


def test_grosser_koerper_geht_unveraendert_weiter():
    """37880 M5: Die Groessengrenze gilt nur fuer events/*; was groesser ist, liest allein FastMCP."""
    v, innen, gerufen = _vorbau()
    gross = _rpc("events/list", {"_meta": {"x": "y" * ae.KOERPER_MAX}})
    r = asyncio.run(_post(v, gross))
    assert r.status_code == 200 and innen.gesehen[0]["method"] == "events/list" and gerufen == []
