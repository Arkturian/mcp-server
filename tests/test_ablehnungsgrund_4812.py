"""#4812: Der Ablehnungsgrund der cloud-api kommt bei den Sitzungswerkzeugen an (Nachzug zu #4712 N1).

`_cloud_antwort` fing `httpx.HTTPStatusError`, aber `call_cloud_api` -> `_fetch_json` wirft bei 4xx/5xx
`RuntimeError("Upstream 403 ...")` mit der httpx-Antwort nur als Ursache. Der Grund kam deshalb nie als
`{status, ...}` an, und Zweige wie der stop-work-Rueckfall (404/405 auf aelteren Knoten) liefen nie.
Hier laeuft der echte Weg `_cloud_antwort` -> `call_cloud_api` -> `_fetch_json`; nur das Netz ist eine
httpx-MockTransport-Attrappe.
"""
import asyncio
import os

import httpx
import pytest

for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

import auth  # noqa: E402
import server  # noqa: E402

ECHT = httpx.AsyncClient


@pytest.fixture
def netz(monkeypatch):
    """Antwort der cloud-api je Aufruf; der echte httpx.AsyncClient mit MockTransport darunter."""
    stand = {"status": 200, "rumpf": {"ok": True}, "text": None, "fehler": None, "pfade": []}

    def h(req):
        stand["pfade"].append((req.method, req.url.path))
        if stand["fehler"]:
            raise stand["fehler"]
        if stand["text"] is not None:
            return httpx.Response(stand["status"], text=stand["text"])
        return httpx.Response(stand["status"], json=stand["rumpf"])

    monkeypatch.setattr(server.httpx, "AsyncClient",
                        lambda **kw: ECHT(transport=httpx.MockTransport(h), **{k: v for k, v in kw.items()
                                                                                if k == "timeout"}))
    t = auth._current_agent_name.set("Cloud-worker2"), auth._current_is_agent.set(True)
    yield stand
    auth._current_agent_name.reset(t[0])
    auth._current_is_agent.reset(t[1])


def test_ablehnung_kommt_als_status_und_grund(netz):
    """Gegenprobe: am alten Stand wirft _cloud_antwort RuntimeError("Upstream 403 ...")."""
    netz.update(status=403, rumpf={"error": "recht_fehlt"})
    aus = asyncio.run(server._cloud_antwort("POST", "/api/sessions/X/restart"))
    assert aus == {"status": 403, "error": "recht_fehlt"}
    assert netz["pfade"] == [("POST", "/api/sessions/X/restart")]


def test_ablehnung_ohne_json_rumpf(netz):
    netz.update(status=502, text="Bad Gateway")
    assert asyncio.run(server._cloud_antwort("GET", "/api/sessions/X")) == {"status": 502, "error": "Bad Gateway"}


def test_erfolg_unveraendert(netz):
    assert asyncio.run(server._cloud_antwort("GET", "/api/sessions/X")) == {"ok": True}


def test_netzfehler_bleibt_ausnahme(netz):
    """Kein HTTP-Status: keine Antwort erfinden, die Ausnahme geht weiter."""
    netz["fehler"] = httpx.ConnectError("weg")
    with pytest.raises(Exception):
        asyncio.run(server._cloud_antwort("GET", "/api/sessions/X"))


def test_stop_work_rueckfall_auf_aelterem_knoten_laeuft(netz):
    """Der Zweig in _verwaltung lief im Betrieb nie (Issue: Zeile ~14005)."""
    netz.update(status=405, rumpf={"detail": "Method Not Allowed"})
    aus = asyncio.run(server._verwaltung("POST", "Lab-A", "stop-work"))
    assert aus["status"] == 405 and "kennt stop-work noch nicht" in aus["hinweis"]
