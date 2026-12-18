"""#7534: Fehler der cloud-api gehen an /assistent/ nur als fester Grund hinaus, ohne Adresse und Ausnahmetext.

Am echten Werkzeugaufruf ueber FastMCP (call_tool), Upstream ist eine httpx-Attrappe. Kein Netz."""
import asyncio
import os

import httpx
import pytest

for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

import server  # noqa: E402

ECHT = httpx.AsyncClient


def _upstream(monkeypatch, antwort):
    def h(req):
        if antwort == "netz":
            raise httpx.ConnectError("verbindung weg zu cloud-api.intern.example")
        status, rumpf = antwort
        return httpx.Response(status, json=rumpf) if isinstance(rumpf, dict) else httpx.Response(status, text=rumpf)
    monkeypatch.setattr(server.httpx, "AsyncClient",
                        lambda **kw: ECHT(transport=httpx.MockTransport(h),
                                          **{k: v for k, v in kw.items() if k == "timeout"}))
    monkeypatch.setattr(server, "_caller_auth_headers", lambda: {"Authorization": "Bearer mensch"})


def _aufruf(name, args):
    async def go():
        try:
            r = await server.assistent_mcp.call_tool(name, args)
            return "ok", str(r)
        except Exception as e:  # noqa: BLE001
            return "fehler", str(e)
    return asyncio.run(go())


@pytest.mark.parametrize("antwort,grund", [
    ((403, {"error": "kein_assistent"}), "kein_assistent"),
    ((403, {"error": "nicht_eigener_agent", "grund": "x"}), "nicht_eigener_agent"),
    ((500, "Traceback ... https://cloud-api.intern.example/geheim"), "abgelehnt"),
    ((422, {"error": "Leerzeichen und https://x"}), "abgelehnt"),
    ("netz", "nicht_erreichbar"),
])
@pytest.mark.parametrize("name,args", [("nachrichten_lesen", {}), ("nachricht_senden", {"an": "Cloud", "text": "t"}),
                                       ("agenten_auflisten", {})])
def test_fester_grund_ohne_adresse(monkeypatch, antwort, grund, name, args):
    _upstream(monkeypatch, antwort)
    art, text = _aufruf(name, args)
    assert art == "fehler" and text.endswith(grund), text
    for verboten in ("http", "Upstream", "cloud-api", "intern", "Traceback", "/api/"):
        assert verboten not in text, text


def test_erfolg_unveraendert(monkeypatch):
    _upstream(monkeypatch, (200, {"assistent": "Dot", "nachrichten": []}))
    art, text = _aufruf("nachrichten_lesen", {})
    assert art == "ok" and "Dot" in text
