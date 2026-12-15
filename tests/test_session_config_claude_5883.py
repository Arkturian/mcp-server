"""#5883: session_config über den registrierten MCP-Aufruf bis zum HTTP-Transport."""
import asyncio

import httpx
import pytest


@pytest.fixture
def gateway(monkeypatch):
    for name in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
        monkeypatch.setenv(name, "test-only")
    import server
    return server


def test_schema_und_neustart(gateway):
    werkzeug = next(w for w in asyncio.run(gateway.cloud_mcp.list_tools()) if w.name == "session_config")
    assert "claude_laufart" in werkzeug.inputSchema["properties"]
    assert "claude_laufart" not in werkzeug.inputSchema["required"]
    assert "stream-json" in werkzeug.description and "session_restart" in werkzeug.description


@pytest.mark.parametrize("wert", ["stream-json", "tmux", "knoten"])
def test_laufart_ohne_neustart(gateway, monkeypatch, wert):
    aufrufe = []
    antwort = {"action": "updated", "laufart_wirkt": "beim_neustart",
               "claude_laufart": {"alt": "knoten", "neu": wert}}

    async def patch(methode, pfad, *, json_body):
        aufrufe.append((methode, pfad, json_body))
        return antwort

    monkeypatch.setattr(gateway, "call_cloud_api", patch)
    args = {"session_name": "A/B", "claude_laufart": wert}
    _, daten = asyncio.run(gateway.cloud_mcp.call_tool("session_config", args))
    assert aufrufe == [("PATCH", "/api/sessions/A%2FB/config", {"claude_laufart": wert})]
    assert daten["result"] == antwort


@pytest.mark.parametrize("status,fehler", [(403, "forbidden"), (422, "laufart_nicht_moeglich")])
def test_cloud_fehler_bleibt_erhalten(gateway, monkeypatch, status, fehler):
    async def verweigert(methode, pfad, *, json_body):
        assert json_body == {"claude_laufart": "stream-json"}
        httpx.Response(status, request=httpx.Request(methode, "https://probe.invalid" + pfad),
                       json={"error": fehler}).raise_for_status()

    monkeypatch.setattr(gateway, "call_cloud_api", verweigert)
    args = {"session_name": "Pilot", "claude_laufart": "stream-json", "neu_starten": False}
    _, daten = asyncio.run(gateway.cloud_mcp.call_tool("session_config", args))
    assert daten["result"] == {"status": status, "error": fehler}


def test_kein_neustart_mit_claude_laufart(gateway, monkeypatch):
    async def kein_aufruf(*args, **kwargs):
        pytest.fail("keine Änderung bei einer widersprüchlichen Neustartanforderung")

    monkeypatch.setattr(gateway, "call_cloud_api", kein_aufruf)
    args = {"session_name": "Pilot", "claude_laufart": "tmux", "codex_laufart": "knoten", "neu_starten": True}
    _, daten = asyncio.run(gateway.cloud_mcp.call_tool("session_config", args))
    assert daten["result"]["error"] == "neu_starten_nur_mit_codex_laufart"
