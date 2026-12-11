"""#6215: Das Log-MCP startet mit dem Gateway.

Befund 11.12.2026 am Hub: Seit `log` in MCP_SERVERS steht (07:13Z), haengt das Gateway den Server unter /log/
ein, aber jeder POST endet mit 500 ("Task group is not initialized. Make sure to use run()."). `startup()` startet
nur die Sitzungsverwalter aus `_all_mcps()`, und dort fehlte `log`. Andere Server ueber dasselbe Gateway gingen.

Gegenprobe: Am alten Stand fehlt log_mcp in `_all_mcps()`, und initialize auf die eingehaengte App gibt 500.
"""
import asyncio
import json
import os

for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

import server  # noqa: E402
from test_ohne_get_strom_4646 import _POST_KOPF, _anfrage, _rpc  # noqa: E402


def test_jeder_server_des_gateways_steht_in_der_startliste():
    """Jeder FastMCP-Server, den server.py anlegt, wird beim Start auch gestartet. Unabhaengig von MCP_SERVERS."""
    angelegt = {id(v): k for k, v in vars(server).items() if isinstance(v, server._GatewayFastMCP)}
    gestartet = {id(m) for _n, _s, m in server._all_mcps()}
    fehlt = sorted(name for i, name in angelegt.items() if i not in gestartet)
    assert fehlt == [], fehlt


def test_log_antwortet_nach_dem_start(monkeypatch):
    """Echter Start (`startup()`) nur mit log, dann initialize auf genau die App, die das Gateway unter /log/
    einhaengt: 200 mit dem Servernamen statt 500."""
    monkeypatch.setattr(server, "ENABLED_MCPS", {"log"})
    monkeypatch.setattr(server, "_started_mcps", [])

    async def go():
        await server.startup()
        try:
            return [n for n, _s in server._started_mcps], await _anfrage(
                server.log_app, "POST", "/", _POST_KOPF, _rpc("initialize", {
                    "protocolVersion": "2025-06-18", "capabilities": {},
                    "clientInfo": {"name": "t", "version": "1"}}), ganz=True)
        finally:
            await server.shutdown()
    gestartet, (status, _koepfe, rumpf) = asyncio.run(go())
    assert status == 200, (status, rumpf[:200])
    assert gestartet == ["log"]
    daten = [z[len("data:"):] for z in rumpf.decode().splitlines() if z.startswith("data:")]  # log antwortet als SSE
    assert json.loads(daten[0])["result"]["serverInfo"]["name"] == "log-api"
