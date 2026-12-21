"""#4647 (Cloud-Operator, Kommentar 40290): INFO fremder Logger füllte das Journal am Hub.

Nach dem Laden von `server`, wie im Dienst, schreiben `httpx`, `mcp.server.lowlevel.server` und
`mcp.server.streamable_http*` nur noch ab WARNING. Die eigenen Logger bleiben bei INFO. Die Stufen halten auch nach dem
Aufbau einer FastMCP-Instanz und nach der Logging-Einrichtung von uvicorn. Gegenprobe: am alten Stand schreiben die
fremden Logger INFO.
"""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import unittest

WURZEL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Eigener Prozess: andere Tests setzen Logger-Stufen (caplog, Neuladen von `auth`); geprüft wird der Stand wie im Dienst.
_CODE = r"""
import json, logging, os
os.environ.setdefault("MCP_SERVERS", "ai")
import server
from mcp.server.fastmcp import FastMCP
FastMCP(name="probe-4647", log_level="INFO")       # wie jede Instanz in server.py
import uvicorn
uvicorn.Config(app=server.app, log_level="info")   # richtet wie `uvicorn server:app` das Logging von uvicorn ein
namen = ["httpx", "mcp.server.lowlevel.server", "mcp.server.streamable_http", "mcp.server.streamable_http_manager",
         "arkturian-mcp", "mcp-auth", "mcp-aufrufe", "mcp-passthrough"]
print(json.dumps({n: [logging.getLogger(n).isEnabledFor(logging.INFO),
                      logging.getLogger(n).isEnabledFor(logging.WARNING)] for n in namen}))
"""


class LogStufenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        r = subprocess.run([sys.executable, "-c", _CODE], cwd=WURZEL, capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            raise AssertionError(r.stderr[-1500:])
        import json
        cls.stufen = json.loads(r.stdout.strip().splitlines()[-1])

    def test_fremde_logger_nur_ab_warning(self):
        for name in ("httpx", "mcp.server.lowlevel.server", "mcp.server.streamable_http",
                     "mcp.server.streamable_http_manager"):
            self.assertEqual(self.stufen[name], [False, True], name)

    def test_eigene_logger_bleiben_bei_info(self):
        for name in ("arkturian-mcp", "mcp-auth", "mcp-aufrufe", "mcp-passthrough"):
            self.assertEqual(self.stufen[name], [True, True], name)

    def test_einrichten_mehrfach(self):
        import log_stufen
        log_stufen.einrichten()
        log_stufen.einrichten()
        for name in log_stufen.LEISE:
            self.assertEqual(logging.getLogger(name).level, logging.WARNING, name)


if __name__ == "__main__":
    unittest.main()
