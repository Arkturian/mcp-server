"""#6130 Teil 2: Werkzeug `release_stand` (cloud-MCP) ruft GET /api/release/auslieferung mit genau einer Frage.

Wer lesen darf und was im Index steht, entscheidet die cloud-api; hier nur die Frage und der Durchgriff ueber FastMCP.
"""
from __future__ import annotations

import json
import unittest

from mcp.server.fastmcp import FastMCP

from release_tools import frage, register_release_tools


def _geliefert(ergebnis) -> str:
    inhalt = ergebnis[0] if isinstance(ergebnis, tuple) else ergebnis
    return "".join(getattr(t, "text", "") for t in inhalt)


class Frage(unittest.TestCase):
    def test_genau_eine(self):
        self.assertEqual(frage(pr=812), {"pr": 812})
        self.assertEqual(frage(issue=5081), {"issue": 5081})
        self.assertEqual(frage(sha=" BBBBBBBB "), {"sha": "bbbbbbbb"})
        for falsch in ({}, {"pr": 1, "issue": 2}, {"sha": "zz"}, {"sha": "abc"}, {"pr": -3}):
            with self.assertRaises(ValueError, msg=falsch):
                frage(**falsch)


class Werkzeug(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []

        async def transport(method, path, **kwargs):
            self.calls.append((method, path, kwargs))
            return {"stand": "bekannt", "eintraege": [{"pr": 812}]}
        self.mcp = FastMCP("isolated-release")
        register_release_tools(self.mcp, transport)

    async def test_durchgriff_auf_die_route(self):
        text = _geliefert(await self.mcp.call_tool("release_stand", {"pr": 812}))
        self.assertEqual(json.loads(text)["stand"], "bekannt")
        self.assertEqual(self.calls, [("GET", "/api/release/auslieferung", {"params": {"pr": 812}, "timeout": 30})])

    async def test_falsche_frage_ohne_aufruf(self):
        text = _geliefert(await self.mcp.call_tool("release_stand", {"pr": 812, "issue": 5081}))
        self.assertEqual(json.loads(text)["error"], "frage")
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()


def test_werkzeug_haengt_am_cloud_mcp():
    import asyncio
    import os
    for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
        os.environ.setdefault(_k, "test-only")
    import server
    namen = {t.name for t in asyncio.run(server.cloud_mcp.list_tools())}
    assert "release_stand" in namen
