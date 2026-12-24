"""#8322: Werkzeuge für Mails ohne Entwurfskarte. Pfad, Methode und Körper wie in comm-api `/api/v1/selbstversand`;
am echten comm-Server angemeldet, ohne Ausweis des Aufrufers geht keine Anfrage hinaus."""
from __future__ import annotations

import os
import unittest
from unittest.mock import AsyncMock, patch

os.environ.setdefault("MCP_SERVERS", "comm")
from mcp.server.fastmcp import FastMCP  # noqa: E402

import server  # noqa: E402
from selbstversand_tools import register_selbstversand_tools  # noqa: E402

API = "/api/v1/selbstversand"


class SelbstversandWerkzeugeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []

        async def transport(method, path, **kwargs):
            self.calls.append((method, path, kwargs))
            return {"ok": True}

        self.mcp = FastMCP("isolated-selbstversand")
        register_selbstversand_tools(self.mcp, transport)

    async def test_mail_und_antwort(self):
        await self.mcp.call_tool("mail_ohne_karte", {"quelle": "bus", "an": "a@x.example", "betreff": "B", "text": "T",
                                                     "fundstelle": "https://x.example"})
        await self.mcp.call_tool("mail_ohne_karte", {"quelle": "b/s", "antwort_auf": "<1@x.example>", "betreff": "B",
                                                     "text": "T"})
        self.assertEqual(self.calls, [
            ("POST", f"{API}/bus/mails", {"json_body": {"an": "a@x.example", "betreff": "B", "text": "T",
                                                        "fundstelle": "https://x.example"}}),
            ("POST", f"{API}/b%2Fs/mails", {"json_body": {"antwort_auf": "<1@x.example>", "betreff": "B", "text": "T"}}),
        ])

    async def test_regel(self):
        for args in ({}, {"aktion": "sperren", "adresse": "a@x.example", "grund": "will nicht"},
                     {"aktion": "anhalten", "grund": "Beschwerde"}, {"aktion": "fortsetzen", "grund": "geklärt"}):
            await self.mcp.call_tool("mail_ohne_karte_regel", {"quelle": "bus", **args})
        self.assertEqual(self.calls, [
            ("GET", f"{API}/bus", {}),
            ("POST", f"{API}/bus/sperren", {"json_body": {"grund": "will nicht", "adresse": "a@x.example"}}),
            ("POST", f"{API}/bus/anhalten", {"json_body": {"grund": "Beschwerde"}}),
            ("POST", f"{API}/bus/fortsetzen", {"json_body": {"grund": "geklärt"}}),
        ])

    async def test_falsche_angaben_senden_nichts(self):
        for name, args in (
            ("mail_ohne_karte", {"quelle": "bus", "betreff": "B", "text": "T"}),
            ("mail_ohne_karte", {"quelle": "bus", "betreff": "B", "text": "T", "an": "a@x.example",
                                 "antwort_auf": "<1@x.example>"}),
            ("mail_ohne_karte", {"quelle": " ", "betreff": "B", "text": "T", "an": "a@x.example"}),
            ("mail_ohne_karte_regel", {"quelle": "bus", "aktion": "entsperren"}),
        ):
            with self.assertRaises(Exception):
                await self.mcp.call_tool(name, args)
        self.assertEqual(self.calls, [])

    async def test_am_server_angemeldet_und_nur_mit_ausweis(self):
        namen = {t.name for t in await server.comm_mcp.list_tools()}
        self.assertLessEqual({"mail_ohne_karte", "mail_ohne_karte_regel"}, namen)
        with patch("auth.current_caller_jwt", return_value=""), \
                patch.object(server, "call_comm_api", new=AsyncMock()) as ruf:
            with self.assertRaises(Exception):
                await server.comm_mcp.call_tool("mail_ohne_karte_regel", {"quelle": "bus"})
            ruf.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
