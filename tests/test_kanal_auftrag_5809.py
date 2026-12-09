"""#5809: kanal_anlegen und kanal_mitglieder handeln im Auftrag des Menschen im Zug.

Die Werkzeuge schicken den Kopf `X-Auftrag: mensch-im-zug` mit; ob das geht, entscheidet allein die content-api
(Recht `content:kanal:verwalten`, Auftrag im Zug, Besitzer, Superadmin). Der Ausweis bleibt der des Agenten.
"""
from __future__ import annotations

import asyncio
import json
import os
import unittest
from unittest.mock import AsyncMock, patch

os.environ.setdefault("MCP_SERVERS", "content")
from mcp.server.fastmcp import FastMCP  # noqa: E402

import auth  # noqa: E402
import server  # noqa: E402
from kanal_tools import register_kanal_tools  # noqa: E402

K = "01JKANAL000000000000000001"
A = "11111111-1111-4111-8111-111111111111"
B = "22222222-2222-4222-8222-222222222222"
KOPF = {"X-Auftrag": "mensch-im-zug"}


class KanalAuftragWerkzeugeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []

        async def transport(method, path, **kwargs):
            self.calls.append((method, path, kwargs))
            if method == "POST" and path.endswith("/mitglieder"):
                return {"hinzu": [B], "schon_da": [A]}
            return {} if method == "DELETE" else {"id": K}

        self.mcp = FastMCP("isolated-kanal-auftrag")
        register_kanal_tools(self.mcp, transport)

    async def test_anlegen_im_auftrag(self):
        await self.mcp.call_tool("kanal_anlegen", {"name": "3DNerds", "mitglieder": [A, B, A, "agent:OGDEN"],
                                                   "mandant": "edera"})
        self.assertEqual(self.calls, [("POST", "/api/v1/kanaele", {"json_body": {
            "art": "team", "name": "3DNerds", "mandant": "edera",
            "mitglieder": [{"principal": A}, {"principal": B}, {"principal": "agent:OGDEN"}]}, "headers": KOPF})])

    async def test_anlegen_ohne_angaben_nur_team_und_name(self):
        await self.mcp.call_tool("kanal_anlegen", {"name": "INSECTA"})
        self.assertEqual(self.calls, [("POST", "/api/v1/kanaele", {
            "json_body": {"art": "team", "name": "INSECTA", "mitglieder": []}, "headers": KOPF})])

    async def test_mitglieder_erst_hinzu_dann_weg(self):
        antwort = await self.mcp.call_tool("kanal_mitglieder", {"kanal_id": K, "hinzu": [A, B],
                                                                "weg": ["agent:Content", A]})
        if isinstance(antwort, tuple):          # je nach Version (content, structured) oder nur content
            antwort = antwort[0]
        self.assertEqual(self.calls, [
            ("POST", f"/api/v1/kanaele/{K}/mitglieder",
             {"json_body": {"mitglieder": [{"principal": A}, {"principal": B}]}, "headers": KOPF}),
            ("DELETE", f"/api/v1/kanaele/{K}/mitglieder/agent%3AContent", {"headers": KOPF}),
            ("DELETE", f"/api/v1/kanaele/{K}/mitglieder/{A}", {"headers": KOPF}),
        ])
        self.assertEqual(json.loads(antwort[0].text), {"hinzu": [B], "schon_da": [A], "entfernt": ["agent:Content", A]})

    async def test_mitglieder_nur_weg(self):
        await self.mcp.call_tool("kanal_mitglieder", {"kanal_id": K, "weg": [B]})
        self.assertEqual(self.calls, [("DELETE", f"/api/v1/kanaele/{K}/mitglieder/{B}", {"headers": KOPF})])

    async def test_ohne_angaben_keine_anfrage(self):
        for args in ({"kanal_id": K}, {"kanal_id": K, "hinzu": [], "weg": []}, {"kanal_id": K, "hinzu": [" "]}):
            with self.assertRaises(Exception):
                await self.mcp.call_tool("kanal_mitglieder", args)
        with self.assertRaises(Exception):
            await self.mcp.call_tool("kanal_mitglieder", {"kanal_id": "", "hinzu": [A]})
        self.assertEqual(self.calls, [])

    async def test_zu_viele_auf_einmal(self):
        with self.assertRaises(Exception):
            await self.mcp.call_tool("kanal_anlegen", {"name": "X", "mitglieder": [f"agent:A{i}" for i in range(1001)]})
        self.assertEqual(self.calls, [])

    async def test_fehler_hoert_auf(self):
        async def transport(method, path, **kwargs):
            self.calls.append((method, path))
            if method == "DELETE" and path.endswith(A):
                raise RuntimeError("403 nur_besitzer")
            return {}
        mcp = FastMCP("isolated-kanal-auftrag-fehler")
        register_kanal_tools(mcp, transport)
        with self.assertRaises(Exception):
            await mcp.call_tool("kanal_mitglieder", {"kanal_id": K, "weg": [A, B]})
        self.assertEqual(self.calls, [("DELETE", f"/api/v1/kanaele/{K}/mitglieder/{A}")])


class KanalAuftragTransportTests(unittest.TestCase):
    def test_kopf_ergaenzt_den_ausweis_ersetzt_ihn_nie(self):
        with patch.object(auth, "current_caller_jwt", return_value="jwt-cloud"), \
             patch.object(auth, "current_caller_agent_name", return_value="Cloud"), \
             patch.object(auth, "current_caller_verified_agent", return_value="Cloud"), \
             patch.object(server, "_fetch_json", new=AsyncMock(return_value={})) as f:
            asyncio.run(server.call_kanal_api("POST", "/api/v1/kanaele", json_body={},
                                              headers={**KOPF, "Authorization": "Bearer fremd"}))
        h = f.call_args.kwargs["headers"]
        self.assertEqual(h["Authorization"], "Bearer jwt-cloud")
        self.assertEqual(h["X-Auftrag"], "mensch-im-zug")

    def test_ohne_ausweis_auch_mit_kopf_keine_anfrage(self):
        with patch.object(auth, "current_caller_jwt", return_value=None), \
             patch.object(auth, "current_caller_agent_name", return_value=None), \
             patch.object(auth, "current_caller_verified_agent", return_value=None), \
             patch.object(server, "_fetch_json", new=AsyncMock(return_value={})) as f:
            with self.assertRaises(ValueError):
                asyncio.run(server.call_kanal_api("POST", "/api/v1/kanaele", json_body={}, headers=KOPF))
        f.assert_not_called()


if __name__ == "__main__":
    unittest.main()
