"""#5803: Google-Drive-Werkzeuge im comm-Server (nur lesend, Transport mit Ausweis des Aufrufers)."""
from __future__ import annotations

import os
import unittest

os.environ.setdefault("MCP_SERVERS", "comm")
from mcp.server.fastmcp import FastMCP  # noqa: E402

import server  # noqa: E402
from google_drive_tools import register_google_drive_tools  # noqa: E402

NAMEN = {"google_drive_liste", "google_drive_datei", "google_drive_freigabe_anfordern"}


class GoogleDriveWerkzeugeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []

        async def transport(method, path, **kwargs):
            self.calls.append((method, path, kwargs))
            return {"ok": True}

        self.mcp = FastMCP("isolated-gdrive")
        register_google_drive_tools(self.mcp, transport)

    async def test_nur_lesende_werkzeuge(self):
        tools = await self.mcp.list_tools()
        self.assertEqual({t.name for t in tools}, NAMEN)

    async def test_pfade(self):
        await self.mcp.call_tool("google_drive_liste", {"source": "tsaier", "ordner": "Meine Ablage/Private Projects/Thea"})
        await self.mcp.call_tool("google_drive_liste", {"source": "tsaier", "ordner_id": "abc", "seite": "n2"})
        await self.mcp.call_tool("google_drive_datei", {"source": "tsaier", "datei_id": "a/b"})
        await self.mcp.call_tool("google_drive_datei", {"source": "tsaier", "datei_id": "d1", "format": "pdf"})
        await self.mcp.call_tool("google_drive_freigabe_anfordern", {"source": "tsaier"})
        self.assertEqual(self.calls, [
            ("GET", "/api/v1/drive/tsaier/liste", {"params": {"anzahl": 100, "ordner": "Meine Ablage/Private Projects/Thea"}}),
            ("GET", "/api/v1/drive/tsaier/liste", {"params": {"anzahl": 100, "ordner_id": "abc", "seite": "n2"}}),
            ("GET", "/api/v1/drive/tsaier/dateien/a%2Fb", {"params": None}),
            ("GET", "/api/v1/drive/tsaier/dateien/d1", {"params": {"format": "pdf"}}),
            ("POST", "/api/v1/drive/tsaier/freigabe", {}),
        ])

    async def test_im_comm_server_mit_ausweis_pflicht(self):
        namen = {t.name for t in await server.comm_mcp.list_tools()}
        self.assertTrue(NAMEN <= namen)
        with self.assertRaises(ValueError):
            await server.call_comm_api_als_aufrufer("GET", "/api/v1/drive/tsaier/liste")


if __name__ == "__main__":
    unittest.main()
