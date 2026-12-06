"""MCP-Werkzeuge der drive-api (#5242): Namen, Weitergabe an die drive-api, Kennung im Pfad."""

import unittest

from mcp.server.fastmcp import FastMCP

from drive_tools import register_drive_tools


class DriveToolsTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []
        self.geholt = []

        async def transport(method, path, **kwargs):
            self.calls.append((method, path, kwargs))
            return {"ok": True}

        async def holen(kennung):
            self.geholt.append(kennung)
            return {"storage_id": 1}

        self.mcp = FastMCP("isolated-drive")
        register_drive_tools(self.mcp, transport, holen)

    async def rufe(self, name, args):
        return await self.mcp.call_tool(name, args)

    async def test_werkzeuge(self):
        names = {t.name for t in await self.mcp.list_tools()}
        self.assertEqual(names, {"drive_bereiche", "drive_suchen", "drive_eintrag", "drive_ordner_anlegen",
                                 "drive_ablegen", "drive_holen"})

    async def test_schreibende_werkzeuge_nennen_den_menschen(self):
        tools = {t.name: t for t in await self.mcp.list_tools()}
        for name in ("drive_ordner_anlegen", "drive_ablegen"):
            self.assertIn("im Namen des Menschen", tools[name].description, name)
            self.assertIn("keine_vollmacht", tools[name].description, name)

    async def test_ablegen_geht_unveraendert_an_die_drive_api(self):
        await self.rufe("drive_ablegen", {"storage_id": 138913, "bereich": "a$b", "pfad": "x/y",
                                          "name": "d.pdf", "ordner_anlegen": True})
        self.assertEqual(self.calls, [("POST", "/api/v1/ablegen", {"json_body": {
            "storage_id": 138913, "bereich": "a$b", "pfad": "x/y", "name": "d.pdf", "ordner_anlegen": True}})])

    async def test_ablegen_ohne_leere_felder(self):
        await self.rufe("drive_ablegen", {"storage_id": 1, "ziel": "a$b!c"})
        self.assertEqual(self.calls[0][2]["json_body"],
                         {"storage_id": 1, "ziel": "a$b!c", "pfad": "", "ordner_anlegen": False})

    async def test_kennung_bleibt_im_pfad_lesbar(self):
        await self.rufe("drive_eintrag", {"kennung": "7ae5$ecc7!f180"})
        self.assertEqual(self.calls, [("GET", "/api/v1/eintraege/7ae5$ecc7!f180", {})])

    async def test_kennung_mit_schraegstrich_wird_kodiert(self):
        await self.rufe("drive_eintrag", {"kennung": "a/../b"})
        self.assertEqual(self.calls[0][1], "/api/v1/eintraege/a%2F..%2Fb")

    async def test_suchen(self):
        await self.rufe("drive_suchen", {"text": "Meetings", "nur_ordner": True})
        self.assertEqual(self.calls, [("GET", "/api/v1/suchen", {"params": {"q": "Meetings", "nur_ordner": "true"}})])

    async def test_ordner_anlegen(self):
        await self.rufe("drive_ordner_anlegen", {"pfad": "00_Admin/Neu", "bereich": "a$b"})
        self.assertEqual(self.calls, [("POST", "/api/v1/ordner", {"json_body": {"bereich": "a$b",
                                                                                "pfad": "00_Admin/Neu"}})])

    async def test_holen(self):
        await self.rufe("drive_holen", {"kennung": "a$b!c"})
        self.assertEqual(self.geholt, ["a$b!c"])


if __name__ == "__main__":
    unittest.main()
