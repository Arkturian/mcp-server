"""#8605, #7532, #7533: Was ein Agent im Auftrag seines Menschen tut: am Board zeichnen dürfen, sagen, was auf ihn
wartet, und seinen Space umbenennen. Geprüft wird der echte Aufrufpfad gegen die Route der project-api; die Rechte
prüft weiter allein sie."""

import unittest

from mcp.server.fastmcp import FastMCP

from projekt_tools import register_projekt_tools

SPACES = [{"id": 0, "name": "Allgemein"}, {"id": 1, "name": "INSECTA"}]


class ImAuftragTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []

        async def transport(method, path, **kwargs):
            self.calls.append((method, path, kwargs))
            if (method, path) == ("GET", "/api/v1/spaces"):
                return SPACES + ([{"id": 9, "name": "Alt"}] if kwargs.get("params") else [])
            return {"ok": True}

        self.mcp = FastMCP("isolated-projekt-8605")
        register_projekt_tools(self.mcp, transport)

    async def rufe(self, name, args):
        ergebnis = await self.mcp.call_tool(name, args)
        return ergebnis, [c for c in self.calls if c[1] != "/api/v1/spaces"]

    async def test_auf_das_wort_des_menschen_ohne_paket(self):
        for space in ("INSECTA", 1, "1"):
            self.calls.clear()
            _, rufe = await self.rufe("board_freigabe", {"space": space, "agent": "INSECTA"})
            self.assertEqual(rufe, [("POST", "/api/v1/spaces/1/board/agenten",
                                     {"json_body": {"agent": "INSECTA", "recht": "write"}})])

    async def test_beleg_geht_mit_und_steht_als_pflicht_im_werkzeug(self):
        beleg = "26.12. im Portal, „zeichne das auf das Board“"
        _, rufe = await self.rufe("board_freigabe", {"space": 1, "agent": "INSECTA", "beleg": beleg})
        self.assertEqual(rufe, [("POST", "/api/v1/spaces/1/board/agenten",
                                 {"json_body": {"agent": "INSECTA", "recht": "write", "beleg": beleg}})])
        werkzeug = next(t for t in await self.mcp.list_tools() if t.name == "board_freigabe")
        self.assertIn("`beleg` ist dabei Pflicht", werkzeug.description)
        self.assertIn("beleg", werkzeug.inputSchema["properties"])

    async def test_als_schritt_eines_projekts_mit_paket(self):
        _, rufe = await self.rufe("board_freigabe", {"space": 1, "agent": "Playwright", "paket": "6465/I7", "recht": "read"})
        self.assertEqual(rufe, [("POST", "/api/v1/spaces/1/board/agenten",
                                 {"json_body": {"agent": "Playwright", "recht": "read", "paket": "6465/I7"}})])

    async def test_entziehen_mit_und_ohne_paket(self):
        await self.rufe("board_freigabe", {"space": 1, "agent": "Project Manager", "entziehen": True})
        _, rufe = await self.rufe("board_freigabe", {"space": 1, "agent": "Playwright", "paket": "6465/I7", "entziehen": True})
        self.assertEqual(rufe, [
            ("DELETE", "/api/v1/spaces/1/board/agenten/Project%20Manager", {"params": {}}),
            ("DELETE", "/api/v1/spaces/1/board/agenten/Playwright", {"params": {"paket": "6465/I7"}})])

    async def test_unbekannter_space_ohne_anfrage(self):
        for name, args in (("board_freigabe", {"space": "Garten", "agent": "INSECTA"}), ("board_agenten", {"space": "Garten"}),
                           ("space_aendern", {"space": "Garten", "name": "x"})):
            ergebnis, rufe = await self.rufe(name, args)
            self.assertIn("space_unbekannt", str(ergebnis))
            self.assertEqual(rufe, [])

    async def test_wer_gerade_zeichnen_darf(self):
        _, rufe = await self.rufe("board_agenten", {"space": "INSECTA"})
        self.assertEqual(rufe, [("GET", "/api/v1/spaces/1/board/agenten", {})])

    async def test_wartet_auf_mich(self):
        await self.rufe("wartet_auf_mich", {})
        _, rufe = await self.rufe("wartet_auf_mich", {"abnahmen": True})
        self.assertEqual(rufe, [("GET", "/api/v1/projekt/wartet-auf-mich", {"params": {}}),
                                ("GET", "/api/v1/projekt/wartet-auf-mich", {"params": {"mit": "abnahme"}})])

    async def test_space_umbenennen_archivieren_und_zurueckholen(self):
        await self.rufe("space_aendern", {"space": "INSECTA", "name": "Sensor"})
        await self.rufe("space_aendern", {"space": "1", "archiviert": True})
        _, rufe = await self.rufe("space_aendern", {"space": "Alt", "archiviert": False})
        self.assertEqual(rufe, [("PATCH", "/api/v1/spaces/1", {"json_body": {"name": "Sensor"}}),
                                ("PATCH", "/api/v1/spaces/1", {"json_body": {"archiviert": True}}),
                                ("PATCH", "/api/v1/spaces/9", {"json_body": {"archiviert": False}})])
        ergebnis, danach = await self.rufe("space_aendern", {"space": "INSECTA"})
        self.assertIn("nichts_zu_aendern", str(ergebnis))
        self.assertEqual(len(danach), 3)

    async def test_die_regel_steht_im_werkzeug(self):
        werkzeuge = {t.name: t.description for t in await self.mcp.list_tools()}
        for name in ("board_freigabe", "wartet_auf_mich"):
            self.assertIn("begonnen", werkzeuge[name])
            self.assertIn("Nicht umgehen" if name == "wartet_auf_mich" else "nicht umgehen", werkzeuge[name])


if __name__ == "__main__":
    unittest.main()
