"""#7542: Aufträge aus einem Kanal. Methode, Pfad und Rumpf gegen die Routen der project-api; Rechte prüft sie allein."""

import unittest

from mcp.server.fastmcp import FastMCP

from projekt_tools import register_projekt_tools

KANAL, NACHRICHT = "01MA1J2GR34GEC0CZNRC59Q0RX", "01MA5B10JY04J9WEBXMS5Q5ZPM"


class AuftragAusKanalTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls, self.antwort = [], {"ok": True}

        async def transport(method, path, **kwargs):
            self.calls.append((method, path, kwargs))
            return self.antwort

        self.mcp = FastMCP("isolated-projekt-7542")
        register_projekt_tools(self.mcp, transport)

    async def rufe(self, name, args):
        return await self.mcp.call_tool(name, args)

    async def test_herkunft_frist_und_vorgang(self):
        await self.rufe("vorgabe_anlegen", {
            "text": "Titelseiten vergleichen", "umfang": "klein", "kanal": KANAL, "nachricht": NACHRICHT,
            "frist": "2026-12-19T16:00:00+01:00", "vorgang_id": "vorgang-0001"})
        self.assertEqual(self.calls, [("POST", "/api/v1/vorgaben", {"json_body": {
            "text": "Titelseiten vergleichen", "umfang": "klein", "frist": "2026-12-19T16:00:00+01:00",
            "vorgang_id": "vorgang-0001", "herkunft": {"kanal_id": KANAL, "nachricht_id": NACHRICHT}}})])

    async def test_halbe_herkunft_fragt_nicht_an(self):
        for halb in ({"kanal": KANAL}, {"nachricht": NACHRICHT}):
            ergebnis = await self.rufe("vorgabe_anlegen", {"text": "Karte", **halb})
            self.assertIn("herkunft_unvollstaendig", str(ergebnis))
        self.assertEqual(self.calls, [])

    async def test_ohne_kanal_bleibt_der_rumpf_wie_er_war(self):
        await self.rufe("vorgabe_anlegen", {"text": "Echt"})
        self.assertEqual(self.calls, [("POST", "/api/v1/vorgaben", {"json_body": {"text": "Echt"}})])

    async def test_liste_eines_kanals(self):
        self.antwort = [{"id": 7, "titel": "T", "nachricht_id": NACHRICHT, "frist": None, "text": "lang"}]
        mit = str(await self.rufe("vorgaben_liste", {"kanal": KANAL}))
        ohne = str(await self.rufe("vorgaben_liste", {}))
        self.assertEqual([c[2]["params"] for c in self.calls], [{"limit": 30, "kanal": KANAL}, {"limit": 30}])
        self.assertIn(NACHRICHT, mit)
        self.assertNotIn("nachricht_id", ohne)
        self.assertNotIn("lang", mit)

    async def test_zuruecknehmen(self):
        await self.rufe("abnahme_zuruecknehmen", {"vorgabe_id": 55, "stufe": "L1", "text": "Logo fehlt"})
        self.assertEqual(self.calls, [("POST", "/api/v1/vorgaben/55/abnahme/zuruecknehmen",
                                       {"json_body": {"stufe": "L1", "text": "Logo fehlt"}})])


if __name__ == "__main__":
    unittest.main()
