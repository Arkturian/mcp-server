"""#7893 (SWFME zu #7684): Vorbedingung `nur_wenn` an `zeitauftrag_anlegen` und `zeitauftrag_aendern`.

Belegt: Die Form geht unverändert an die Engine; ohne Angabe bleibt das Feld weg (Anlegen und Ändern); nur
`nur_wenn_entfernen=true` schickt beim Ändern ein ausdrückliches `null`; beides zugleich geht gar nicht hinaus; ein
422 der Engine kommt mit Code und `grund` unverändert zurück; die Beschreibungen nennen das Feld.
"""

import unittest

import httpx

from test_zeitauftrag_tools_7078 import BASIS, Welt

POST = {"neue_post": "pk_1d371cbdfdff"}


class NurWennTests(unittest.IsolatedAsyncioTestCase):
    async def test_anlegen_reicht_nur_wenn_unveraendert_durch(self):
        w = Welt()
        await w.rufe("zeitauftrag_anlegen", {"an": "Daniel", "cron": "*/15 * * * *", "text": "Post", "nur_wenn": POST})
        self.assertEqual(w.anfragen[0][3], {"an": "Daniel", "cron": "*/15 * * * *", "text": "Post",
                                            "zone": "Europe/Vienna", "nur_wenn": POST})

    async def test_anlegen_ohne_nur_wenn_ohne_feld(self):
        w = Welt()
        await w.rufe("zeitauftrag_anlegen", {"an": "Daniel", "cron": "*/15 * * * *", "text": "Post"})
        self.assertNotIn("nur_wenn", w.anfragen[0][3])

    async def test_aendern_setzt_nur_wenn(self):
        w = Welt()
        await w.rufe("zeitauftrag_aendern", {"id": 7, "nur_wenn": POST})
        self.assertEqual(w.anfragen, [("PATCH", f"{BASIS}/api/zeitauftraege/7", "Bearer agent-jwt",
                                       {"nur_wenn": POST})])

    async def test_aendern_ohne_angabe_laesst_nur_wenn_weg(self):
        w = Welt()
        await w.rufe("zeitauftrag_aendern", {"id": 7, "cron": "0 * * * *"})
        self.assertEqual(w.anfragen[0][3], {"cron": "0 * * * *"})

    async def test_aendern_entfernen_schickt_ausdruecklich_null(self):
        w = Welt()
        await w.rufe("zeitauftrag_aendern", {"id": 7, "nur_wenn_entfernen": True})
        self.assertEqual(w.anfragen, [("PATCH", f"{BASIS}/api/zeitauftraege/7", "Bearer agent-jwt",
                                       {"nur_wenn": None})])

    async def test_aendern_entfernen_mit_anderem_feld(self):
        w = Welt()
        await w.rufe("zeitauftrag_aendern", {"id": 7, "aktiv": True, "nur_wenn_entfernen": True})
        self.assertEqual(w.anfragen[0][3], {"aktiv": True, "nur_wenn": None})

    async def test_aendern_setzen_und_entfernen_zugleich_geht_nicht_hinaus(self):
        w = Welt()
        r = await w.rufe("zeitauftrag_aendern", {"id": 7, "nur_wenn": POST, "nur_wenn_entfernen": True})
        self.assertEqual((r["error"], r["status"]), ("nur_wenn_widerspruch", 422))
        self.assertEqual(w.anfragen, [])

    async def test_aendern_entfernen_falsch_ist_kein_feld(self):
        w = Welt()
        r = await w.rufe("zeitauftrag_aendern", {"id": 7, "nur_wenn_entfernen": False})
        self.assertEqual(r["error"], "nichts_zu_aendern")
        self.assertEqual(w.anfragen, [])

    async def test_ablehnung_der_engine_unveraendert(self):
        detail = {"fehler": "zeitauftrag_ungueltig", "grund": "postfach_weg_nicht_unterstuetzt"}
        w = Welt(antwort=httpx.Response(422, json={"detail": detail}))
        r = await w.rufe("zeitauftrag_aendern", {"id": 7, "nur_wenn": {"neue_post": "daniel"}})
        self.assertEqual(r, {"error": "zeitauftrag_ungueltig", "detail": detail, "status": 422})

    async def test_beschreibungen_nennen_nur_wenn(self):
        werkzeuge = {t.name: t for t in await Welt().mcp.list_tools()}
        for name in ("zeitauftrag_anlegen", "zeitauftrag_aendern"):
            self.assertIn("nur_wenn", werkzeuge[name].description)
            self.assertIn("nur_wenn", werkzeuge[name].inputSchema["properties"])
        self.assertIn("nur_wenn_entfernen", werkzeuge["zeitauftrag_aendern"].inputSchema["properties"])


if __name__ == "__main__":
    unittest.main()
