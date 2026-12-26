"""#7530: Canvas-Handlungen, die bis 18.12.2026 kein Werkzeug hatten (Alex: „Gibt es für die Projekt api auch alles
als mcp?“). Jeder Fall prüft den echten Aufrufpfad des Werkzeugs gegen die Route der project-api (main 3a40826):
Methode, Pfad und Rumpf. Die Rechte prüft weiter allein die project-api."""

import unittest

from mcp.server.fastmcp import FastMCP

from projekt_tools import register_projekt_tools

VORGABE = ("GET", "/api/v1/vorgaben/55")
SPACES = ("GET", "/api/v1/spaces")


class NachgezogeneWerkzeugeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []
        self.antworten = {
            VORGABE: {"id": 55, "status": "ausfuehrung", "projekt_post_id": 7000, "aktuelle_version": 3},
            SPACES: [{"id": 0, "name": "Allgemein"}, {"id": 4, "name": "Kundenportal"}],
        }

        async def transport(method, path, **kwargs):
            self.calls.append((method, path, kwargs))
            return self.antworten.get((method, path), {"ok": True})

        self.mcp = FastMCP("isolated-projekt-7530")
        register_projekt_tools(self.mcp, transport)

    async def rufe(self, name, args):
        return await self.mcp.call_tool(name, args)

    def ohne_lesen(self):
        """Die Aufrufe ohne das Nachschlagen von Vorgabe und Spaces."""
        return [c for c in self.calls if (c[0], c[1]) not in (VORGABE, SPACES)]

    # Statements im Space ------------------------------------------------------------------------------------

    async def test_idee_starten_ohne_analyse(self):
        await self.rufe("idee_starten", {"vorgabe_id": 55})
        self.assertEqual(self.calls, [("POST", "/api/v1/vorgaben/55/starten", {"json_body": {}})])

    async def test_idee_starten_mit_analyse_skizze_und_anhang(self):
        await self.rufe("idee_starten", {"vorgabe_id": 55, "analyse_partner": ["Cloud", "Comm"],
                                         "befund": "reihum", "skizzieren": True, "umfang": "klein",
                                         "anhaenge": [142713]})
        self.assertEqual(self.calls, [("POST", "/api/v1/vorgaben/55/starten", {"json_body": {
            "umfang": "klein", "planen": False, "anhaenge": [142713],
            "analyse": {"partner": ["Cloud", "Comm"], "fragen": [], "befund": "reihum"}}})])

    async def test_idee_starten_befund_ohne_analyse_ohne_anfrage(self):
        ergebnis = await self.rufe("idee_starten", {"vorgabe_id": 55, "befund": "reihum"})
        self.assertIn("befund_ohne_analyse", str(ergebnis))
        self.assertEqual(self.calls, [])

    async def test_idee_aendern_schickt_nur_genannte_felder(self):
        await self.rufe("idee_aendern", {"vorgabe_id": 55, "titel": "Kontakte prüfen", "ziel": "Liste sauber"})
        self.assertEqual(self.calls, [("PUT", "/api/v1/vorgaben/55/text",
                                       {"json_body": {"titel": "Kontakte prüfen", "ziel": "Liste sauber"}})])

    async def test_idee_verbessern_ist_der_knopf(self):
        await self.rufe("idee_aendern", {"vorgabe_id": 55, "verbessern": True})
        self.assertEqual(self.calls, [("POST", "/api/v1/vorgaben/55/schaerfen", {"json_body": {}})])

    async def test_idee_verbessern_nicht_mit_feldern(self):
        ergebnis = await self.rufe("idee_aendern", {"vorgabe_id": 55, "verbessern": True, "text": "neu"})
        self.assertIn("verbessern_allein", str(ergebnis))
        self.assertEqual(self.calls, [])

    async def test_idee_aendern_ohne_feld(self):
        ergebnis = await self.rufe("idee_aendern", {"vorgabe_id": 55})
        self.assertIn("nichts_zu_aendern", str(ergebnis))
        self.assertEqual(self.calls, [])

    async def test_karte_verschieben_nach_name(self):
        await self.rufe("karte_verschieben", {"vorgabe_id": 55, "space": " kundenportal "})
        self.assertEqual(self.ohne_lesen(), [("PUT", "/api/v1/vorgaben/55/space", {"json_body": {"space_id": 4}})])

    async def test_karte_verschieben_nach_allgemein(self):
        await self.rufe("karte_verschieben", {"vorgabe_id": 55, "space": "0"})
        self.assertEqual(self.ohne_lesen(), [("PUT", "/api/v1/vorgaben/55/space", {"json_body": {"space_id": 0}})])

    async def test_karte_verschieben_unbekannter_space(self):
        ergebnis = await self.rufe("karte_verschieben", {"vorgabe_id": 55, "space": "Gibtsnicht"})
        self.assertIn("space_unbekannt", str(ergebnis))
        self.assertEqual(self.ohne_lesen(), [])

    # Spaces -------------------------------------------------------------------------------------------------

    async def test_space_anlegen(self):
        await self.rufe("space_anlegen", {"name": "Förderantrag"})
        self.assertEqual(self.calls, [("POST", "/api/v1/spaces", {"json_body": {"name": "Förderantrag"}})])

    async def test_space_mitglieder_lesen(self):
        await self.rufe("space_mitglieder", {"space": "Kundenportal"})
        self.assertEqual(self.ohne_lesen(), [("GET", "/api/v1/spaces/4/mitglieder", {})])

    async def test_space_mitglieder_ersetzen(self):
        await self.rufe("space_mitglieder", {"space": "4", "emails": [" a@example.org", "b@example.org"]})
        self.assertEqual(self.ohne_lesen(), [("PUT", "/api/v1/spaces/4/mitglieder",
                                              {"json_body": {"emails": ["a@example.org", "b@example.org"]}})])

    async def test_space_mitglieder_als_zustaendiger_eines_pakets(self):
        """#8688: Das Paket mit offenem Tor steht im Rumpf; geprüft wird es in der project-api."""
        await self.rufe("space_mitglieder", {"space": "4", "emails": ["a@example.org"], "paket": "7787/I11"})
        self.assertEqual(self.ohne_lesen(), [("PUT", "/api/v1/spaces/4/mitglieder",
                                              {"json_body": {"emails": ["a@example.org"], "paket": "7787/I11"}})])

    async def test_space_mitglieder_leeren(self):
        await self.rufe("space_mitglieder", {"space": "4", "emails": []})
        self.assertEqual(self.ohne_lesen(), [("PUT", "/api/v1/spaces/4/mitglieder", {"json_body": {"emails": []}})])

    # Laufendes Projekt --------------------------------------------------------------------------------------

    async def test_problem_melden(self):
        await self.rufe("problem_melden", {"vorgabe_id": 55, "text": "Die Seite lädt nicht", "anhaenge": [9]})
        self.assertEqual(self.calls, [("POST", "/api/v1/vorgaben/55/problem",
                                       {"json_body": {"text": "Die Seite lädt nicht", "anhaenge": [9]}})])

    async def test_analyse_hinweis(self):
        await self.rufe("analyse_hinweis", {"vorgabe_id": 55, "text": "Bitte auch P3 ansehen"})
        self.assertEqual(self.calls, [("POST", "/api/v1/vorgaben/55/analyse/hinweis",
                                       {"json_body": {"text": "Bitte auch P3 ansehen", "anhaenge": []}})])

    async def test_projekt_bericht(self):
        await self.rufe("projekt_bericht", {"vorgabe_id": 55})
        self.assertEqual(self.ohne_lesen(), [("GET", "/api/v1/projekt/projekte/7000/bericht", {})])

    async def test_projekt_bericht_ohne_kurzfassung(self):
        """Die Kurzfassung liest nur der freigebende Mensch selbst (#4464, live 403 nur_freigeber für jeden Agenten):
        das Werkzeug bietet sie nicht an."""
        werkzeuge = {t.name: t for t in await self.mcp.list_tools()}
        self.assertNotIn("kurzfassung", werkzeuge["projekt_bericht"].inputSchema.get("properties", {}))

    async def test_paketschluessel_je_teil_kodiert(self):
        self.antworten[("GET", "/api/v1/projekt/projekte/7000")] = {
            "aufgaben": [{"plan": "I2", "schluessel": "7000/t a?b"}]}
        await self.rufe("paket_verlauf", {"vorgabe_id": 55, "paket": "I2", "zeitleiste": True})
        self.assertEqual(self.calls[-1], ("GET", "/api/v1/projekt/aufgaben/7000/t%20a%3Fb/zeitleiste", {}))

    async def test_board_freigaben_lesen_und_entziehen(self):
        await self.rufe("board_freigaben", {"vorgabe_id": 55})
        await self.rufe("board_freigaben", {"vorgabe_id": 55, "entziehen": True})
        self.assertEqual(self.ohne_lesen(), [
            ("GET", "/api/v1/projekt/projekte/7000/board-freigaben", {}),
            ("POST", "/api/v1/projekt/projekte/7000/board-freigaben/entziehen", {"json_body": {}}),
        ])

    async def test_projekt_wecken(self):
        await self.rufe("projekt_wecken", {"vorgabe_id": 55})
        self.assertEqual(self.ohne_lesen(), [("POST", "/api/v1/projekt/projekte/7000/abgleich", {"json_body": {}})])

    async def test_projekt_ohne_beitrag_fragt_nicht_weiter(self):
        self.antworten[VORGABE] = {"id": 55, "status": "idee"}
        with self.assertRaises(Exception) as fall:
            await self.rufe("projekt_wecken", {"vorgabe_id": 55})
        self.assertIn("hat noch kein Projekt", str(fall.exception))
        self.assertEqual(self.ohne_lesen(), [])

    async def test_paket_verlauf_mit_zeitleiste(self):
        self.antworten[("GET", "/api/v1/projekt/projekte/7000")] = {
            "aufgaben": [{"plan": "I2", "schluessel": "7000/t-abc"}]}
        await self.rufe("paket_verlauf", {"vorgabe_id": 55, "paket": "I2", "zeitleiste": True})
        self.assertEqual(self.calls[-1], ("GET", "/api/v1/projekt/aufgaben/7000/t-abc/zeitleiste", {}))

    async def test_paket_verlauf_ohne_zeitleiste_wie_bisher(self):
        self.antworten[("GET", "/api/v1/projekt/projekte/7000")] = {
            "aufgaben": [{"plan": "I2", "schluessel": "7000/t-abc"}]}
        await self.rufe("paket_verlauf", {"vorgabe_id": 55, "paket": "I2"})
        self.assertEqual(self.calls[-1], ("GET", "/api/v1/projekt/aufgaben/7000/t-abc/verlauf", {}))

    # Plan ---------------------------------------------------------------------------------------------------

    async def test_plan_anmerken_an_aktueller_fassung(self):
        await self.rufe("plan_anmerken", {"vorgabe_id": 55, "text": "Zu groß", "bezug": "schritt:I3"})
        self.assertEqual(self.ohne_lesen(), [("POST", "/api/v1/vorgaben/55/anmerkungen", {"json_body": {
            "version": 3, "bezug": "schritt:I3", "text": "Zu groß"}})])

    async def test_plan_anmerken_allgemein_ist_vorgabe(self):
        await self.rufe("plan_anmerken", {"vorgabe_id": 55, "text": "Bitte kleiner"})
        self.assertEqual(self.ohne_lesen()[0][2]["json_body"]["bezug"], "allgemein")

    async def test_plan_anmerkungen_lesen(self):
        await self.rufe("plan_anmerken", {"vorgabe_id": 55})
        self.assertEqual(self.ohne_lesen(), [("GET", "/api/v1/vorgaben/55/anmerkungen", {"params": {"version": 3}})])

    async def test_plan_anmerkung_zuruecknehmen(self):
        await self.rufe("plan_anmerken", {"vorgabe_id": 55, "zuruecknehmen": 12})
        self.assertEqual(self.calls, [("DELETE", "/api/v1/vorgaben/55/anmerkungen/12", {})])

    async def test_plan_anmerken_ohne_fassung(self):
        self.antworten[VORGABE] = {"id": 55, "status": "idee"}
        ergebnis = await self.rufe("plan_anmerken", {"vorgabe_id": 55, "text": "x"})
        self.assertIn("kein_plan", str(ergebnis))
        self.assertEqual(self.ohne_lesen(), [])

    async def test_plan_fassungen(self):
        await self.rufe("plan_fassungen", {"vorgabe_id": 55})
        await self.rufe("plan_fassungen", {"vorgabe_id": 55, "version": 2})
        self.assertEqual(self.calls, [("GET", "/api/v1/vorgaben/55/plaene", {}),
                                      ("GET", "/api/v1/vorgaben/55/plaene/2", {})])

    # Gezielte Fragen ----------------------------------------------------------------------------------------

    async def test_agent_fragen(self):
        await self.rufe("agent_fragen", {"agent": "Cloud", "text": "Wie viel Platz ist frei?",
                                         "anforderungen": ["in GB"]})
        self.assertEqual(self.calls, [("POST", "/api/v1/projekt/fragen", {"json_body": {
            "agent": "Cloud", "text": "Wie viel Platz ist frei?", "anforderungen": ["in GB"]}})])

    async def test_agent_fragen_aus_karte_mit_anhang(self):
        await self.rufe("agent_fragen", {"agent": "Cloud", "text": "Passt das?", "vorgabe_id": 55, "anhaenge": [9]})
        self.assertEqual(self.calls[0][2]["json_body"]["vorgabe_id"], 55)
        self.assertEqual(self.calls[0][2]["json_body"]["anhaenge"], [9])

    async def test_agent_fragen_anhang_ohne_karte(self):
        ergebnis = await self.rufe("agent_fragen", {"agent": "Cloud", "text": "x", "anhaenge": [9]})
        self.assertIn("anhang_ohne_karte", str(ergebnis))
        self.assertEqual(self.calls, [])

    async def test_agent_fragen_lesen(self):
        await self.rufe("agent_fragen_lesen", {"limit": 5})
        await self.rufe("agent_fragen_lesen", {"post_id": 7100, "section_id": "q-1"})
        self.assertEqual(self.calls, [("GET", "/api/v1/projekt/fragen", {"params": {"limit": 5}}),
                                      ("GET", "/api/v1/projekt/fragen/7100/q-1", {})])

    async def test_agent_fragen_lesen_halbe_kennung(self):
        ergebnis = await self.rufe("agent_fragen_lesen", {"post_id": 7100})
        self.assertIn("frage_unvollstaendig", str(ergebnis))
        self.assertEqual(self.calls, [])

    # Kennzahlen ---------------------------------------------------------------------------------------------

    async def test_kennzahlen(self):
        await self.rufe("projekt_kennzahlen", {"art": "eigenstaendigkeit", "tage": 7})
        await self.rufe("projekt_kennzahlen", {"art": "arbeitsfenster", "von": "2026-12-18T00:00:00Z",
                                               "agent": "Cloud"})
        await self.rufe("projekt_kennzahlen", {"art": "befund"})
        self.assertEqual(self.calls, [
            ("GET", "/api/v1/projekt/eigenstaendigkeit", {"params": {"tage": 7}}),
            ("GET", "/api/v1/projekt/arbeitsfenster", {"params": {"von": "2026-12-18T00:00:00Z", "agent": "Cloud"}}),
            ("GET", "/api/v1/auswertung/befund", {"params": {"mit_tests": "false"}}),
        ])

    async def test_kennzahlen_arbeitsfenster_ohne_von(self):
        ergebnis = await self.rufe("projekt_kennzahlen", {"art": "arbeitsfenster"})
        self.assertIn("von_fehlt", str(ergebnis))
        self.assertEqual(self.calls, [])

    async def test_kennzahlen_unbekannte_art(self):
        ergebnis = await self.rufe("projekt_kennzahlen", {"art": "umsatz"})
        self.assertIn("art_unbekannt", str(ergebnis))
        self.assertEqual(self.calls, [])

    # Aufgaben -----------------------------------------------------------------------------------------------

    async def test_aufgaben_liste_mit_filtern(self):
        await self.rufe("aufgaben_liste", {"zustaendig": "agent:Cloud", "status": "blocked", "ueberfaellig": True,
                                           "limit": 20})
        self.assertEqual(self.calls, [("GET", "/api/v1/aufgaben", {"params": {
            "zustaendig": "agent:Cloud", "status": "wartet", "ueberfaellig": "true", "limit": 20}})])

    async def test_aufgaben_liste_ohne_filter(self):
        await self.rufe("aufgaben_liste", {})
        self.assertEqual(self.calls, [("GET", "/api/v1/aufgaben", {"params": {}})])

    async def test_aufgabe_anhaenge(self):
        await self.rufe("aufgabe_anhaenge", {"aufgabe_id": 8})
        await self.rufe("aufgabe_anhaenge", {"aufgabe_id": 8, "binden": 142713})
        await self.rufe("aufgabe_anhaenge", {"aufgabe_id": 8, "loesen": 142713})
        self.assertEqual(self.calls, [
            ("GET", "/api/v1/aufgaben/8/anhaenge", {}),
            ("POST", "/api/v1/aufgaben/8/anhaenge", {"json_body": {"storage_id": 142713}}),
            ("DELETE", "/api/v1/aufgaben/8/anhaenge/142713", {}),
        ])

    async def test_aufgabe_anhaenge_nicht_beides(self):
        with self.assertRaises(Exception) as fall:
            await self.rufe("aufgabe_anhaenge", {"aufgabe_id": 8, "binden": 1, "loesen": 2})
        self.assertIn("nicht beides", str(fall.exception))
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()
