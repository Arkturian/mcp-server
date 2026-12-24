"""#8418: karte_erledigt am Server cloud reicht an POST /api/user-messages/{id}/erledigt durch, mit dem Ausweis des Aufrufers."""
from __future__ import annotations

import asyncio
import os
import unittest
from unittest.mock import AsyncMock, patch

os.environ.setdefault("MCP_SERVERS", "cloud")
import server  # noqa: E402

KARTE = "ae1a20e2c0ffee00ae1a20e2c0ffee00"


def _werkzeug(name: str):
    return next((t for t in asyncio.run(server.cloud_mcp.list_tools()) if t.name == name), None)


class KarteErledigtTests(unittest.TestCase):
    def _rufen(self, **argumente):
        """Ueber das registrierte Werkzeug, bis an die Grenze zur cloud-api; der Ausweis kommt aus dem Aufruf."""
        with patch.object(server, "_caller_auth_headers", return_value={"Authorization": "Bearer probe"}), \
             patch.object(server, "_fetch_json", new=AsyncMock(return_value={"id": KARTE, "erledigt": {}})) as netz:
            fehler = None
            try:
                asyncio.run(server.cloud_mcp.call_tool("karte_erledigt", argumente))
            except Exception as e:  # noqa: BLE001 -- FastMCP verpackt den Fehler des Werkzeugs
                fehler = e
        return netz, fehler

    def test_ruft_den_weg_mit_dem_ausweis_des_aufrufers(self):
        netz, fehler = self._rufen(id=f" {KARTE} ", grund="Alex hat im Portal geantwortet")
        self.assertIsNone(fehler)
        args, kwargs = netz.call_args
        self.assertEqual(args[0], "POST")
        self.assertTrue(args[1].endswith(f"/api/user-messages/{KARTE}/erledigt"), args[1])
        self.assertEqual(kwargs["headers"], {"Authorization": "Bearer probe"})
        self.assertEqual(kwargs["json_body"], {"grund": "Alex hat im Portal geantwortet"})   # nie ein Absender

    def test_kennung_verlaesst_den_pfad_nie(self):
        for boese in ("", "  ", "..", "a/b", "../sessions/Cloud", "x?y=1", "x#y", "x%2Fy", "x\ny", "ä", "a" * 65):
            netz, fehler = self._rufen(id=boese, grund="x")
            self.assertIsNotNone(fehler, boese)
            self.assertIn("ungueltige Kennung", str(fehler), boese)
            netz.assert_not_called()

    def test_beide_angaben_sind_pflicht(self):
        t = _werkzeug("karte_erledigt")
        self.assertIsNotNone(t)
        self.assertEqual(sorted(t.inputSchema["required"]), ["grund", "id"])

    def test_texte_sagen_wann_und_womit(self):
        text = _werkzeug("karte_erledigt").description
        for stelle in ("Schliessen ist kein Ja", "300", "404", "bereits_beantwortet", "art_nicht_moeglich"):
            self.assertIn(stelle, text)
        self.assertIn("karte_erledigt(id, grund)", _werkzeug("send_to_human").description)


if __name__ == "__main__":
    unittest.main()
