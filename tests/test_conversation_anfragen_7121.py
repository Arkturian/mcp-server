"""#7121 (Projekt 57 I6): Werkzeuge fuer Kundenanfragen im MCP-Server `conversation`.

Cloud-Support soll melden koennen, dass eine Anfrage an ihn oder an Alex weitergeht. Gegenstelle ist conversation-api
(`POST /api/v1/anfragen/{id}/eskalation`, Recht `mcp:conversation:anfragen`). Geprueft wird der Aufruf (Methode, Pfad
mit kodierter id, Rumpf, Kopf), dass eine Absage unveraendert zurueckkommt, und dass das Gateway einen Agenten mit
genau diesem engen Recht durchlaesst. Gegenprobe: am alten Stand fehlen die Werkzeuge und die Rechtestufe.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import unittest
from unittest.mock import AsyncMock, patch

os.environ.setdefault("MCP_SERVERS", "conversation")
import auth  # noqa: E402
import server  # noqa: E402

ENG = ["mcp:conversation:anfragen", "mcp:conversation:subscribe"]        # so traegt es Cloud-Support


class AnfrageWerkzeugeTests(unittest.TestCase):
    def _ruf(self, werkzeug, antwort=None, **argumente):
        """Ueber die Anmeldung am Server, also mit der Pruefung der Argumente wie bei einem echten Aufruf."""
        with patch.object(auth, "current_caller_jwt", return_value="jwt-support"), \
             patch.object(server, "_fetch_json", new=AsyncMock(return_value=antwort or {"ok": True})) as f:
            erg = asyncio.run(server.conversation_mcp._tool_manager.call_tool(werkzeug, argumente))
        return erg, f

    def test_an_alex_mit_grund(self):
        erg, f = self._ruf("anfrage_eskalieren", anfrage_id="anf-0123456789ab", an="alex", grund="geld",
                           antwort={"anfrage_id": "anf-0123456789ab", "stufe": "alex"})
        self.assertEqual(f.call_args.args[0], "POST")
        self.assertTrue(f.call_args.args[1].endswith("/api/v1/anfragen/anf-0123456789ab/eskalation"), f.call_args.args[1])
        self.assertEqual(f.call_args.kwargs["json_body"], {"an": "alex", "grund": "geld"})
        self.assertEqual(f.call_args.kwargs["headers"]["Authorization"], "Bearer jwt-support")
        self.assertEqual(erg, {"anfrage_id": "anf-0123456789ab", "stufe": "alex"})

    def test_an_cloud_support_geht_ohne_grund(self):
        _erg, f = self._ruf("anfrage_eskalieren", anfrage_id="anf-1", an="cloud_support")
        self.assertEqual(f.call_args.kwargs["json_body"], {"an": "cloud_support", "grund": ""})

    def test_anderes_ziel_geht_nicht_hinaus(self):
        with patch.object(server, "_fetch_json", new=AsyncMock()) as f:
            with self.assertRaisesRegex(Exception, "'cloud_support' or 'alex'"):      # nicht „Unknown tool“
                asyncio.run(server.conversation_mcp._tool_manager.call_tool(
                    "anfrage_eskalieren", {"anfrage_id": "anf-1", "an": "steward"}))
        f.assert_not_called()

    def test_lesen(self):
        _erg, f = self._ruf("anfrage_lesen", anfrage_id="anf-1")
        self.assertEqual(f.call_args.args[0], "GET")
        self.assertTrue(f.call_args.args[1].endswith("/api/v1/anfragen/anf-1"), f.call_args.args[1])

    def test_id_ist_ein_pfadsegment(self):
        for werkzeug, rest in (("anfrage_lesen", {}), ("anfrage_eskalieren", {"an": "alex", "grund": "rechte"})):
            _erg, f = self._ruf(werkzeug, anfrage_id="anf/../x", **rest)
            self.assertIn("/api/v1/anfragen/anf%2F..%2Fx", f.call_args.args[1])

    def test_absage_kommt_unveraendert_zurueck(self):
        nein = {"status": 422, "detail": {"code": "grund_ungueltig", "message": "an Alex nur mit Grund"}}
        erg, f = self._ruf("anfrage_eskalieren", anfrage_id="anf-1", an="alex", grund="eilt", antwort=nein)
        self.assertEqual(erg, nein)
        f.assert_awaited_once()

    def test_rechte_am_gateway(self):
        """Eigener Prozess wie bei tree (#3121): test_offene_server laedt `auth` neu und verwirft damit, was beim
        Import des Gateways angemeldet wurde -- im Dienst geschieht das nie."""
        code = ("import asyncio, json, sys, auth, server\n"
                "namen = [t.name for t in asyncio.run(server.conversation_mcp.list_tools())]\n"
                "frei = lambda r: sorted(n for n in namen if auth._werkzeug_erlaubt(r, 'conversation', n))\n"
                "print(json.dumps([frei(r) for r in json.loads(sys.argv[1])] + [sorted(namen)]))")
        faelle = [ENG, [], ["mcp:conversation:subscribe"], ["mcp:conversation:read"], ["mcp:comm:anfragen"],
                  ["mcp:conversation:*"]]
        wurzel = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        r = subprocess.run([sys.executable, "-c", code, json.dumps(faelle)], cwd=wurzel, capture_output=True,
                           text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        eng, ohne, nur_abo, nur_lesen, fremd, alles, namen = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertEqual(eng, ["anfrage_abschliessen", "anfrage_eskalieren", "anfrage_lesen"])  # nur diese (#7842)
        self.assertEqual([ohne, nur_abo, nur_lesen, fremd], [[], [], [], []])
        self.assertEqual(alles, namen)                                         # Platzhalter wie bisher


if __name__ == "__main__":
    unittest.main()
