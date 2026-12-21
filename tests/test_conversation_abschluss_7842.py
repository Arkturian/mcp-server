"""#7842 (Projekt 57 I6): offene Kundenanfrage ohne Antwort schliessen, Werkzeug im MCP-Server `conversation`.

Gegenstelle ist conversation-api (`POST /api/v1/anfragen/{id}/abschluss`, Recht `mcp:conversation:anfragen`).
Geprueft wird der Aufruf (Methode, Pfad mit kodierter id, Rumpf, Kopf), dass nur die zwei Gruende hinausgehen, dass
eine Absage unveraendert zurueckkommt, und dass das Gateway einen Agenten mit genau dem engen Recht durchlaesst.
Gegenprobe: am alten Stand fehlen Werkzeug und Rechtestufe.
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


class AnfrageAbschlussTests(unittest.TestCase):
    def _ruf(self, antwort=None, **argumente):
        """Ueber die Anmeldung am Server, also mit der Pruefung der Argumente wie bei einem echten Aufruf."""
        with patch.object(auth, "current_caller_jwt", return_value="jwt-support"), \
             patch.object(server, "_fetch_json", new=AsyncMock(return_value=antwort or {"ok": True})) as f:
            erg = asyncio.run(server.conversation_mcp._tool_manager.call_tool("anfrage_abschliessen", argumente))
        return erg, f

    def test_keine_anfrage_mit_notiz(self):
        erg, f = self._ruf(anfrage_id="anf-0123456789ab", grund="keine_anfrage", notiz="Rueckmeldung zu einem Issue",
                           antwort={"anfrage_id": "anf-0123456789ab", "status": "keine_anfrage",
                                    "grund": "keine_anfrage"})
        self.assertEqual(f.call_args.args[0], "POST")
        self.assertTrue(f.call_args.args[1].endswith("/api/v1/anfragen/anf-0123456789ab/abschluss"),
                        f.call_args.args[1])
        self.assertEqual(f.call_args.kwargs["json_body"], {"grund": "keine_anfrage",
                                                           "notiz": "Rueckmeldung zu einem Issue"})
        self.assertEqual(f.call_args.kwargs["headers"]["Authorization"], "Bearer jwt-support")
        self.assertEqual(erg, {"anfrage_id": "anf-0123456789ab", "status": "keine_anfrage", "grund": "keine_anfrage"})

    def test_erledigt_ohne_notiz(self):
        _erg, f = self._ruf(anfrage_id="anf-1", grund="ohne_antwort_erledigt")
        self.assertEqual(f.call_args.kwargs["json_body"], {"grund": "ohne_antwort_erledigt", "notiz": ""})

    def test_anderer_grund_geht_nicht_hinaus(self):
        with patch.object(server, "_fetch_json", new=AsyncMock()) as f:
            with self.assertRaisesRegex(Exception, "'keine_anfrage' or 'ohne_antwort_erledigt'"):
                asyncio.run(server.conversation_mcp._tool_manager.call_tool(
                    "anfrage_abschliessen", {"anfrage_id": "anf-1", "grund": "erledigt"}))
        f.assert_not_called()

    def test_id_ist_ein_pfadsegment(self):
        _erg, f = self._ruf(anfrage_id="anf/../x", grund="keine_anfrage")
        self.assertIn("/api/v1/anfragen/anf%2F..%2Fx/abschluss", f.call_args.args[1])

    def test_absage_kommt_unveraendert_zurueck(self):
        for code, grund in (("anfrage_geloest", "ohne_antwort_erledigt"), ("anfrage_bei_alex", "keine_anfrage")):
            nein = {"status": 409, "detail": {"code": code, "message": "Absage der Gegenstelle"}}
            erg, f = self._ruf(anfrage_id="anf-1", grund=grund, antwort=nein)
            self.assertEqual(erg, nein)
            f.assert_awaited_once()

    def test_rechte_am_gateway(self):
        """Eigener Prozess wie in test_conversation_anfragen_7121 (test_offene_server laedt `auth` neu)."""
        code = ("import json, sys, auth, server\n"
                "print(json.dumps([auth._werkzeug_erlaubt(r, 'conversation', 'anfrage_abschliessen')"
                " for r in json.loads(sys.argv[1])]))")
        faelle = [ENG, [], ["mcp:conversation:subscribe"], ["mcp:conversation:read"], ["mcp:comm:anfragen"],
                  ["mcp:conversation:*"]]
        wurzel = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        r = subprocess.run([sys.executable, "-c", code, json.dumps(faelle)], cwd=wurzel, capture_output=True,
                           text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        self.assertEqual(json.loads(r.stdout.strip().splitlines()[-1]), [True, False, False, False, False, True])


if __name__ == "__main__":
    unittest.main()
