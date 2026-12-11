"""#6197: log-api liest nur noch mit Ausweis, das Log-MCP muss ihn mitschicken.

call_log_api schickte gar keine Anmeldung (`headers={}`). Bisher ging das, weil log-api
anonymes Lesen erlaubte. Seit #6197 verlangt jedes Lesen einen JWT von Agent oder Superadmin,
sonst 401. Jetzt geht das JWT des Aufrufers mit, wie bei den anderen Diensten. Ohne Aufrufer
geht nichts mit: kein Dienst-Token, sonst laese jeder mit den Rechten des Gateways.
"""
from __future__ import annotations

import asyncio
import os
import unittest
from unittest.mock import AsyncMock, patch

os.environ.setdefault("MCP_SERVERS", "log")
import auth  # noqa: E402
import server  # noqa: E402


class LogLesenAusweisTests(unittest.TestCase):
    def _aufruf(self, werkzeug, jwt, agent, *args):
        with patch.object(auth, "current_caller_jwt", return_value=jwt), \
             patch.object(auth, "current_caller_agent_name", return_value=agent), \
             patch.object(auth, "current_caller_verified_agent", return_value=agent), \
             patch.object(server, "_fetch_json", new=AsyncMock(return_value={})) as f:
            asyncio.run(werkzeug(*args))
        return f.call_args

    def test_lesen_reicht_das_jwt_des_aufrufers_weiter(self):
        aufruf = self._aufruf(server.log_latest, "jwt-log", "Log")
        self.assertEqual(aufruf.kwargs["headers"]["Authorization"], "Bearer jwt-log")
        self.assertTrue(aufruf.args[1].endswith("/api/v1/sessions/latest/logs"))

    def test_alle_lesewerkzeuge_schicken_den_ausweis(self):
        for werkzeug, args in ((server.log_sessions_list, ()), (server.log_stats, ()),
                               (server.log_session_get, ("s1",)), (server.log_session_logs, ("s1",)),
                               (server.log_session_profiling, ("s1",))):
            with self.subTest(werkzeug=werkzeug.__name__):
                h = self._aufruf(werkzeug, "jwt-log", "Log", *args).kwargs["headers"]
                self.assertEqual(h["Authorization"], "Bearer jwt-log")

    def test_ohne_aufrufer_keine_anmeldung(self):
        """log-api antwortet dann 401; ein Gateway-Ausweis waere der falsche Ersatz."""
        self.assertEqual(self._aufruf(server.log_stats, None, None).kwargs["headers"], {})


if __name__ == "__main__":
    unittest.main()
