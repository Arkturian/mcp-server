"""#5797 (Conversation, 09.12.): Abo-Werkzeuge im MCP-Server `conversation`.

Cloud sollte an sein Abo `sub_84930c23b779` die RFC-ID seiner ausgehenden Mail haengen; ein Werkzeug fuer
/api/v1/subscriptions gab es nicht. Jetzt: `abos`, `abo_anlegen`, `abo_aendern`, `abo_schliessen`. Sie gehen ueber
call_conversation_api mit dem JWT des Aufrufers (#3621); die Rechte prueft conversation-api (subscribe/read,
`subscriber_must_be_self`), das Gateway gibt sich keine.

Geprueft wird der Aufruf an conversation-api (Methode, Pfad mit kodierter id, Rumpf, Kopf) und dass eine Antwort
der conversation-api (auch 403) unveraendert zurueckkommt. Gegenprobe: am alten Stand fehlen die Werkzeuge.
"""
from __future__ import annotations

import asyncio
import os
import unittest
from unittest.mock import AsyncMock, patch

os.environ.setdefault("MCP_SERVERS", "conversation")
import auth  # noqa: E402
import server  # noqa: E402


class AboWerkzeugeTests(unittest.TestCase):
    def _ruf(self, werkzeug, *args, antwort=None, agent="Cloud", geprueft="__wie_agent__", **kwargs):
        geprueft = agent if geprueft == "__wie_agent__" else geprueft
        with patch.object(auth, "current_caller_jwt", return_value="jwt-cloud"), \
             patch.object(auth, "current_caller_agent_name", return_value=agent), \
             patch.object(auth, "current_caller_verified_agent", return_value=geprueft), \
             patch.object(server, "_fetch_json", new=AsyncMock(return_value=antwort or {"ok": True})) as f:
            erg = asyncio.run(getattr(server, werkzeug)(*args, **kwargs))
        return erg, f

    def test_beschreibung_nennt_auch_das_recht_am_gateway(self):
        """#7680: Das Gateway vergleicht mit dem Werkzeugnamen, `:subscribe` bzw. `:read` allein reicht dort nicht. Dass
        beide keines der vier oeffnen, prueft test_conversation_anfragen_7121.test_rechte_am_gateway."""
        texte = {t.name: t.description or "" for t in asyncio.run(server.conversation_mcp.list_tools())}
        for name, recht in (("abos", "read"), ("abo_anlegen", "subscribe"), ("abo_aendern", "subscribe"),
                            ("abo_schliessen", "subscribe")):
            self.assertIn(f"Braucht mcp:conversation:{recht}, dazu am Gateway mcp:conversation:{name} ", texte[name])

    def test_rfc_id_an_eigenes_abo_haengen(self):
        erg, f = self._ruf("conversation_abo_aendern", "sub_84930c23b779",
                           add_rfc_message_ids=["<abc@mail.example>"])
        methode, url = f.call_args.args[:2]
        self.assertEqual(methode, "PATCH")
        self.assertTrue(url.endswith("/api/v1/subscriptions/sub_84930c23b779"), url)
        self.assertEqual(f.call_args.kwargs["json_body"], {"add_rfc_message_ids": ["<abc@mail.example>"]})
        self.assertEqual(f.call_args.kwargs["headers"]["Authorization"], "Bearer jwt-cloud")
        self.assertEqual(erg, {"ok": True})

    def test_id_ist_ein_pfadsegment(self):
        _erg, f = self._ruf("conversation_abo_schliessen", "sub/../x")
        self.assertTrue(f.call_args.args[1].endswith("/api/v1/subscriptions/sub%2F..%2Fx/close"), f.call_args.args[1])
        with self.assertRaises(ValueError):
            self._ruf("conversation_abo_schliessen", "..")

    def test_antwort_der_conversation_api_kommt_unveraendert_durch(self):
        """Ein fremdes Abo prueft conversation-api (403 subscriber_must_be_self); das Gateway entscheidet nichts."""
        nein = {"status": 403, "detail": "subscriber_must_be_self"}
        erg, _f = self._ruf("conversation_abo_aendern", "sub_fremd", add_rfc_message_ids=["<x@y>"], antwort=nein)
        self.assertEqual(erg, nein)

    def test_anlegen_ohne_subscriber_nimmt_den_aufrufer(self):
        _erg, f = self._ruf("conversation_abo_anlegen", conversation_ids=["c_1"], reference="Vorgang 7")
        self.assertEqual(f.call_args.args[0], "POST")
        self.assertTrue(f.call_args.args[1].endswith("/api/v1/subscriptions"))
        self.assertEqual(f.call_args.kwargs["json_body"],
                         {"subscriber": "Cloud", "conversation_ids": ["c_1"], "reference": "Vorgang 7"})

    def test_anlegen_ohne_aufrufer_und_ohne_subscriber_geht_nicht_hinaus(self):
        erg, f = self._ruf("conversation_abo_anlegen", conversation_ids=["c_1"], agent=None)
        self.assertEqual(erg["error"], "subscriber_fehlt")
        f.assert_not_called()

    def test_anlegen_nimmt_nur_einen_geprueften_agenten(self):
        """H1 (Cloud-worker2): Ein Menschen-Token kann `agent_name` tragen, ohne ein Agent zu sein. Ohne geprueften
        Agenten und ohne `subscriber` geht nichts hinaus, auch wenn der ungepruefte Name gesetzt ist."""
        erg, f = self._ruf("conversation_abo_anlegen", conversation_ids=["c_1"], agent="Fremd", geprueft=None)
        self.assertEqual(erg["error"], "subscriber_fehlt")
        f.assert_not_called()

    def test_aendern_ohne_angaben_geht_nicht_hinaus(self):
        erg, f = self._ruf("conversation_abo_aendern", "sub_1", add_rfc_message_ids=["  "])
        self.assertEqual(erg["error"], "nichts_zu_aendern")
        f.assert_not_called()

    def test_schliessen_mit_grund(self):
        _erg, f = self._ruf("conversation_abo_schliessen", "sub_1", reason="erledigt")
        self.assertEqual(f.call_args.args[0], "POST")
        self.assertEqual(f.call_args.kwargs["json_body"], {"reason": "erledigt"})

    def test_lesen_einzeln_und_als_liste(self):
        _erg, f = self._ruf("conversation_abos", sub_id="sub_1")
        self.assertEqual(f.call_args.args[0], "GET")
        self.assertTrue(f.call_args.args[1].endswith("/api/v1/subscriptions/sub_1"))
        _erg, f = self._ruf("conversation_abos", status="active", subscriber="Cloud")
        self.assertTrue(f.call_args.args[1].endswith("/api/v1/subscriptions"))
        self.assertEqual(f.call_args.kwargs["params"], {"status": "active", "subscriber": "Cloud"})

    def test_werkzeuge_sind_am_server_angemeldet(self):
        namen = {t.name for t in asyncio.run(server.conversation_mcp.list_tools())}
        self.assertTrue({"abos", "abo_anlegen", "abo_aendern", "abo_schliessen"} <= namen, namen)


if __name__ == "__main__":
    unittest.main()
