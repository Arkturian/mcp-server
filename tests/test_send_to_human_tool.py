"""send_to_human (cloud-MCP, Alex 30.09.): „schick Tommy eine Nachricht" ohne Kanal
heisst das interne System — POST /api/user-messages mit der Anmeldung des Agenten.
Den Absender setzt cloud-api aus dem JWT; das Werkzeug reicht nie ein `from` durch."""
from __future__ import annotations
import asyncio
import os
import unittest
from unittest.mock import AsyncMock, patch

os.environ.setdefault("MCP_SERVERS", "cloud")
import server  # noqa: E402


class SendToHumanToolTests(unittest.TestCase):
    def test_ruft_user_messages_ohne_absender(self):
        with patch.object(server, "call_cloud_api",
                          new=AsyncMock(return_value={"id": "m1", "delivered_to": 2})) as call:
            out = asyncio.run(server.cloud_send_to_human(" t.saier@edera-safety.com ", "Hallo Tommy"))
        self.assertEqual(out["delivered_to"], 2)
        args, kwargs = call.call_args
        self.assertEqual(args, ("POST", "/api/user-messages"))
        self.assertEqual(kwargs["json_body"], {"to": "t.saier@edera-safety.com", "text": "Hallo Tommy"})
        self.assertNotIn("from", kwargs["json_body"])

    def test_message_id_wird_durchgereicht(self):
        with patch.object(server, "call_cloud_api", new=AsyncMock(return_value={})) as call:
            asyncio.run(server.cloud_send_to_human("a@b.at", "x", message_id="idem-1"))
        self.assertEqual(call.call_args.kwargs["json_body"]["message_id"], "idem-1")

    def test_werkzeug_ist_registriert(self):
        namen = {t.name for t in asyncio.run(server.cloud_mcp.list_tools())}
        self.assertIn("send_to_human", namen)

    def test_beschreibung_nennt_die_grenze(self):
        """#4284: cloud-api lehnt mehr als 2000 Zeichen mit 422 text_zu_lang ab, statt still zu kappen."""
        werkzeug = next(t for t in asyncio.run(server.cloud_mcp.list_tools()) if t.name == "send_to_human")
        self.assertIn("2000", werkzeug.description)
        self.assertIn("text_zu_lang", werkzeug.description)


class SendDraftForReviewToolTests(unittest.TestCase):
    """Entwurf pruefen (Post 5623): Karte kind=draft_review, Absender aus dem JWT."""

    def test_baut_draft_review_karte(self):
        with patch.object(server, "call_cloud_api", new=AsyncMock(return_value={"id": "k1"})) as call:
            out = asyncio.run(server.cloud_send_draft_for_review(
                " a.popovic@edera-safety.com ", 5900, 7, [" kunde@example.com "], "Angebot",
                aenderung="Absatz 3 gekürzt"))
        self.assertEqual(out["id"], "k1")
        args, kwargs = call.call_args
        self.assertEqual(args, ("POST", "/api/user-messages"))
        body = kwargs["json_body"]
        self.assertEqual(body["to"], "a.popovic@edera-safety.com")
        self.assertEqual(body["kind"], "draft_review")
        self.assertEqual(body["text"], "Entwurf prüfen: Angebot")
        self.assertEqual(body["draft"], {"post_id": "5900", "doc_version": 7, "kanal": "email",
                                         "empfaenger": ["kunde@example.com"], "betreff": "Angebot",
                                         "aenderung": "Absatz 3 gekürzt"})
        self.assertNotIn("from", body)

    def test_ohne_aenderung_kein_feld(self):
        with patch.object(server, "call_cloud_api", new=AsyncMock(return_value={})) as call:
            asyncio.run(server.cloud_send_draft_for_review("a@b.at", 1, 0, ["x@y.at"], "B", text="Bitte prüfen"))
        body = call.call_args.kwargs["json_body"]
        self.assertNotIn("aenderung", body["draft"])
        self.assertNotIn("antwort_auf", body["draft"])     # #3378: ohne Angabe bleibt der gespeicherte
        self.assertEqual(body["text"], "Bitte prüfen")

    def test_antwort_auf_wird_durchgereicht(self):
        """#3378: Antwort im bestehenden Faden; die Form prueft cloud-api."""
        with patch.object(server, "call_cloud_api", new=AsyncMock(return_value={})) as call:
            asyncio.run(server.cloud_send_draft_for_review("a@b.at", 1, 0, ["x@y.at"], "B",
                                                           antwort_auf=" <CAF7x.1@mail.gmail.com> "))
        self.assertEqual(call.call_args.kwargs["json_body"]["draft"]["antwort_auf"], "<CAF7x.1@mail.gmail.com>")

    def test_antwort_auf_im_schema(self):
        [t] = [t for t in asyncio.run(server.cloud_mcp.list_tools()) if t.name == "send_draft_for_review"]
        self.assertIn("antwort_auf", t.inputSchema["properties"])
        self.assertNotIn("antwort_auf", t.inputSchema.get("required", []))

    def test_werkzeug_ist_registriert(self):
        namen = {t.name for t in asyncio.run(server.cloud_mcp.list_tools())}
        self.assertIn("send_draft_for_review", namen)
