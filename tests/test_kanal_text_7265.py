"""#7265, PR 218: registrierte Werkzeuge bis zum HTTP-Rand, nur synthetische Antworten.

Proben von Cloud-worker2 aus der Zweitpruefung (Kommentar 35397), angepasst an `text_stand`: Bestaetigt ist der
Anfangstext nur mit `applied: true`; jeder Fehler danach, auch eine verlorene Antwort, heisst `unbestaetigt`.
"""
import json
import os
import unittest
from contextlib import ExitStack
from unittest.mock import patch

import httpx
os.environ.setdefault("MCP_SERVERS", "content")
import auth
import server

NEU = {"kanal_id": "01JKANAL000000000000000001", "titel": "Entwurf", "text": "Probe"}
DOK = "/api/v1/kanal-dokumente"
SCHREIBEN = "/api/v1/posts/812/crdt/apply"


class KanalTextProbe(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.wege = []
        self.inhalt = []
        self.fall = "normal"
        self.ausweis = "synthetisch"
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(auth, "current_caller_jwt", side_effect=lambda: self.ausweis))
        stack.enter_context(patch.object(auth, "current_caller_verified_agent", return_value="Probe"))
        stack.enter_context(patch.object(server, "CONTENT_API_KEY", "attrappe"))
        stack.enter_context(patch.object(server, "CONTENT_API_BASE", "https://probe.invalid"))
        client = httpx.AsyncClient
        stack.enter_context(patch.object(httpx, "AsyncClient", side_effect=lambda **kw:
            client(transport=httpx.MockTransport(self.http), **kw)))

    def http(self, req):
        self.wege.append((req.method, req.url.path,
                           req.headers.get("authorization") == "Bearer " + (self.ausweis or ""),
                           any(h in req.headers for h in ("x-api-key", "x-iacp-token"))))
        if req.url.path == DOK:
            if req.method == "GET":
                return httpx.Response(200, json={"dokumente": [{"id": 812}]})
            if self.fall == "abgelehnt":
                return httpx.Response(403, json={"detail": "dokument_nicht_fuer_fremde_agenten"})
            return httpx.Response(201, json={"dokument": {"id": 812}, "nachricht": {"id": "N"}})
        if req.url.path == SCHREIBEN:
            if self.fall == "leer":
                return httpx.Response(204)
            body = json.loads(req.content)
            if body.get("mode") == "append":
                self.inhalt.append(body["text"])
            if self.fall == "antwort_verloren":
                raise httpx.ReadTimeout("", request=req)
            return httpx.Response(200, json={"post_id": 812, "applied": True, "seq": 1})
        raise AssertionError("Ungeplanter Aufruf")

    async def aufruf(self, name="kanal_text_anlegen", args=NEU):
        r = await server.content_mcp.call_tool(name, args)
        return json.loads((r[0] if isinstance(r, tuple) else r)[0].text)

    async def test_selber_ausweis(self):
        self.assertEqual((await self.aufruf())["text_stand"], "geschrieben")
        self.assertEqual(self.inhalt, ["Probe"])
        liste = await self.aufruf("kanal_texte", {"kanal_id": NEU["kanal_id"]})
        self.assertEqual(liste["dokumente"][0]["post_id"], 812)
        self.assertEqual(self.wege, [("POST", DOK, True, False), ("POST", SCHREIBEN, True, False),
                                     ("GET", DOK, True, False)])

    async def test_ohne_ausweis(self):
        self.ausweis = None
        for name, args in [("kanal_text_anlegen", NEU), ("kanal_texte", {"kanal_id": NEU["kanal_id"]})]:
            with self.assertRaisesRegex(Exception, "kanal_requires_caller"):
                await self.aufruf(name, args)
        self.assertEqual(self.wege, [])

    async def test_403_bleibt(self):
        self.fall = "abgelehnt"
        with self.assertRaisesRegex(Exception, "403.*dokument_nicht_fuer_fremde_agenten"):
            await self.aufruf()
        self.assertEqual(len(self.wege), 1)

    async def test_antwort_verloren_nach_speichern(self):
        self.fall = "antwort_verloren"
        r = await self.aufruf()
        self.assertEqual(r["post_id"], 812)
        self.assertEqual(self.inhalt, ["Probe"])
        self.assertEqual(len(self.wege), 2)
        self.assertNotIn("aber leer", r.get("hinweis", ""))
        self.assertEqual(r["text_stand"], "unbestaetigt")
        self.assertTrue(r.get("text_fehler"))
        self.assertIn("ReadTimeout", r["text_fehler"])
        self.assertIn("doc_get_structured", r.get("hinweis", ""))
        self.assertIn("expected_version", r.get("hinweis", ""))

    async def test_leere_antwort_ist_keine_bestaetigung(self):
        self.fall = "leer"
        r = await self.aufruf()
        self.assertEqual(r["post_id"], 812)
        self.assertEqual(r["text_stand"], "unbestaetigt")
        self.assertTrue(r.get("text_fehler"))
        self.assertIn("doc_get_structured", r.get("hinweis", ""))
