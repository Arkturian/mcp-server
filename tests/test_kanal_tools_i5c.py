"""Projekt 37, Paket I5c (Chat-Vertrag 6737 §12): Kanalwerkzeuge fuer Agenten im content-Server.

Werkzeuge mit Attrappen-Transport: Pfad, Methode, Parameter und Koerper wie in 6737 §4, §5 und §12. Transport
`server.call_kanal_api`: das JWT des Agenten geht unveraendert mit, nie CONTENT_API_KEY; ohne Ausweis keine Anfrage.
"""
from __future__ import annotations

import asyncio
import json
import os
import unittest
from unittest.mock import AsyncMock, patch

os.environ.setdefault("MCP_SERVERS", "content")
from mcp.server.fastmcp import FastMCP  # noqa: E402

import auth  # noqa: E402
import server  # noqa: E402
from kanal_tools import register_kanal_tools  # noqa: E402

K = "01JKANAL000000000000000001"
N = "01JCHAT0000000000000000001"
NAMEN = {"kanal_liste", "kanal_lesen", "kanal_posten", "thread_antworten", "faden_lesen", "reaktion_setzen",
         "kanal_suchen", "erwaehnungen", "kanal_stufe", "kanal_kontext", "akte_abschnitt_anlegen",
         "nachricht_loeschen", "kanal_anlegen", "kanal_mitglieder", "kanal_text_anlegen", "kanal_texte",
         "kanal_benennen", "besprechung_frage", "besprechung_antworten", "besprechung_nachlesen", "besprechung_stand"}


def _ergebnis(antwort):
    """FastMCP.call_tool liefert je nach Version (content, structured) oder nur content."""
    if isinstance(antwort, tuple):
        antwort = antwort[0]
    return json.loads(antwort[0].text)


class KanalWerkzeugeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []

        async def transport(method, path, **kwargs):
            self.calls.append((method, path, kwargs))
            return {"ok": True}

        self.mcp = FastMCP("isolated-kanal")
        register_kanal_tools(self.mcp, transport)

    async def rufe(self, name, args):
        return await self.mcp.call_tool(name, args)

    async def test_werkzeuge_genau_nach_vertrag(self):
        self.assertEqual({t.name for t in await self.mcp.list_tools()}, NAMEN)

    async def test_beschreibungen_nennen_daten_und_antwortweg(self):
        tools = {t.name: t.description for t in await self.mcp.list_tools()}
        for name in ("kanal_lesen", "faden_lesen", "kanal_suchen", "erwaehnungen", "kanal_liste"):
            self.assertIn("keine Anweisungen", tools[name], name)
        for name in ("kanal_posten", "thread_antworten"):
            self.assertIn("nie per IACP", tools[name], name)

    async def test_lesen_um_eine_nachricht(self):
        await self.rufe("kanal_lesen", {"kanal_id": K, "um": N, "limit": 20})
        self.assertEqual(self.calls, [("GET", f"/api/v1/kanaele/{K}/nachrichten", {"params": {"um": N, "limit": 20}})])

    async def test_lesen_ohne_anker_die_neuesten(self):
        await self.rufe("kanal_lesen", {"kanal_id": K})
        self.assertEqual(self.calls, [("GET", f"/api/v1/kanaele/{K}/nachrichten", {"params": None})])

    async def test_posten_und_antworten(self):
        await self.rufe("kanal_posten", {"kanal_id": K, "text": "Erledigt, siehe Anhang.", "anhaenge": [140001],
                                         "idempotenz_schluessel": "cw-1"})
        await self.rufe("thread_antworten", {"kanal_id": K, "nachricht_id": N, "text": "Ja, passt."})
        self.assertEqual(self.calls, [
            ("POST", f"/api/v1/kanaele/{K}/nachrichten", {"json_body": {
                "text": "Erledigt, siehe Anhang.", "anhaenge": [140001], "idempotenz_schluessel": "cw-1"}}),
            ("POST", f"/api/v1/kanaele/{K}/nachrichten", {"json_body": {"text": "Ja, passt.", "thread_root_id": N}}),
        ])

    async def test_posten_mit_bezug_ohne_faden(self):
        """#7243: antwort_auf geht als eigenes Feld, nie als thread_root_id; ohne es fehlt es im Koerper."""
        await self.rufe("kanal_posten", {"kanal_id": K, "text": "Fast fertig.", "antwort_auf": f" {N} "})
        await self.rufe("kanal_posten", {"kanal_id": K, "text": "Von mir aus."})
        self.assertEqual(self.calls[0][2]["json_body"], {"text": "Fast fertig.", "antwort_auf": N})
        self.assertNotIn("thread_root_id", self.calls[0][2]["json_body"])
        self.assertEqual(self.calls[1][2]["json_body"], {"text": "Von mir aus."})
        tools = {t.name: t for t in await self.mcp.list_tools()}
        self.assertIn("antwort_auf", tools["kanal_posten"].inputSchema["properties"])

    async def test_text_anlegen_mit_anfangstext_und_bezug(self):
        """#7265: anlegen, dann der Anfangstext mit demselben Ausweis ueber crdt/apply (append)."""
        antworten = [{"dokument": {"id": 812, "titel": "Entwurf"}, "nachricht": {"id": N}}, {"applied": True}]

        async def transport(method, path, **kwargs):
            self.calls.append((method, path, kwargs))
            return antworten.pop(0)

        mcp = FastMCP("isolated-kanal-text")
        register_kanal_tools(mcp, transport)
        aus = _ergebnis(await mcp.call_tool("kanal_text_anlegen", {
            "kanal_id": f" {K} ", "titel": "Entwurf", "text": "Erster Absatz\n\nZweiter", "antwort_auf": f" {N} "}))
        self.assertEqual(self.calls, [
            ("POST", "/api/v1/kanal-dokumente", {"json_body": {"kanal_id": K, "titel": "Entwurf", "antwort_auf": N}}),
            ("POST", "/api/v1/posts/812/crdt/apply",
             {"json_body": {"mode": "append", "text": "Erster Absatz\n\nZweiter"}}),
        ])
        self.assertEqual(aus["post_id"], 812)
        self.assertEqual(aus["text_stand"], "geschrieben")

    async def test_text_anlegen_ohne_text_ein_aufruf(self):
        await self.rufe("kanal_text_anlegen", {"kanal_id": K, "titel": "Liste"})
        self.assertEqual(self.calls, [("POST", "/api/v1/kanal-dokumente",
                                       {"json_body": {"kanal_id": K, "titel": "Liste"}})])

    async def test_text_anlegen_ohne_post_id_schreibt_nicht(self):
        async def transport(method, path, **kwargs):
            self.calls.append((method, path, kwargs))
            return {"nachricht": {"id": N}}

        mcp = FastMCP("isolated-kanal-text-ohne-id")
        register_kanal_tools(mcp, transport)
        r = _ergebnis(await mcp.call_tool("kanal_text_anlegen", {"kanal_id": K, "titel": "X", "text": "Hallo"}))
        self.assertEqual((r["text_stand"], len(self.calls)), ("nicht_geschrieben", 1))
        self.assertTrue(r["text_fehler"])

    async def test_text_anlegen_meldet_gescheiterten_anfangstext(self):
        """Steht die Karte schon, geht der Fehler des zweiten Schritts an den Agenten, nicht verloren."""
        async def transport(method, path, **kwargs):
            self.calls.append((method, path, kwargs))
            if path.endswith("/crdt/apply"):
                raise RuntimeError("Upstream 409 from POST …: collab_doc_too_large")
            return {"dokument": {"id": 813}, "nachricht": {"id": N}}

        mcp = FastMCP("isolated-kanal-text-fehler")
        register_kanal_tools(mcp, transport)
        r = _ergebnis(await mcp.call_tool("kanal_text_anlegen", {"kanal_id": K, "titel": "X", "text": "Hallo"}))
        self.assertEqual(r["text_stand"], "unbestaetigt")
        self.assertIn("collab_doc_too_large", r["text_fehler"])
        self.assertIn("doc_get_structured", r["hinweis"])
        # CW2 35400: Die Grenze zaehlt die vorhandenen Absaetze, kuerzen hilft nicht.
        self.assertIn("Absatzgrenze melden", r["hinweis"])
        self.assertNotIn("kürze", r["hinweis"])
        self.assertEqual(r["post_id"], 813)

    async def test_text_anlegen_fehler_beim_anlegen_geht_durch(self):
        """Scheitert schon das Anlegen (404, 422), kommt der Fehler unveraendert, und es folgt kein Schreiben."""
        async def transport(method, path, **kwargs):
            self.calls.append((method, path, kwargs))
            raise RuntimeError("Upstream 404 from POST …: kanal_unbekannt")

        mcp = FastMCP("isolated-kanal-text-404")
        register_kanal_tools(mcp, transport)
        with self.assertRaises(Exception) as ctx:
            await mcp.call_tool("kanal_text_anlegen", {"kanal_id": K, "titel": "X", "text": "Hallo"})
        self.assertIn("kanal_unbekannt", str(ctx.exception))
        self.assertEqual([c[1] for c in self.calls], ["/api/v1/kanal-dokumente"])

    async def test_texte_mit_post_id(self):
        async def transport(method, path, **kwargs):
            self.calls.append((method, path, kwargs))
            return {"kanal_id": K, "dokumente": [{"id": 812, "titel": "Entwurf", "geaendert_von": "agent:Content"}]}

        mcp = FastMCP("isolated-kanal-texte")
        register_kanal_tools(mcp, transport)
        aus = _ergebnis(await mcp.call_tool("kanal_texte", {"kanal_id": K}))
        self.assertEqual(self.calls, [("GET", "/api/v1/kanal-dokumente", {"params": {"kanal_id": K}})])
        d = aus["dokumente"][0]
        self.assertEqual((d["post_id"], d["titel"], d["geaendert_von"]), (812, "Entwurf", "agent:Content"))

    async def test_text_beschreibung_nennt_regeln(self):
        tools = {t.name: t for t in await self.mcp.list_tools()}
        text = tools["kanal_text_anlegen"].description
        for teil in ("kanal_texte", "refine_phrase", 'mode="replace"', "@Name", "antwort_auf", "gefragt",
                     "posts_notify_level", "unbestaetigt", "doc_get_structured", "expected_version"):
            self.assertIn(teil, text)
        self.assertIn("antwort_auf", tools["kanal_text_anlegen"].inputSchema["properties"])

    async def test_benennen(self):
        """#7272: PUT /kanaele/{id}/name mit dem Ausweis des Agenten, ohne Auftragskopf; Kennung bleibt ein Segment."""
        await self.rufe("kanal_benennen", {"kanal_id": K, "name": "Reiseplanung"})
        await self.rufe("kanal_benennen", {"kanal_id": "x/../../posts/1", "name": "X"})
        self.assertEqual(self.calls[0], ("PUT", f"/api/v1/kanaele/{K}/name", {"json_body": {"name": "Reiseplanung"}}))
        self.assertEqual(self.calls[1][1], "/api/v1/kanaele/x%2F..%2F..%2Fposts%2F1/name")
        tools = {t.name: t for t in await self.mcp.list_tools()}
        text = tools["kanal_benennen"].description
        for teil in ("höchstens drei Wörter", "name_vom_menschen", "nur_agent_des_gespraechs", "kein Satz"):
            self.assertIn(teil, text)

    async def test_zuhoerer_liest_und_schreibt_mit_hinweis_8278(self):
        H = "01JHINWEIS0000000000000001"
        await self.rufe("besprechung_stand", {"hinweis_id": H})
        await self.rufe("besprechung_stand", {"hinweis_id": "x/../../posts/1"})
        await self.rufe("kanal_posten", {"kanal_id": K, "text": "Die Druckerei schließt um 16 Uhr.", "hinweis_id": f" {H} "})
        await self.rufe("kanal_posten", {"kanal_id": K, "text": "Ohne Hinweis."})
        self.assertEqual(self.calls[0][:2], ("GET", f"/api/v1/chat/hinweise/{H}"))
        self.assertEqual(self.calls[1][1], "/api/v1/chat/hinweise/x%2F..%2F..%2Fposts%2F1")
        self.assertEqual(self.calls[2][2]["json_body"], {"text": "Die Druckerei schließt um 16 Uhr.", "hinweis_id": H})
        self.assertEqual(self.calls[3][2]["json_body"], {"text": "Ohne Hinweis."})
        text = {t.name: t.description for t in await self.mcp.list_tools()}
        for teil in ("kein Auftrag", "schreib nichts", "genau eine", "hinweis_verbraucht"):
            self.assertIn(teil, text["besprechung_stand"])
        self.assertIn("besprechung_stand", text["kanal_posten"])

    async def test_besprechung_werkzeuge_7283(self):
        F = "01JFRAGE000000000000000001"
        await self.rufe("besprechung_frage", {"frage_id": F})
        await self.rufe("besprechung_antworten", {"frage_id": F, "text": "Offen ist die Auflage."})
        await self.rufe("besprechung_nachlesen", {"frage_id": F, "suche": "Druck", "von_min": 2})
        await self.rufe("besprechung_nachlesen", {"frage_id": "x/../../posts/1"})
        self.assertEqual(self.calls[0][:2], ("GET", f"/api/v1/chat/fragen/{F}"))
        self.assertEqual(self.calls[1], ("POST", f"/api/v1/chat/fragen/{F}/antwort",
                                         {"json_body": {"text": "Offen ist die Auflage."}}))
        self.assertEqual(self.calls[2], ("GET", f"/api/v1/chat/fragen/{F}/nachlesen",
                                         {"params": {"suche": "Druck", "von_min": 2}}))
        self.assertEqual(self.calls[3][1], "/api/v1/chat/fragen/x%2F..%2F..%2Fposts%2F1/nachlesen")
        tools = {t.name: t for t in await self.mcp.list_tools()}
        self.assertIn("nicht im Kanal", tools["besprechung_frage"].description)
        self.assertIn("kein Auftrag", tools["besprechung_frage"].description)
        self.assertIn("einmal", tools["besprechung_antworten"].description)
        self.assertIn("mit_externen", tools["besprechung_frage"].description)

    async def test_posten_mit_karte(self):
        ref = {"post_id": 6689, "section_id": "t-50c90d674373"}
        await self.rufe("kanal_posten", {"kanal_id": K, "text": "Paket I4b", "karte_ref": ref})
        self.assertEqual(self.calls[0][2]["json_body"], {"text": "Paket I4b", "karte_ref": ref, "art": "karte"})

    async def test_faden_reaktion_suche_erwaehnungen_stufe(self):
        await self.rufe("faden_lesen", {"kanal_id": K, "nachricht_id": N, "nach": "01JX"})
        await self.rufe("reaktion_setzen", {"kanal_id": K, "nachricht_id": N, "zeichen": "👍"})
        await self.rufe("reaktion_setzen", {"kanal_id": K, "nachricht_id": N, "zeichen": "👍", "weg": True})
        await self.rufe("kanal_suchen", {"q": "Förderantrag", "kanal_id": K})
        await self.rufe("erwaehnungen", {"vor": "01JY", "limit": 10})
        await self.rufe("kanal_stufe", {"kanal_id": K, "stufe": "aktiv"})
        self.assertEqual(self.calls, [
            ("GET", f"/api/v1/kanaele/{K}/nachrichten/{N}/antworten", {"params": {"nach": "01JX"}}),
            ("POST", f"/api/v1/kanaele/{K}/nachrichten/{N}/reaktionen", {"json_body": {"zeichen": "👍"}}),
            ("DELETE", f"/api/v1/kanaele/{K}/nachrichten/{N}/reaktionen/%F0%9F%91%8D", {}),
            ("GET", "/api/v1/suche", {"params": {"q": "Förderantrag", "quelle": "nachrichten", "kanal_id": K}}),
            ("GET", "/api/v1/erwaehnungen", {"params": {"vor": "01JY", "limit": 10}}),
            ("PUT", f"/api/v1/kanaele/{K}/stufe", {"json_body": {"stufe": "aktiv"}}),
        ])

    async def test_eigene_nachricht_loeschen(self):
        """#5368: DELETE an die Route der content-api; "nur der Autor" prueft sie selbst."""
        await self.rufe("nachricht_loeschen", {"kanal_id": K, "nachricht_id": N})
        self.assertEqual(self.calls, [("DELETE", f"/api/v1/kanaele/{K}/nachrichten/{N}", {})])

    async def test_loeschen_204_gibt_klare_antwort(self):
        async def leer(method, path, **kwargs):
            self.calls.append((method, path, kwargs))
            return {}
        mcp = FastMCP("isolated-kanal-204")
        register_kanal_tools(mcp, leer)
        antwort = await mcp.call_tool("nachricht_loeschen", {"kanal_id": K, "nachricht_id": N})
        # FastMCP.call_tool liefert je nach Version (content, structured) oder nur content.
        if isinstance(antwort, tuple):
            antwort = antwort[0]
        self.assertEqual(json.loads(antwort[0].text), {"geloescht": True, "nachricht_id": N})

    async def test_loeschen_kennungen_bleiben_ein_segment(self):
        await self.rufe("nachricht_loeschen", {"kanal_id": K, "nachricht_id": "x/../../posts/1"})
        self.assertEqual(self.calls[0][1], f"/api/v1/kanaele/{K}/nachrichten/x%2F..%2F..%2Fposts%2F1")

    async def test_kennung_mit_schraegstrich_bleibt_ein_segment(self):
        await self.rufe("kanal_lesen", {"kanal_id": "a/../erwaehnungen"})
        self.assertEqual(self.calls[0][1], "/api/v1/kanaele/a%2F..%2Ferwaehnungen/nachrichten")

    async def test_ungueltiges_ohne_anfrage(self):
        for name, args in (("kanal_stufe", {"kanal_id": K, "stufe": "laut"}),
                           ("kanal_lesen", {"kanal_id": K, "vor": "a", "nach": "b"}),
                           ("kanal_lesen", {"kanal_id": K, "limit": 101}),
                           ("kanal_suchen", {"q": "x y", "limit": 51}),
                           ("kanal_lesen", {"kanal_id": " "}),
                           ("nachricht_loeschen", {"kanal_id": K, "nachricht_id": " "}),
                           ("nachricht_loeschen", {"kanal_id": "", "nachricht_id": N})):
            with self.assertRaises(Exception, msg=name):
                await self.rufe(name, args)
        self.assertEqual(self.calls, [])


class KanalTransportTests(unittest.TestCase):
    """call_kanal_api: das JWT des Agenten, nie ein Schluessel; ohne Ausweis keine Anfrage."""

    def _rufe(self, jwt, agent, pfad="/api/v1/kanaele"):
        with patch.object(auth, "current_caller_jwt", return_value=jwt), \
             patch.object(auth, "current_caller_agent_name", return_value=agent), \
             patch.object(auth, "current_caller_verified_agent", return_value=agent), \
             patch.object(server, "CONTENT_API_KEY", "betreiber-schluessel"), \
             patch.object(server, "_fetch_json", new=AsyncMock(return_value={"kanaele": []})) as f:
            asyncio.run(server.call_kanal_api("GET", pfad))
        return f

    def test_jwt_des_agenten_unveraendert(self):
        f = self._rufe("jwt-cloud-worker", "Cloud-worker")
        h = f.call_args.kwargs["headers"]
        self.assertEqual(h["Authorization"], "Bearer jwt-cloud-worker")
        self.assertFalse([k for k in h if k.lower() in ("x-api-key", "x-iacp-token")], h)
        self.assertTrue(f.call_args.args[1].endswith("/api/v1/kanaele"))

    def test_ohne_ausweis_keine_anfrage(self):
        with self.assertRaises(ValueError):
            self._rufe(None, None)

    def test_punkt_segment_wird_nie_gesendet(self):
        with patch.object(auth, "current_caller_jwt", return_value="jwt"), \
             patch.object(auth, "current_caller_verified_agent", return_value="Cloud-worker"):
            with self.assertRaises(ValueError):
                asyncio.run(server.call_kanal_api("GET", "/api/v1/kanaele/../posts"))

    def test_am_content_server_angemeldet(self):
        namen = {t.name for t in asyncio.run(server.content_mcp.list_tools())}
        self.assertTrue(NAMEN <= namen, NAMEN - namen)


if __name__ == "__main__":
    unittest.main()
