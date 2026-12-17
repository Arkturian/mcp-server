"""#4573: Postfach-Werkzeuge fuer Agenten im comm-Server.

Werkzeuge mit Attrappen-Transport: Pfad, Methode und Koerper wie in comm-api `/api/v1/postfaecher`. Kein Werkzeug
nimmt ein Kennwort an, und es gibt kein Werkzeug zum Trennen. Transport `server.call_comm_api_als_aufrufer`: ohne
JWT des Aufrufers keine Anfrage, nie COMM_API_KEY.
"""
from __future__ import annotations

import os
import unittest
from unittest.mock import AsyncMock, patch

os.environ.setdefault("MCP_SERVERS", "comm")
from mcp.server.fastmcp import FastMCP  # noqa: E402

import server  # noqa: E402
from postfach_tools import register_postfach_tools  # noqa: E402

NAMEN = {"postfach_liste", "postfach_erkennen", "postfach_anlegen", "postfach_aendern", "postfach_pruefen",
         "postfach_verbinden", "postfach_verlauf", "postfach_signatur", "postfach_leser"}


class PostfachWerkzeugeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []

        async def transport(method, path, **kwargs):
            self.calls.append((method, path, kwargs))
            return {"ok": True}

        self.mcp = FastMCP("isolated-postfach")
        register_postfach_tools(self.mcp, transport)

    async def test_werkzeuge_ohne_kennwort_und_ohne_trennen(self):
        tools = await self.mcp.list_tools()
        self.assertEqual({t.name for t in tools}, NAMEN)
        for t in tools:
            felder = set((t.inputSchema or {}).get("properties", {}))
            self.assertFalse({f for f in felder if "pass" in f or "kennwort" in f}, t.name)
        beschreibung = {t.name: t.description for t in tools}
        self.assertIn("comm:imap:<kennung>", beschreibung["postfach_anlegen"])

    async def test_pfade_und_koerper(self):
        await self.mcp.call_tool("postfach_anlegen", {"kennung": "lesser_info", "mandant": "lesser",
                                                      "anbieterweg": "imap", "email": "info@lesser.example",
                                                      "imap_host": "mail.lesser.example"})
        await self.mcp.call_tool("postfach_aendern", {"kennung": "lesser_info", "version": 1, "anzeigename": "B"})
        await self.mcp.call_tool("postfach_pruefen", {"kennung": "lesser_info"})
        await self.mcp.call_tool("postfach_verbinden", {"kennung": "lesser g"})
        await self.mcp.call_tool("postfach_verlauf", {"kennung": "lesser_info"})
        await self.mcp.call_tool("postfach_erkennen", {"email": "a@gmail.com"})
        await self.mcp.call_tool("postfach_liste", {})
        self.assertEqual(self.calls, [
            ("POST", "/api/v1/postfaecher", {"json_body": {"kennung": "lesser_info", "mandant": "lesser",
                                                           "anbieterweg": "imap", "email": "info@lesser.example",
                                                           "imap_host": "mail.lesser.example"}}),
            ("PATCH", "/api/v1/postfaecher/lesser_info", {"json_body": {"version": 1, "anzeigename": "B"}}),
            ("POST", "/api/v1/postfaecher/lesser_info/pruefen", {"json_body": None}),
            ("POST", "/api/v1/postfaecher/lesser%20g/verbinden", {}),
            ("GET", "/api/v1/postfaecher/lesser_info/verlauf", {}),
            ("POST", "/api/v1/postfaecher/erkennen", {"json_body": {"email": "a@gmail.com"}}),
            ("GET", "/api/v1/postfaecher", {}),
        ])


class InternTests(unittest.IsolatedAsyncioTestCase):
    """#4785: `intern` geht als Feld an comm, nur wenn gesetzt."""

    async def test_intern_wird_durchgereicht(self):
        calls = []

        async def transport(method, path, **kwargs):
            calls.append((method, path, kwargs))
            return {}
        mcp = FastMCP("isolated-intern")
        register_postfach_tools(mcp, transport)
        await mcp.call_tool("postfach_anlegen", {"kennung": "neo_heinz", "mandant": "neo", "anbieterweg": "imap",
                                                 "email": "h@neo.example", "imap_host": "webmail.neo.example",
                                                 "intern": True})
        await mcp.call_tool("postfach_aendern", {"kennung": "neo_heinz", "version": 2, "intern": False})
        self.assertEqual(calls[0][2]["json_body"]["intern"], True)
        self.assertEqual(calls[1][2]["json_body"], {"version": 2, "intern": False})
        tools = {t.name: t for t in await mcp.list_tools()}
        for name in ("postfach_anlegen", "postfach_aendern"):
            self.assertIn("intern", tools[name].inputSchema["properties"])
            self.assertIn("comm:quellen:intern", tools[name].description)


class FreigabeTests(unittest.IsolatedAsyncioTestCase):
    """#4796: dienstkonto, alias und senden gehen nur gesetzt an comm."""

    async def test_felder_werden_durchgereicht(self):
        calls = []

        async def transport(method, path, **kwargs):
            calls.append((method, path, kwargs))
            return {}
        mcp = FastMCP("isolated-freigabe")
        register_postfach_tools(mcp, transport)
        await mcp.call_tool("postfach_anlegen", {"kennung": "neo_anna", "mandant": "neo", "anbieterweg": "freigabe",
                                                 "email": "anna@neo.example", "besitzer": ["anna@neo.example"],
                                                 "dienstkonto": "neo_dienst", "senden": "im_auftrag"})
        await mcp.call_tool("postfach_aendern", {"kennung": "neo_anna", "version": 1, "alias": "anna"})
        self.assertEqual(calls[0][2]["json_body"]["dienstkonto"], "neo_dienst")
        self.assertEqual(calls[0][2]["json_body"]["senden"], "im_auftrag")
        self.assertNotIn("alias", calls[0][2]["json_body"])
        self.assertEqual(calls[1][2]["json_body"], {"version": 1, "alias": "anna"})
        tools = {t.name: t for t in await mcp.list_tools()}
        self.assertIn("besitzer_ist_postfach", tools["postfach_anlegen"].description)
        await mcp.call_tool("postfach_aendern", {"kennung": "neo_dienst", "version": 3,
                                                 "gesendet_ordner": "Gesendete Elemente"})
        self.assertEqual(calls[2][2]["json_body"], {"version": 3, "gesendet_ordner": "Gesendete Elemente"})
        await mcp.call_tool("postfach_anlegen", {"kennung": "neo_dienst", "mandant": "neo", "anbieterweg": "dienstkonto",
                                                 "email": "svc@neo.example", "imap_host": "webmail.neo.example",
                                                 "gesendet_ordner": "Gesendete Elemente"})
        self.assertEqual(calls[3][2]["json_body"]["gesendet_ordner"], "Gesendete Elemente")
        # #5594: `zugriff` geht durch, leer zum Zurücknehmen auch.
        await mcp.call_tool("postfach_aendern", {"kennung": "neo_anna", "version": 2, "zugriff": "besitzer_agenten"})
        self.assertEqual(calls[4][2]["json_body"], {"version": 2, "zugriff": "besitzer_agenten"})
        await mcp.call_tool("postfach_aendern", {"kennung": "neo_anna", "version": 3, "zugriff": ""})
        self.assertEqual(calls[5][2]["json_body"], {"version": 3, "zugriff": ""})
        await mcp.call_tool("postfach_anlegen", {"kennung": "neo_b", "mandant": "neo", "anbieterweg": "imap",
                                                 "email": "b@neo.example", "private": True,
                                                 "zugriff": "besitzer_agenten"})
        self.assertEqual(calls[6][2]["json_body"]["zugriff"], "besitzer_agenten")
        self.assertIn("zugriff_antrag", tools["postfach_aendern"].description)


class TransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_ohne_ausweis_keine_anfrage(self):
        with patch("auth.current_caller_jwt", return_value=None), \
                patch.object(server, "call_comm_api", new=AsyncMock()) as gerufen:
            with self.assertRaises(ValueError):
                await server.call_comm_api_als_aufrufer("GET", "/api/v1/postfaecher")
        gerufen.assert_not_called()

    async def test_mit_ausweis_geht_durch(self):
        with patch("auth.current_caller_jwt", return_value="jwt"), \
                patch.object(server, "call_comm_api", new=AsyncMock(return_value={"ok": 1})) as gerufen:
            self.assertEqual(await server.call_comm_api_als_aufrufer("GET", "/api/v1/postfaecher"), {"ok": 1})
        gerufen.assert_awaited_once_with("GET", "/api/v1/postfaecher")

    async def test_im_comm_server_angemeldet(self):
        namen = {t.name for t in await server.comm_mcp.list_tools()}
        self.assertTrue(NAMEN <= namen, NAMEN - namen)


class GrenzenInBeschreibungTests(unittest.IsolatedAsyncioTestCase):
    async def test_anlegen_und_aendern_nennen_die_grenzen(self):
        mcp = FastMCP("isolated-grenzen")

        async def transport(*a, **kw):
            return {}
        register_postfach_tools(mcp, transport)
        tools = {t.name: t.description for t in await mcp.list_tools()}
        for name in ("postfach_anlegen", "postfach_aendern"):
            self.assertIn("server_passt_nicht", tools[name])
            self.assertIn("verbundenes_postfach_nur_mensch", tools[name])


class PostfachSignaturTests(unittest.IsolatedAsyncioTestCase):
    """#5770: postfach_signatur liest, setzt und entfernt über comm-api."""

    async def asyncSetUp(self):
        self.calls = []

        async def transport(method, path, **kwargs):
            self.calls.append((method, path, kwargs))
            return {"ok": True}

        self.mcp = FastMCP("isolated-signatur")
        register_postfach_tools(self.mcp, transport)

    async def test_lesen_setzen_entfernen(self):
        await self.mcp.call_tool("postfach_signatur", {"kennung": "graf_petschnig_praxis"})
        await self.mcp.call_tool("postfach_signatur", {"kennung": "graf_petschnig_praxis", "text": "Praxis",
                                                       "html": "<p>Praxis</p>"})
        await self.mcp.call_tool("postfach_signatur", {"kennung": "graf_petschnig_praxis", "text": "Nur Text"})
        await self.mcp.call_tool("postfach_signatur", {"kennung": "graf_petschnig_praxis", "entfernen": True})
        pfad = "/api/v1/postfaecher/graf_petschnig_praxis/signatur"
        self.assertEqual(self.calls, [
            ("GET", pfad, {}),
            ("PUT", pfad, {"json_body": {"text": "Praxis", "html": "<p>Praxis</p>"}}),
            ("PUT", pfad, {"json_body": {"text": "Nur Text", "html": ""}}),
            ("DELETE", pfad, {}),
        ])


class PostfachLeserTests(unittest.IsolatedAsyncioTestCase):
    """#7080: postfach_leser beantragt, listet und trägt aus über comm-api, ohne Körper beim Antrag."""

    async def asyncSetUp(self):
        self.calls = []

        async def transport(method, path, **kwargs):
            self.calls.append((method, path, kwargs))
            return {"ok": True}

        self.mcp = FastMCP("isolated-leser")
        register_postfach_tools(self.mcp, transport)

    async def test_beantragen_liste_austragen(self):
        await self.mcp.call_tool("postfach_leser", {"kennung": "daniel"})
        await self.mcp.call_tool("postfach_leser", {"kennung": "daniel", "aktion": "liste"})
        await self.mcp.call_tool("postfach_leser", {"kennung": "daniel", "aktion": "austragen", "agent": "Büro Mira"})
        self.assertEqual(self.calls, [
            ("POST", "/api/v1/postfaecher/daniel/leser", {"content": ""}),
            ("GET", "/api/v1/postfaecher/daniel/leser", {}),
            ("DELETE", "/api/v1/postfaecher/daniel/leser/B%C3%BCro%20Mira", {}),
        ])

    async def test_unbekannte_aktion_und_austragen_ohne_agent(self):
        for args in ({"kennung": "daniel", "aktion": "loeschen"}, {"kennung": "daniel", "aktion": "austragen"}):
            with self.assertRaises(Exception):
                await self.mcp.call_tool("postfach_leser", args)
        self.assertEqual(self.calls, [])
