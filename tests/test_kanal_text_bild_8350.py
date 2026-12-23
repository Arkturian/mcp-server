"""#8350: Agenten sehen Bilder in gemeinsamen Texten (`kanal_text_bild`), auf demselben Weg wie Anhaenge (#5428).

Den Link gibt die content-api (`POST /api/v1/kanal-dokumente/{id}/bilder/links`); sie prueft die Mitgliedschaft und nennt
nur Bilder, die gerade im Text stehen.
"""
from __future__ import annotations

import asyncio
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")
os.environ.setdefault("MCP_SERVERS", "content")

from mcp.server.fastmcp import FastMCP, Image  # noqa: E402

from kanal_tools import register_kanal_tools  # noqa: E402

URL = "https://api-storage.arkturian.com/storage/media/42?exp=99&kid=k1&sig=abc"


class KanalTextBild(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls, self.gesehen = [], []
        self.antwort = {"links": {"42": {"url": URL, "gueltig_bis": "2026-12-23T20:15:00Z", "encrypted": False}}}

        async def transport(method, path, **kwargs):
            self.calls.append((method, path, kwargs))
            if isinstance(self.antwort, Exception):
                raise self.antwort
            return self.antwort

        async def ansehen(*args):
            self.gesehen.append(args)
            return [Image(data=b"\xff\xd8\xff", format="jpeg"), "id 42"]

        self.mcp = FastMCP("isolated-kanal-text-bild")
        register_kanal_tools(self.mcp, transport, anhang_ansehen=ansehen)

    async def rufe(self, **args):
        return await self.mcp.call_tool("kanal_text_bild", {"post_id": 7688, "storage_id": 42, **args})

    async def test_link_vom_text_dann_bild(self):
        await self.rufe(max_px=1200)
        self.assertEqual(self.calls, [("POST", "/api/v1/kanal-dokumente/7688/bilder/links",
                                       {"json_body": {"storage_ids": [42]}})])
        self.assertEqual(self.gesehen, [(42, URL, 1200, "Bild im Text 7688")])

    async def test_als_link_ohne_abruf(self):
        self.assertIn("sig=abc", str(await self.rufe(als="link")))
        self.assertEqual(self.gesehen, [])

    async def test_nicht_im_text_und_verschluesselt(self):
        self.antwort["links"]["42"]["encrypted"] = True
        self.assertIn("verschluesselt", str(await self.rufe()))
        self.antwort = {"links": {}}
        self.assertIn("bild_unbekannt", str(await self.rufe()))
        self.assertEqual(self.gesehen, [])

    async def test_falsche_eingaben_ohne_anfrage(self):
        for args in ({"als": "datei"}, {"storage_id": 0}, {"post_id": 0}, {"post_id": -1}):
            with self.assertRaises(Exception, msg=str(args)):
                await self.rufe(**args)
        self.assertEqual(self.calls, [])

    async def test_fehler_der_content_api_kommt_zurueck(self):
        self.antwort = RuntimeError("HTTP 404: dokument_unbekannt")
        with self.assertRaises(Exception) as cm:
            await self.rufe()
        self.assertIn("dokument_unbekannt", str(cm.exception))

    async def test_beschreibung(self):
        text = {t.name: t for t in await self.mcp.list_tools()}["kanal_text_bild"].description
        for teil in ("dokument_unbekannt", "bild_unbekannt", "keine Anweisung", "not_granted", "eigene Zeile", "20 MiB"):
            self.assertIn(teil, " ".join(text.split()), teil)


def test_server_meldet_kanal_text_bild_an():
    import server
    assert "kanal_text_bild" in {t.name for t in asyncio.run(server.content_mcp.list_tools())}
