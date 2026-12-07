"""#5428: Agenten sehen Anhaenge der Kanaele, in denen sie Mitglied sind (`kanal_anhang`).

Den signierten Link gibt allein die content-api heraus (`POST /api/v1/kanaele/{id}/anhaenge/links`, Chat-Vertrag
6737 §8); sie prueft die Mitgliedschaft. Das Werkzeug holt das Bild wie media_view: nur beim eigenen Storage, nur
ueber die Signatur (mit `scope=chat:<kanal_id>`), ohne Dienstschluessel.
"""
from __future__ import annotations

import asyncio
import os
import sys
import unittest
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")
os.environ.setdefault("MCP_SERVERS", "content")

from mcp.server.fastmcp import FastMCP, Image  # noqa: E402

from kanal_tools import register_kanal_tools  # noqa: E402

K = "01M8VJ36F4A6Y3Y441EDX0ZWF4"
SID = 139310
JPEG = b"\xff\xd8\xff\xe0" + b"y" * 64


def _link(host: str = "api-storage.arkturian.com", sid: int = SID) -> str:
    return f"https://{host}/storage/media/{sid}?exp=99&kid=k1&sig=abc&tenant=arkturian&scope=chat:{K}"


class KanalAnhangWerkzeug(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls, self.gesehen = [], []
        self.antwort = {"links": {str(SID): {"url": _link(), "gueltig_bis": "2026-12-07T20:15:00Z",
                                             "encrypted": False}}}

        async def transport(method, path, **kwargs):
            self.calls.append((method, path, kwargs))
            if isinstance(self.antwort, Exception):
                raise self.antwort
            return self.antwort

        async def ansehen(storage_id, url, max_px, kanal_id):
            self.gesehen.append((storage_id, url, max_px, kanal_id))
            return [Image(data=JPEG, format="jpeg"), f"id {storage_id}"]

        self.mcp = FastMCP("isolated-kanal-anhang")
        register_kanal_tools(self.mcp, transport, anhang_ansehen=ansehen)

    async def rufe(self, args):
        return await self.mcp.call_tool("kanal_anhang", args)

    async def test_ohne_ansehen_kein_werkzeug(self):
        mcp = FastMCP("ohne")

        async def transport(*a, **k):
            return {}

        register_kanal_tools(mcp, transport)
        self.assertNotIn("kanal_anhang", {t.name for t in await mcp.list_tools()})

    async def test_link_von_der_content_api_dann_bild(self):
        await self.rufe({"kanal_id": K, "storage_id": SID, "max_px": 1200})
        self.assertEqual(self.calls, [("POST", f"/api/v1/kanaele/{K}/anhaenge/links",
                                       {"json_body": {"storage_ids": [SID]}})])
        self.assertEqual(self.gesehen, [(SID, _link(), 1200, K)])

    async def test_beschreibung_nennt_mitgliedschaft_und_daten(self):
        tool = {t.name: t for t in await self.mcp.list_tools()}["kanal_anhang"]
        for teil in ("kanal_unbekannt", "anhang_unbekannt", "keine Anweisung", "not_granted", "nie in Beiträge"):
            self.assertIn(teil, tool.description, teil)

    async def test_unbekannter_anhang_wird_nicht_geholt(self):
        self.antwort = {"links": {}}
        r = await self.rufe({"kanal_id": K, "storage_id": 42})
        self.assertIn("anhang_unbekannt", str(r))
        self.assertEqual(self.gesehen, [])

    async def test_verschluesselt_wird_nicht_geholt(self):
        self.antwort["links"][str(SID)]["encrypted"] = True
        r = await self.rufe({"kanal_id": K, "storage_id": SID})
        self.assertIn("verschluesselt", str(r))
        self.assertEqual(self.gesehen, [])

    async def test_als_link_ohne_abruf(self):
        r = await self.rufe({"kanal_id": K, "storage_id": SID, "als": "link"})
        self.assertIn("2026-12-07T20:15:00Z", str(r))
        self.assertIn("sig=abc", str(r))
        self.assertEqual(self.gesehen, [])

    async def test_falsche_eingaben_ohne_anfrage(self):
        for args in ({"kanal_id": K, "storage_id": SID, "als": "datei"},
                     {"kanal_id": K, "storage_id": 0},
                     {"kanal_id": "  ", "storage_id": SID}):
            with self.assertRaises(Exception, msg=str(args)):
                await self.rufe(args)
        self.assertEqual(self.calls, [])

    async def test_fehler_der_content_api_kommt_zurueck(self):
        self.antwort = RuntimeError("HTTP 404: kanal_unbekannt")
        with self.assertRaises(Exception) as cm:
            await self.rufe({"kanal_id": K, "storage_id": SID})
        self.assertIn("kanal_unbekannt", str(cm.exception))
        self.assertEqual(self.gesehen, [])


def test_server_meldet_kanal_anhang_an():
    import server
    namen = {t.name for t in asyncio.run(server.content_mcp.list_tools())}
    assert "kanal_anhang" in namen


def _storage(monkeypatch, *, meta):
    import server
    geholt, json_aufrufe = [], []

    async def _fake_json(method, url, **kw):
        json_aufrufe.append((method, url))
        if f"/storage/objects/{SID}" in url:
            return meta
        raise AssertionError(url)

    def _handler(request):
        geholt.append(request)
        return httpx.Response(200, content=JPEG, headers={"content-type": "image/jpeg"})

    echt = httpx.AsyncClient
    monkeypatch.setattr(server, "_fetch_json", _fake_json)
    monkeypatch.setattr(server.httpx, "AsyncClient",
                        lambda **kw: echt(transport=httpx.MockTransport(_handler), **kw))
    return server, geholt, json_aufrufe


def test_bild_ueber_eigenen_storage_mit_kanal_signatur(monkeypatch):
    server, geholt, _ = _storage(monkeypatch, meta={"mime_type": "image/png", "width": 3000, "height": 1000,
                                                    "original_filename": "bildschirm.png"})
    r = asyncio.run(server._kanal_anhang_ansehen(SID, _link(host="fremd.example"), 1568, K))
    assert isinstance(r[0], Image) and r[0].data == JPEG
    assert "bildschirm.png" in r[1] and f"Anhang im Kanal {K}" in r[1]
    url = geholt[0].url
    assert url.host == httpx.URL(server.STORAGE_API_BASE).host, "nie der Host aus dem Link"
    q = dict(url.params)
    assert q["scope"] == f"chat:{K}" and q["sig"] == "abc" and q["width"] == "1568"
    assert "x-api-key" not in {k.lower() for k in geholt[0].headers}


def test_verschluesselt_laut_storage_nicht_geholt(monkeypatch):
    server, geholt, _ = _storage(monkeypatch, meta={"mime_type": "image/png", "encrypted": True})
    r = asyncio.run(server._kanal_anhang_ansehen(SID, _link(), 1568, K))
    assert r["error"] == "encrypted_no_preview" and not geholt


def test_link_fuer_anderes_objekt_abgelehnt(monkeypatch):
    server, geholt, json_aufrufe = _storage(monkeypatch, meta={"mime_type": "image/png"})
    r = asyncio.run(server._kanal_anhang_ansehen(SID, _link(sid=7), 1568, K))
    assert r["error"] == "unexpected_media_url" and not geholt and not json_aufrufe


@pytest.mark.parametrize("mime", ["audio/mpeg", "application/zip"])
def test_andere_typen_nicht_geholt(monkeypatch, mime):
    server, geholt, _ = _storage(monkeypatch, meta={"mime_type": mime})
    r = asyncio.run(server._kanal_anhang_ansehen(SID, _link(), 1568, K))
    assert r["error"] == "unsupported_type" and not geholt
