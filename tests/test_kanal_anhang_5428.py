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
ORT = f"Anhang im Kanal {K}"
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
        self.assertEqual(self.gesehen, [(SID, _link(), 1200, ORT)])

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


def _jpeg(breite: int, hoehe: int, *, sof: int = 0xC0) -> bytes:
    """Kleinstes JPEG-Geruest mit APP0, DHT und SOF-Kopf (nur fuer die Masse)."""
    app0 = b"\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    dht = b"\xff\xc4\x00\x05\x00\x00\x00"
    kopf = (b"\xff" + bytes([sof]) + b"\x00\x11\x08" + hoehe.to_bytes(2, "big") + breite.to_bytes(2, "big")
            + b"\x03" + b"\x00" * 9)
    return b"\xff\xd8" + app0 + dht + kopf + b"\xff\xda" + b"z" * 32


def _storage(monkeypatch, *, antworten):
    """Fake-Storage wie in echt: Metadaten eines Kanal-Anhangs gibt es fuer den Agenten nicht (404).
    `antworten` sind (Status, Inhaltstyp, Koerper) je Abruf der Reihe nach."""
    import server
    geholt, json_aufrufe = [], []

    async def _fake_json(method, url, **kw):
        json_aufrufe.append((method, url))
        raise RuntimeError(f"Upstream 404 from {method} {url}: Not found")

    folge = list(antworten)

    def _handler(request):
        geholt.append(request)
        status, ctype, koerper = folge.pop(0)
        return httpx.Response(status, content=koerper, headers={"content-type": ctype})

    echt = httpx.AsyncClient
    monkeypatch.setattr(server, "_fetch_json", _fake_json)
    monkeypatch.setattr(server.httpx, "AsyncClient",
                        lambda **kw: echt(transport=httpx.MockTransport(_handler), **kw))
    return server, geholt, json_aufrufe


def test_bild_ohne_metadaten_nur_ueber_signatur(monkeypatch):
    """CloudV2 21512/21813: Der Bildweg las /storage/objects mit dem Agentenausweis und bekam 404."""
    hoch = _jpeg(722, 1568)
    server, geholt, json_aufrufe = _storage(monkeypatch, antworten=[(200, "image/jpeg", hoch)])
    r = asyncio.run(server._kanal_anhang_ansehen(SID, _link(host="fremd.example"), 1568, ORT))
    assert isinstance(r[0], Image) and r[0].data == hoch
    assert "722×1568" in r[1] and f"Anhang im Kanal {K}" in r[1]
    assert json_aufrufe == [], "keine Metadaten mit dem Agentenausweis"
    assert len(geholt) == 1
    url = geholt[0].url
    assert url.host == httpx.URL(server.STORAGE_API_BASE).host, "nie der Host aus dem Link"
    q = dict(url.params)
    assert q["scope"] == f"chat:{K}" and q["sig"] == "abc" and q["exp"] == "99" and q["kid"] == "k1"
    assert q["height"] == "1568" and q["format"] == "jpg" and "width" not in q
    assert "x-api-key" not in {k.lower() for k in geholt[0].headers}
    assert "authorization" not in {k.lower() for k in geholt[0].headers}


def test_breites_bild_zweiter_abruf_mit_breite(monkeypatch):
    server, geholt, _ = _storage(monkeypatch, antworten=[(200, "image/jpeg", _jpeg(2509, 1568)),
                                                         (200, "image/jpeg", _jpeg(1200, 750))])
    r = asyncio.run(server._kanal_anhang_ansehen(SID, _link(), 1200, ORT))
    assert "1200×750" in r[1]
    assert len(geholt) == 2
    q1, q2 = dict(geholt[0].url.params), dict(geholt[1].url.params)
    assert q1["height"] == "1200" and "width" not in q1
    assert q2["width"] == "1200" and "height" not in q2 and q2["sig"] == "abc" and q2["scope"] == f"chat:{K}"


def test_hochkant_videobild_proportional_ueber_breite(monkeypatch):
    """ReviewCodex 116fc7c9: Fuer Videobilder uebergeht Storage `height`; beide Kanten werden geprueft."""
    server, geholt, _ = _storage(monkeypatch, antworten=[(200, "image/jpeg", _jpeg(1080, 1920)),
                                                         (200, "image/jpeg", _jpeg(675, 1200))])
    r = asyncio.run(server._kanal_anhang_ansehen(SID, _link(), 1200, ORT))
    assert "675×1200" in r[1]
    q2 = dict(geholt[1].url.params)
    assert q2["width"] == "675" and "height" not in q2 and q2["sig"] == "abc"


def test_bleibt_zu_gross_kein_bild(monkeypatch):
    server, geholt, _ = _storage(monkeypatch, antworten=[(200, "image/jpeg", _jpeg(1080, 1920)),
                                                         (200, "image/jpeg", _jpeg(1080, 1920))])
    r = asyncio.run(server._kanal_anhang_ansehen(SID, _link(), 1200, ORT))
    assert r["error"] == "too_large" and len(geholt) == 2


@pytest.mark.parametrize("erste,zweite", [
    (b"\xff\xd8" + b"z" * 40, None),                        # erste Antwort ohne SOF
    (_jpeg(0, 1568), None),                                  # Breite 0
    (_jpeg(1080, 1920), b"\xff\xd8" + b"z" * 40),           # zweite Antwort ohne SOF
    (_jpeg(1080, 1920), _jpeg(675, 0)),                      # zweite mit Hoehe 0
])
def test_unbestimmte_masse_kein_bild(monkeypatch, erste, zweite):
    """ReviewCodex 3cf413cb: nur positive, bestimmbare Masse; sonst Vorschaufehler statt Bild."""
    antworten = [(200, "image/jpeg", erste)] + ([(200, "image/jpeg", zweite)] if zweite is not None else [])
    server, geholt, _ = _storage(monkeypatch, antworten=antworten)
    r = asyncio.run(server._kanal_anhang_ansehen(SID, _link(), 1200, ORT))
    assert isinstance(r, dict) and r["error"] == "image_size_unknown"
    assert len(geholt) == len(antworten)


def test_verschluesselt_laut_storage_keine_variante(monkeypatch):
    server, geholt, json_aufrufe = _storage(monkeypatch, antworten=[(409, "application/json", b"{}")])
    r = asyncio.run(server._kanal_anhang_ansehen(SID, _link(), 1568, ORT))
    assert r["error"] == "storage_409" and len(geholt) == 1 and not json_aufrufe


def test_link_fuer_anderes_objekt_abgelehnt(monkeypatch):
    server, geholt, json_aufrufe = _storage(monkeypatch, antworten=[])
    r = asyncio.run(server._kanal_anhang_ansehen(SID, _link(sid=7), 1568, ORT))
    assert r["error"] == "unexpected_media_url" and not geholt and not json_aufrufe


@pytest.mark.parametrize("ctype,fehler", [("audio/mpeg", "unsupported_type"),
                                          ("application/zip", "unsupported_type"),
                                          ("application/pdf", "pdf_preview_unavailable")])
def test_kein_bild_geliefert(monkeypatch, ctype, fehler):
    server, geholt, _ = _storage(monkeypatch, antworten=[(200, ctype, b"x" * 64)])
    r = asyncio.run(server._kanal_anhang_ansehen(SID, _link(), 1568, ORT))
    assert r["error"] == fehler and r["mime_type"] == ctype and len(geholt) == 1


def test_jpeg_masse():
    import server
    assert server._jpeg_masse(_jpeg(1320, 2868)) == (1320, 2868)
    assert server._jpeg_masse(_jpeg(640, 480, sof=0xC2)) == (640, 480), "progressiv"
    assert server._jpeg_masse(b"\x89PNG\r\n\x1a\n" + b"0" * 40) is None
    assert server._jpeg_masse(b"\xff\xd8\xff\xe0\x00") is None, "abgeschnitten"
    assert server._jpeg_masse(_jpeg(0, 10)) is None and server._jpeg_masse(_jpeg(10, 0)) is None, "Kante 0"
