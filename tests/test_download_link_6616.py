"""#6616 (zu #6280): download_url der PDF-Exporte nur mit oeffentlicher content-Adresse.

Ohne CONTENT_API_PUBLIC_BASE fiel der Link auf CONTENT_API_BASE zurueck, auf Kunden
Loopback, also ein toter Link. Jetzt: kein Rueckfall, leer = kein download_url.
"""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path

for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

import server  # noqa: E402

PDF = b"%PDF-1.4 probe"
REPO = Path(server.__file__).resolve().parent


class _Antwort:
    status_code = 200
    content = PDF
    text = ""
    headers = {"content-disposition": 'attachment; filename="probe.pdf"'}


class _Client:
    """Ersetzt httpx.AsyncClient: der Export ruft nur client.get auf die interne Adresse."""

    def __init__(self, *a, **kw):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def get(self, url, headers=None, params=None):
        assert url.startswith(server.CONTENT_API_BASE), url
        return _Antwort()


def _attrappen(monkeypatch, basis: str):
    monkeypatch.setattr(server, "CONTENT_API_PUBLIC_BASE", basis)
    monkeypatch.setattr(server.httpx, "AsyncClient", _Client)
    monkeypatch.setattr(server, "_caller_auth_headers", lambda **kw: {})

    async def _meta(method, endpoint, **kw):
        return {"status": "published"}
    monkeypatch.setattr(server, "call_content_api", _meta)


def test_mit_basis_steht_der_link_auf_der_oeffentlichen_adresse(monkeypatch):
    _attrappen(monkeypatch, "https://content.kunde.example")
    pdf = asyncio.run(server.content_posts_export_pdf(post_id=53, include_media=False))
    themed = asyncio.run(server.content_posts_export_themed_pdf(post_id=53, theme="doku"))
    assert pdf["download_url"] == (
        "https://content.kunde.example/api/v1/posts/53/export.pdf?include_media=false"
    )
    assert themed["download_url"] == (
        "https://content.kunde.example/api/v1/posts/53/export-themed.pdf?theme=doku"
    )


def test_ohne_basis_fehlt_der_link_das_pdf_kommt_trotzdem(monkeypatch):
    _attrappen(monkeypatch, "")
    pdf = asyncio.run(server.content_posts_export_pdf(post_id=53, include_base64=True))
    themed = asyncio.run(server.content_posts_export_themed_pdf(post_id=53, theme="doku"))
    for out in (pdf, themed):
        assert "download_url" not in out
        assert out["size_bytes"] == len(PDF)
        assert out["is_published"] is True
    assert pdf["pdf_base64"]


def test_theme_im_link_ist_kodiert(monkeypatch):
    _attrappen(monkeypatch, "https://content.kunde.example")
    out = asyncio.run(server.content_posts_export_themed_pdf(post_id=7, theme="a b&c"))
    assert out["download_url"].endswith("/api/v1/posts/7/export-themed.pdf?theme=a+b%26c")


def _basis_beim_laden(env_zusatz: dict) -> str:
    env = {k: v for k, v in os.environ.items() if k != "CONTENT_API_PUBLIC_BASE"}
    env.update(env_zusatz)
    out = subprocess.run(
        [sys.executable, "-c", "import server; print(repr(server.CONTENT_API_PUBLIC_BASE))"],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=120,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout.strip().splitlines()[-1]


def test_ohne_eintrag_kein_rueckfall_auf_die_interne_adresse():
    assert _basis_beim_laden({"CONTENT_API_BASE": "http://127.0.0.1:8015"}) == "''"


def test_eintrag_wird_bereinigt():
    assert _basis_beim_laden({
        "CONTENT_API_BASE": "http://127.0.0.1:8015",
        "CONTENT_API_PUBLIC_BASE": " https://content.kunde.example/ ",
    }) == "'https://content.kunde.example'"
