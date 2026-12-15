"""#6280: auth_required der PDF-Exporte kommt aus dem Kopf der content-api.

Bisher galt auth_required = not is_published. Bei geschlossenem anonymen Lesen
gibt ein veroeffentlichter Beitrag ohne visibility "public" anonym aber 401
(cerne Beitrag 53, Kern 7286). Die content-api sagt im Kopf X-Anonym-Lesbar,
ob die Adresse ohne Anmeldung abrufbar ist. Fehlt der Kopf: auth_required true.
"""
from __future__ import annotations

import asyncio
import os
import re
from pathlib import Path

import pytest

for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

import httpx  # noqa: E402
import server  # noqa: E402

PDF = b"%PDF-1.4 probe"
WERKZEUGE = ["content_posts_export_pdf", "content_posts_export_themed_pdf"]


def _attrappen(monkeypatch, kopf: dict, status: str = "published"):
    class C:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, headers=None, params=None):
            return httpx.Response(
                200, content=PDF,
                headers={"content-type": "application/pdf", **kopf},
                request=httpx.Request("GET", url),
            )

    async def _meta(method, endpoint, **kw):
        return {"status": status}

    monkeypatch.setattr(server.httpx, "AsyncClient", C)
    monkeypatch.setattr(server, "_caller_auth_headers", lambda **kw: {})
    monkeypatch.setattr(server, "call_content_api", _meta)
    monkeypatch.setattr(server, "CONTENT_API_PUBLIC_BASE", "https://content.kunde.example")


def _ruf(werkzeug: str) -> dict:
    return asyncio.run(getattr(server, werkzeug)(post_id=53))


@pytest.mark.parametrize("werkzeug", WERKZEUGE)
def test_veroeffentlicht_aber_nicht_anonym_lesbar_braucht_anmeldung(monkeypatch, werkzeug):
    """Der Fall von cerne: veroeffentlicht, die content-api sagt false."""
    _attrappen(monkeypatch, {"X-Anonym-Lesbar": "false"})
    out = _ruf(werkzeug)
    assert out["is_published"] is True
    assert out["auth_required"] is True
    assert out["download_url"].startswith("https://content.kunde.example/")


@pytest.mark.parametrize("werkzeug", WERKZEUGE)
def test_anonym_lesbar_ohne_anmeldung(monkeypatch, werkzeug):
    _attrappen(monkeypatch, {"X-Anonym-Lesbar": "true"})
    assert _ruf(werkzeug)["auth_required"] is False


@pytest.mark.parametrize("werkzeug", WERKZEUGE)
def test_ohne_kopf_vorsichtig(monkeypatch, werkzeug):
    """Aeltere content-api ohne Kopf: nie ‚frei abrufbar' behaupten."""
    _attrappen(monkeypatch, {})
    assert _ruf(werkzeug)["auth_required"] is True


@pytest.mark.parametrize("werkzeug", WERKZEUGE)
def test_kopf_gross_klein_und_leerzeichen(monkeypatch, werkzeug):
    _attrappen(monkeypatch, {"x-anonym-lesbar": " TRUE "})
    assert _ruf(werkzeug)["auth_required"] is False


@pytest.mark.parametrize("werkzeug", WERKZEUGE)
def test_unbekannter_wert_vorsichtig(monkeypatch, werkzeug):
    _attrappen(monkeypatch, {"X-Anonym-Lesbar": "ja"})
    assert _ruf(werkzeug)["auth_required"] is True


def _beschreibung(name: str) -> str:
    quelle = Path(server.__file__).read_text(encoding="utf-8")
    start = quelle.index(f'name="{name}"')
    ende = quelle.index('""",', start)
    return quelle[start:ende]


@pytest.mark.parametrize("name", ["posts_export_pdf", "posts_export_themed_pdf"])
def test_beschreibung_verspricht_keinen_oeffentlichen_link(name):
    text = _beschreibung(name)
    assert not re.search(r"publicly accessible|auth-free for published|PUBLIC URL", text)
    assert "auth_required" in text
    assert "assets_share_link" in text
