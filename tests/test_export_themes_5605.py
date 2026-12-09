"""#5605: Theme-Liste als Werkzeug, Beschreibung ohne feste Theme-Namen."""
from __future__ import annotations

import asyncio
import os

for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

import server  # noqa: E402


def test_werkzeug_fragt_die_liste_des_beitrags(monkeypatch):
    gesehen = []

    async def _call(method, endpoint, **kw):
        gesehen.append((method, endpoint))
        return {"themes": [{"id": "doku", "quelle": "grund"}]}
    monkeypatch.setattr(server, "call_content_api", _call)
    out = asyncio.run(server.content_posts_export_themes(post_id=50))
    assert gesehen == [("GET", "/api/v1/posts/50/export-themes")]
    assert out["themes"][0]["id"] == "doku"


def test_export_beschreibung_nennt_keine_festen_themes():
    quelle = open(server.__file__, encoding="utf-8").read()
    start = quelle.index('name="posts_export_themed_pdf"')
    beschreibung = quelle[start:quelle.index('""",', start)]
    assert "default, minimal, technical, business, arkturian" not in beschreibung
    assert "posts_export_themes" in beschreibung
