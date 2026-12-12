"""#6029: Der Werkzeugtext von gmail_list_messages nennt die Ordnersuche.

Daniels Assistent auf ELE fand die Projektordner nicht von selbst, weil der
Werkzeugtext nur Gmail-Beispiele nannte. comm kann seit f91c2c4 in IMAP-Ordnern
lesen (`in:"<Ordner>"`, 409 `ordner_mehrdeutig`, 404 `ordner_unbekannt`).
"""
import asyncio
import os

for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

import server  # noqa: E402


def _beschreibung() -> str:
    tools = {t.name: t.description for t in asyncio.run(server.comm_mcp.list_tools())}
    return tools["gmail_list_messages"]


def test_ordnersuche_steht_im_werkzeugtext():
    text = _beschreibung()
    assert 'in:"<Ordner>"' in text
    assert "ordner_mehrdeutig" in text
    assert "ordner_unbekannt" in text


def test_lokale_ordner_des_mailprogramms_sind_genannt():
    assert "nicht auf dem Server" in _beschreibung()
