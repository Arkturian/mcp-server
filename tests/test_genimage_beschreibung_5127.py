"""#5127 (Ziel #25, AiApi 36e301fc): Die Beschreibung von `genimage` stimmt mit dem Bildweg der api-ai überein.

Seit api-ai eb2a293 nimmt route="auto" das Abo nur, wenn auf der Instanz ein ChatGPT-Abo angemeldet ist; ohne Abo geht
der Auftrag über die bezahlte API. `confirm_api_billing` ist für jedes bezahlte Bild Pflicht (OpenAI und MiniMax).
Die alte Beschreibung versprach „Abo (0 EUR)“ und nannte das Flag nur für MiniMax: Agenten auf Kundeninstanzen ohne
Abo liefen damit in 403. Geprüft wird der Text, den der Agent über tools/list bekommt (Vertrag von AiApi, Punkte 1–4).
"""
import asyncio
import os

for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

import server  # noqa: E402


def _beschreibung() -> str:
    werkzeuge = {t.name: t for t in asyncio.run(server.ai_mcp.list_tools())}
    return werkzeuge["genimage"].description or ""


def test_kostenbremse_fuer_jedes_bezahlte_bild():
    text = _beschreibung()
    assert "confirm_api_billing" in text and "api_billing_confirmation_required" in text


def test_flag_nicht_nur_fuer_minimax():
    assert "Für MiniMax-Modelle ist" not in _beschreibung()


def test_auto_nennt_die_bedingung_des_abos():
    text = _beschreibung()
    assert 'route="auto"' in text and "ChatGPT-Abo angemeldet" in text


def test_transparenz_nicht_nur_ueber_die_api():
    """T1 (Cloud-worker2 42737dcd): _abo_geeignet prueft background nicht, ein kleiner transparenter Auftrag laeuft
    unter auto ueber das Abo. T2: Scheitert das Abo unter auto, geht es nur mit dem Flag bezahlt weiter."""
    text = _beschreibung()
    assert "Transparenz" not in text and "routed_via=subscription" in text


def test_rueckgabe_und_private_vorlagen():
    text = _beschreibung()
    assert "routed_via" in text and "assets_download" in text
