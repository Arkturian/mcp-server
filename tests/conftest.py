"""Gemeinsame Vorkehrungen fuer die Tests des Gateways."""
import pytest


@pytest.fixture(autouse=True)
def _aufruf_protokoll_im_tmp(tmp_path, monkeypatch):
    """Das Aufruf-Protokoll (#2806) schreibt nie in den echten Pfad
    (/var/lib/mcp-server/aufrufe.db): jeder Test bekommt eine eigene Datei, auch
    wenn er den Lebenszyklus der App (Start, Beenden -> schreiben) durchlaeuft."""
    import aufruf_protokoll
    monkeypatch.setattr(aufruf_protokoll, "_instanz", aufruf_protokoll.Protokoll(str(tmp_path / "aufrufe.db")))


@pytest.fixture(autouse=True)
def _live_rechte_ohne_netz(monkeypatch):
    """#3987: Der Live-Abgleich fragte sonst in jedem Test mit business-Aufruf die echte auth-api
    (gesehen: HTTP 401 mit dem Test-Token). Hier aus; test_business_live_rechte_3987 schaltet ihn
    mit einer Attrappe ein. Ein vergessener Aufruf scheitert laut statt ins Netz zu gehen."""
    import auth
    monkeypatch.setattr(auth, "LIVE_RECHTE_SERVER", frozenset())
    monkeypatch.setattr(auth, "_LIVE_RECHTE", {})

    async def _kein_netz(name, token):
        raise AssertionError("Live-Rechte-Abruf ohne Attrappe (#3987)")
    monkeypatch.setattr(auth, "_live_rechte_abruf", _kein_netz)


@pytest.fixture(autouse=True)
def _besitzer_ohne_netz(monkeypatch):
    """#6052: Storage-Aufrufe eines Agenten fragen die auth-api nach seinem Besitzer. Hier nie:
    Ohne Attrappe gibt es keinen Besitzer (kein X-Caller-Person, wie vor #6052);
    test_besitzer_storage_6052 setzt eigene."""
    import auth
    monkeypatch.setattr(auth, "_BESITZER", {})

    async def _keiner(name, token):
        return ""
    monkeypatch.setattr(auth, "_besitzer_abruf", _keiner)


@pytest.fixture(autouse=True)
def _schranke_ohne_echten_schnappschuss(tmp_path, monkeypatch):
    """#4378: Die Mandanten-Schranke liest nie den echten Schnappschuss der Config-API
    (/var/lib/mcp-server/config-fakten). Ohne eigene Datei gilt in jedem Test, was er in
    auth.MANDANTEN_SCHRANKE setzt; test_mandanten_schranke_config_4378 legt seine Dateien selbst an."""
    import auth
    import config_schnappschuss
    monkeypatch.setattr(auth, "_SCHRANKE_LESER",
                        config_schnappschuss.SchnappschussLeser(lambda: tmp_path / "kein-schnappschuss.json"))
    # 7281/I2a: ebenso die offenen Server; ohne Pfad gilt still auth.OFFENE_SERVER des Tests (keine zweite
    # Warnung „Kein Schnappschuss“, die Zaehltests der Schranke bleiben eindeutig)
    monkeypatch.setattr(auth, "_OFFEN_LESER", config_schnappschuss.SchnappschussLeser(lambda: None))
