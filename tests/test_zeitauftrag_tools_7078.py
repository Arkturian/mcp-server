"""#7078: Zeitaufträge als Werkzeuge am Server `cloud` (zeitauftrag_tools.py).

Belegt: richtiger Weg und Rumpf je Werkzeug, Ausweis des Aufrufers geht mit, ohne Aufrufer und ohne SWFME_API_BASE
geht nichts hinaus, Fehler der Engine kommen mit Status und `detail` unverändert zurück, am echten Modul sind die vier
Werkzeuge auf `cloud` und ohne Vorgabe-Adresse.
"""

import json
import os
import unittest

import httpx
from mcp.server.fastmcp import FastMCP

from zeitauftrag_tools import ZeitauftragKlient, register_zeitauftrag_tools

BASIS = "http://127.0.0.1:8091"
JWT = {"Authorization": "Bearer agent-jwt"}
WERKZEUGE = {"zeitauftraege", "zeitauftrag_anlegen", "zeitauftrag_aendern", "zeitauftrag_abschalten"}


def _ergebnis(antwort):
    """FastMCP.call_tool liefert je nach Version (content, structured) oder nur content."""
    if isinstance(antwort, tuple):
        antwort = antwort[1] if isinstance(antwort[1], dict) and antwort[1] else antwort[0]
    if isinstance(antwort, dict):
        return antwort.get("result", antwort)
    return json.loads(antwort[0].text)


class Welt:
    def __init__(self, basis=BASIS, antwort=None, wirft=None):
        self.anfragen = []
        self.kopf_gerufen = 0
        self._antwort_fest = antwort
        self._wirft = wirft

        def kopf():
            self.kopf_gerufen += 1
            return dict(JWT)

        def neuer_client(**kw):
            return httpx.AsyncClient(transport=httpx.MockTransport(self._antwort), **kw)

        self.klient = ZeitauftragKlient(basis, kopf, neuer_client=neuer_client)
        self.mcp = FastMCP("isolated-zeitauftrag")
        register_zeitauftrag_tools(self.mcp, self.klient)

    def _antwort(self, req: httpx.Request) -> httpx.Response:
        rumpf = json.loads(req.content) if req.content else None
        self.anfragen.append((req.method, str(req.url), req.headers.get("authorization"), rumpf))
        if self._wirft:
            raise self._wirft
        if self._antwort_fest is not None:
            return self._antwort_fest
        if req.method == "GET":
            return httpx.Response(200, json=[{"id": 1, "an": "Daniel", "weckrufe_je_tag": 96}])
        return httpx.Response(200, json={"id": 1, "an": "Daniel", "weckrufe_je_tag": 96, "hinweis": "96 Weckrufe"})

    async def rufe(self, name, args):
        return _ergebnis(await self.mcp.call_tool(name, args))


class ZeitauftragWerkzeugTests(unittest.IsolatedAsyncioTestCase):
    async def test_vier_werkzeuge(self):
        self.assertEqual({t.name for t in await Welt().mcp.list_tools()}, WERKZEUGE)

    async def test_wege_und_rumpf(self):
        w = Welt()
        await w.rufe("zeitauftraege", {})
        await w.rufe("zeitauftrag_anlegen", {"an": "Daniel", "cron": "*/15 * * * *", "text": "Postfach lesen"})
        await w.rufe("zeitauftrag_aendern", {"id": 7, "aktiv": True})
        await w.rufe("zeitauftrag_abschalten", {"id": 7})
        self.assertEqual(w.anfragen, [
            ("GET", f"{BASIS}/api/zeitauftraege", "Bearer agent-jwt", None),
            ("POST", f"{BASIS}/api/zeitauftraege", "Bearer agent-jwt",
             {"an": "Daniel", "cron": "*/15 * * * *", "text": "Postfach lesen", "zone": "Europe/Vienna"}),
            ("PATCH", f"{BASIS}/api/zeitauftraege/7", "Bearer agent-jwt", {"aktiv": True}),
            ("DELETE", f"{BASIS}/api/zeitauftraege/7", "Bearer agent-jwt", None),
        ])

    async def test_anlegen_gibt_weckrufe_weiter(self):
        r = await Welt().rufe("zeitauftrag_anlegen", {"an": "Daniel", "cron": "*/15 * * * *", "text": "x"})
        self.assertEqual(r["weckrufe_je_tag"], 96)

    async def test_aendern_nur_angegebene_felder(self):
        w = Welt()
        await w.rufe("zeitauftrag_aendern", {"id": 3, "text": "neu", "zone": "UTC"})
        self.assertEqual(w.anfragen[0][3], {"text": "neu", "zone": "UTC"})

    async def test_aendern_ohne_feld_ohne_aufruf(self):
        w = Welt()
        r = await w.rufe("zeitauftrag_aendern", {"id": 3})
        self.assertEqual((r["error"], r["status"]), ("nichts_zu_aendern", 422))
        self.assertEqual(w.anfragen, [])

    async def test_ohne_basis_nicht_eingerichtet_ohne_kopf_und_aufruf(self):
        w = Welt(basis="")
        for name, args in (("zeitauftraege", {}), ("zeitauftrag_abschalten", {"id": 1}),
                           ("zeitauftrag_anlegen", {"an": "A", "cron": "0 * * * *", "text": "x"})):
            r = await w.rufe(name, args)
            self.assertEqual((r["error"], r["status"]), ("swfme_nicht_eingerichtet", 503), name)
        self.assertEqual((w.anfragen, w.kopf_gerufen), ([], 0))

    async def test_ohne_aufrufer_kein_aufruf(self):
        w = Welt()

        def ohne():
            raise ValueError("swfme_requires_caller")
        w.klient._kopf = ohne
        r = await w.rufe("zeitauftraege", {})
        self.assertEqual((r["error"], r["status"]), ("ausweis_fehlt", 401))
        self.assertEqual(w.anfragen, [])

    async def test_fehler_der_engine_unveraendert(self):
        faelle = [
            (httpx.Response(403, json={"detail": "zeitauftraege_aus"}), "zeitauftraege_aus", "zeitauftraege_aus"),
            (httpx.Response(422, json={"detail": {"fehler": "zeitauftrag_ungueltig", "grund": "ziel_nicht_im_mandanten"}}),
             "zeitauftrag_ungueltig", {"fehler": "zeitauftrag_ungueltig", "grund": "ziel_nicht_im_mandanten"}),
            (httpx.Response(404, json={"detail": "Zeitauftrag 9 nicht gefunden"}), "http_404", "Zeitauftrag 9 nicht gefunden"),
            (httpx.Response(401, json={"detail": "Not authenticated"}), "http_401", "Not authenticated"),
            (httpx.Response(409, json={"detail": {"fehler": "zu_viele_zeitauftraege", "grund": "20", "hoechstens": 20}}),
             "zu_viele_zeitauftraege", {"fehler": "zu_viele_zeitauftraege", "grund": "20", "hoechstens": 20}),
            (httpx.Response(503, json={"detail": {"fehler": "mandantenpruefung_nicht_moeglich", "grund": "t"}}),
             "mandantenpruefung_nicht_moeglich", {"fehler": "mandantenpruefung_nicht_moeglich", "grund": "t"}),
            (httpx.Response(502, text="Bad Gateway"), "http_502", "Bad Gateway"),
        ]
        for antwort, code, detail in faelle:
            r = await Welt(antwort=antwort).rufe("zeitauftrag_anlegen", {"an": "A", "cron": "0 * * * *", "text": "x"})
            self.assertEqual(r, {"error": code, "detail": detail, "status": antwort.status_code}, code)
            self.assertNotIn("agent-jwt", json.dumps(r))

    async def test_nicht_erreichbar(self):
        r = await Welt(wirft=httpx.ConnectError("weg")).rufe("zeitauftraege", {})
        self.assertEqual((r["error"], r["status"]), ("swfme_nicht_erreichbar", 503))

    async def test_anlegen_ohne_antwort_ausgang_unklar(self):
        r = await Welt(wirft=httpx.ReadTimeout("still")).rufe(
            "zeitauftrag_anlegen", {"an": "A", "cron": "0 * * * *", "text": "x"})
        self.assertEqual(r["error"], "ausgang_unklar")

    async def test_beschreibungen_nennen_recht_und_kosten(self):
        t = {x.name: x.description for x in await Welt().mcp.list_tools()}
        for name in WERKZEUGE:
            self.assertIn("swfme:zeitauftrag:eigene", t[name], name)
        for name in ("zeitauftrag_anlegen", "zeitauftrag_aendern"):
            self.assertIn("weckrufe_je_tag", t[name], name)
        anlegen = " ".join(t["zeitauftrag_anlegen"].split())
        for teil in ("ausdrücklich will", "mindestens 15 Minuten", "mindestens 5", "3 aktive Aufträge je Agent"):
            self.assertIn(teil, anlegen, teil)


class ZeitauftragServerTests(unittest.IsolatedAsyncioTestCase):
    def _server(self):
        self.assertNotIn("SWFME_API_BASE", os.environ)
        for k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
            os.environ.setdefault(k, "test-only")
        import server
        return server

    async def test_werkzeuge_am_server_cloud(self):
        server = self._server()
        namen = {t.name for t in await server.cloud_mcp.list_tools()}
        self.assertTrue(WERKZEUGE <= namen, WERKZEUGE - namen)

    async def test_server_ohne_vorgabe_adresse(self):
        """Ohne SWFME_API_BASE nie die Engine einer anderen Instanz: am echten Werkzeug kommt nicht_eingerichtet."""
        server = self._server()
        self.assertEqual(server.SWFME_API_BASE, "")
        r = _ergebnis(await server.cloud_mcp.call_tool("zeitauftraege", {}))
        self.assertEqual(r["error"], "swfme_nicht_eingerichtet")

    def test_server_kopf_ohne_jwt_wirft(self):
        server = self._server()
        with self.assertRaises(ValueError) as f:
            server._swfme_headers()
        self.assertIn("swfme_requires_caller", str(f.exception))


if __name__ == "__main__":
    unittest.main()


class ZeitauftragAntwortformTests(unittest.IsolatedAsyncioTestCase):
    """Cloud-worker2 35841 M1: Erfolg nur mit 2xx in der erwarteten Form."""

    async def test_lesen_ohne_liste_ist_fehler(self):
        for antwort in (httpx.Response(200, json={"id": 1}), httpx.Response(200, text="kaputt"),
                        httpx.Response(307, headers={"location": "/anders"}), httpx.Response(204)):
            welt = Welt(antwort=antwort)
            r = await welt.rufe("zeitauftraege", {})
            self.assertEqual(r.get("error"), "swfme_antwort_unerwartet", antwort.status_code)
            self.assertEqual(len(welt.anfragen), 1)              # keiner Umleitung gefolgt

    async def test_schreiben_ohne_id_ist_ausgang_unklar(self):
        for name, args in (("zeitauftrag_aendern", {"id": 3, "text": "neu"}), ("zeitauftrag_abschalten", {"id": 3})):
            for antwort in (httpx.Response(200, json={"id": "3"}), httpx.Response(200, json={"id": True}),
                            httpx.Response(200, json=[{"id": 3}]), httpx.Response(302, headers={"location": "/x"})):
                welt = Welt(antwort=antwort)
                r = await welt.rufe(name, args)
                self.assertEqual(r.get("error"), "ausgang_unklar", (name, antwort.status_code))
                self.assertIn("nachsehen", r["detail"])
                self.assertEqual(len(welt.anfragen), 1)

    async def test_gueltige_antworten_unveraendert(self):
        liste = await Welt().rufe("zeitauftraege", {})         # FastMCP liefert Listen je Eintrag einzeln
        self.assertNotIn("error", liste if isinstance(liste, dict) else liste[0])
        self.assertEqual((liste if isinstance(liste, dict) else liste[0])["id"], 1)
        self.assertEqual((await Welt().rufe("zeitauftrag_abschalten", {"id": 1}))["id"], 1)

    async def test_liste_nennt_read_statt_verwalten(self):
        t = {x.name: " ".join(x.description.split()) for x in await Welt().mcp.list_tools()}
        self.assertIn("`swfme:read` (alle deines Mandanten)", t["zeitauftraege"])
        self.assertNotIn("verwalten", t["zeitauftraege"])
