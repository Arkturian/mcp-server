"""MCP-Server drive (#5242): Werkzeuge und der Weg zur drive-api (DriveKlient).

Zweitprüfung Cloud-worker2 (#5242, 19869): M2 (Weg im Gateway getestet), M3 (keine Vorgabe-Adresse),
H1 (drive_holen nicht im Speicher).
"""

import hashlib
import json
import unittest

import httpx
from mcp.server.fastmcp import FastMCP

from drive_tools import DriveKlient, register_drive_tools

BASIS = "https://drive-api.example"
JWT = {"Authorization": "Bearer agent-jwt"}


def _ergebnis(antwort):
    """FastMCP.call_tool liefert je nach Version (content, structured) oder nur content."""
    if isinstance(antwort, tuple):
        antwort = antwort[1] if isinstance(antwort[1], dict) and antwort[1] else antwort[0]
    if isinstance(antwort, dict):
        return antwort.get("result", antwort)
    return json.loads(antwort[0].text)


class Welt:
    def __init__(self, basis=BASIS, privat=False, inhalt=b"PDF-Inhalt", sha=None, laenge=None):
        self.anfragen = []
        self.tickets = []
        self.kopf_gerufen = 0
        self.inhalt = inhalt
        self.sha = sha if sha is not None else hashlib.sha256(inhalt).hexdigest()
        self.laenge = laenge
        self.hochgeladen = None
        self.privat = privat

        def kopf():
            self.kopf_gerufen += 1
            return dict(JWT)

        async def ticket(name):
            self.tickets.append(name)
            return {"upload_url": "https://storage.example/upload/t1"}

        async def ist_privat():
            return self.privat

        def neuer_client(**kw):
            return httpx.AsyncClient(transport=httpx.MockTransport(self._antwort), **kw)

        self.klient = DriveKlient(basis, kopf, ticket, ist_privat, neuer_client=neuer_client, hoechstens=1000)
        self.mcp = FastMCP("isolated-drive")
        register_drive_tools(self.mcp, self.klient)

    def _antwort(self, req: httpx.Request) -> httpx.Response:
        self.anfragen.append((req.method, str(req.url), req.headers.get("authorization")))
        if req.url.host == "storage.example":
            self.hochgeladen = req.read()
            return httpx.Response(200, json={"id": 4711, "private": True})
        p = req.url.path
        if p == "/api/v1/ablegen":
            return httpx.Response(409, json={"error": "existiert", "detail": "gibt es schon"})
        if p.startswith("/api/v1/inhalt/"):
            kopf = {"x-drive-sha256": self.sha,
                    "content-disposition": "attachment; filename*=UTF-8''Bericht%20Q4.pdf"}
            if self.laenge == "ohne":  # gestreamt, ohne Content-Length: die Grenze muss im Strom greifen
                async def strom():
                    yield self.inhalt
                return httpx.Response(200, content=strom(), headers=kopf)
            if self.laenge is not None:
                kopf["content-length"] = str(self.laenge)
            return httpx.Response(200, content=self.inhalt, headers=kopf)
        if p == "/api/v1/kaputt":
            return httpx.Response(502, text="Bad Gateway")
        return httpx.Response(200, json={"ok": True, "pfad": p, "q": dict(req.url.params)})

    async def rufe(self, name, args):
        return _ergebnis(await self.mcp.call_tool(name, args))


class DriveWerkzeugTests(unittest.IsolatedAsyncioTestCase):
    async def test_werkzeuge(self):
        names = {t.name for t in await Welt().mcp.list_tools()}
        self.assertEqual(names, {"drive_bereiche", "drive_suchen", "drive_eintrag", "drive_ordner_anlegen",
                                 "drive_ablegen", "drive_holen"})

    async def test_schreibende_werkzeuge_nennen_den_menschen(self):
        tools = {t.name: t for t in await Welt().mcp.list_tools()}
        for name in ("drive_ordner_anlegen", "drive_ablegen"):
            self.assertIn("im Namen des Menschen", tools[name].description, name)
            self.assertIn("keine_vollmacht", tools[name].description, name)

    async def test_jwt_des_aufrufers_geht_mit(self):
        w = Welt()
        await w.rufe("drive_bereiche", {})
        self.assertEqual(w.anfragen, [("GET", f"{BASIS}/api/v1/bereiche", "Bearer agent-jwt")])

    async def test_ohne_aufrufer_kein_aufruf(self):
        """M2: wirft der Kopf (kein JWT des Aufrufers), geht keine Anfrage hinaus."""
        w = Welt()

        def ohne():
            raise ValueError("drive_requires_caller")
        w.klient._kopf = ohne
        with self.assertRaises(Exception):
            await w.klient.rufen("GET", "/api/v1/bereiche")
        with self.assertRaises(Exception):
            await w.klient.holen("a$b!c")
        self.assertEqual(w.anfragen, [])

    async def test_ohne_basis_nicht_eingerichtet_ohne_aufruf(self):
        """M3: ohne DRIVE_API_BASE kein Aufruf, kein Kopf, klarer Code."""
        w = Welt(basis="")
        for name, args in (("drive_bereiche", {}), ("drive_holen", {"kennung": "a$b!c"}),
                           ("drive_ablegen", {"storage_id": 1, "bereich": "a$b"})):
            r = await w.rufe(name, args)
            self.assertEqual(r["error"], "drive_nicht_eingerichtet", name)
        self.assertEqual((w.anfragen, w.kopf_gerufen), ([], 0))

    async def test_fehlerform(self):
        w = Welt()
        r = await w.rufe("drive_ablegen", {"storage_id": 1, "bereich": "a$b"})
        self.assertEqual(r, {"error": "existiert", "detail": "gibt es schon", "status": 409})
        r = await w.klient.rufen("GET", "/api/v1/kaputt")
        self.assertEqual((r["error"], r["status"]), ("http_502", 502))

    async def test_ablegen_geht_unveraendert_an_die_drive_api(self):
        w = Welt()
        gesehen = []
        orig = w.klient.rufen

        async def merken(method, endpoint, **kw):
            gesehen.append((method, endpoint, kw))
            return await orig(method, endpoint, **kw)
        w.klient.rufen = merken
        await w.rufe("drive_ablegen", {"storage_id": 138913, "bereich": "a$b", "pfad": "x/y", "name": "d.pdf",
                                       "ordner_anlegen": True})
        self.assertEqual(gesehen, [("POST", "/api/v1/ablegen", {"json_body": {
            "storage_id": 138913, "bereich": "a$b", "pfad": "x/y", "name": "d.pdf", "ordner_anlegen": True}})])

    async def test_kennung_wird_vor_dem_aufruf_geprueft(self):
        w = Welt()
        for k in ("a/../b", "..", "a$b!c/d", "x"):
            r = await w.rufe("drive_eintrag", {"kennung": k})
            self.assertEqual(r["error"], "ungueltig", k)
        self.assertEqual(w.anfragen, [])
        await w.rufe("drive_eintrag", {"kennung": "7ae5$ecc7!f180"})
        self.assertEqual(w.anfragen[0][1], f"{BASIS}/api/v1/eintraege/7ae5$ecc7!f180")

    async def test_suchen(self):
        w = Welt()
        r = await w.rufe("drive_suchen", {"text": "Meetings", "nur_ordner": True})
        self.assertEqual(r["q"], {"q": "Meetings", "nur_ordner": "true"})

    # --- drive_holen ----------------------------------------------------------------------------

    async def test_holen_legt_privat_als_aufrufer_ab(self):
        w = Welt()
        r = await w.rufe("drive_holen", {"kennung": "a$b!c"})
        self.assertEqual((r["storage_id"], r["name"], r["groesse"]), (4711, "Bericht Q4.pdf", len(b"PDF-Inhalt")))
        self.assertEqual(w.tickets, ["Bericht Q4.pdf"])  # Ticket als Aufrufer, privat (server._drive_storage_ticket)
        self.assertEqual(w.hochgeladen, b"PDF-Inhalt")

    async def test_holen_zu_gross_ohne_upload(self):
        w = Welt(inhalt=b"x" * 2000, laenge="ohne")
        r = await w.rufe("drive_holen", {"kennung": "a$b!c"})
        self.assertEqual(r["error"], "zu_gross")
        self.assertEqual((w.tickets, w.hochgeladen), ([], None))

    async def test_holen_zu_gross_nach_kopfzeile(self):
        w = Welt(laenge=5000)
        r = await w.klient.holen("a$b!c")
        self.assertEqual(r["error"], "zu_gross")
        self.assertEqual(w.tickets, [])

    async def test_holen_sha_abweichung_ohne_upload(self):
        w = Welt(sha="0" * 64)
        r = await w.rufe("drive_holen", {"kennung": "a$b!c"})
        self.assertEqual(r["error"], "pruefung_fehlgeschlagen")
        self.assertEqual((w.tickets, w.hochgeladen), ([], None))

    async def test_holen_ohne_sha_ohne_upload(self):
        w = Welt(sha="")
        r = await w.klient.holen("a$b!c")
        self.assertEqual(r["error"], "pruefung_fehlgeschlagen")
        self.assertEqual(w.tickets, [])

    async def test_holen_privates_konto(self):
        w = Welt(privat=True)
        r = await w.klient.holen("a$b!c")
        self.assertEqual(r["error"], "privat_konto")
        self.assertEqual(w.anfragen, [])


class DriveServerTests(unittest.TestCase):
    def test_server_ohne_vorgabe_adresse(self):
        """M3 am echten Modul: ohne DRIVE_API_BASE ist die Basis leer, nie die Adresse des Betreibers."""
        import os
        self.assertNotIn("DRIVE_API_BASE", os.environ)
        for k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
            os.environ.setdefault(k, "test-only")
        import server
        self.assertEqual(server.DRIVE_API_BASE, "")
        self.assertEqual(server.drive_klient._basis, "")

    def test_server_kopf_ohne_jwt_wirft(self):
        """H3: Ohne JWT des Aufrufers (kein Anfrage-Kontext) gibt es keinen Kopf und damit keinen Aufruf."""
        import os
        for k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
            os.environ.setdefault(k, "test-only")
        import server
        with self.assertRaises(ValueError) as f:
            server._drive_headers()
        self.assertIn("drive_requires_caller", str(f.exception))


if __name__ == "__main__":
    unittest.main()


class DriveFuerTests(unittest.IsolatedAsyncioTestCase):
    """#5744: `fuer` geht als Abfrageparameter an die drive-api, bei jedem Werkzeug; ohne bleibt alles gleich."""

    FUER = "pruefkonto@testpostfach.example.org"

    async def test_fuer_geht_bei_jedem_werkzeug_mit(self):
        aufrufe = {
            "drive_bereiche": {},
            "drive_suchen": {"text": "Meetings"},
            "drive_eintrag": {"kennung": "a$b!c"},
            "drive_ordner_anlegen": {"pfad": "x", "bereich": "a$b"},
            "drive_ablegen": {"storage_id": 1, "bereich": "a$b"},
            "drive_holen": {"kennung": "a$b!c"},
        }
        for name, args in aufrufe.items():
            w = Welt()
            await w.rufe(name, {**args, "fuer": self.FUER})
            drive = [a for a in w.anfragen if "drive-api.example" in a[1]]
            self.assertTrue(drive, name)
            q = httpx.URL(drive[0][1]).params
            self.assertEqual(q.get("fuer"), self.FUER, name)

    async def test_ohne_fuer_kein_parameter(self):
        for name, args in (("drive_bereiche", {}), ("drive_ablegen", {"storage_id": 1, "bereich": "a$b"}),
                           ("drive_holen", {"kennung": "a$b!c"})):
            w = Welt()
            await w.rufe(name, args)
            drive = [a for a in w.anfragen if "drive-api.example" in a[1]]
            self.assertNotIn("fuer", httpx.URL(drive[0][1]).params, name)

    async def test_beschreibung_nennt_fuer(self):
        tools = {t.name: t for t in await Welt().mcp.list_tools()}
        for name in ("drive_ordner_anlegen", "drive_ablegen", "drive_bereiche", "drive_holen"):
            self.assertIn("fuer=", tools[name].description, name)
            self.assertIn("fuer", tools[name].inputSchema["properties"], name)
