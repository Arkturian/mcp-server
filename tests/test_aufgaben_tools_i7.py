"""Aufgabenwerkzeuge für Agenten (Projekt 43, Paket 6725/I7, Vertrag Beitrag 6736 Abschnitt 11).

`paket_status` holt die Aufgabe zum Paket-Abschnitt und ändert sie in der project-api, mit `version`, nie in
Content. Dazu `aufgabe_anlegen`, `aufgabe_aendern`, `aufgabe_lesen` und `aufgaben_meine`. Der erste Teil prüft
die Werkzeuge mit einer Attrappe des Transports, der zweite den echten Weg im Gateway (projekt-MCP ->
call_projekt_api -> _fetch_json), nur das Netz ist nachgebildet.
"""
import asyncio
import json
import os
import sys
import unittest
from pathlib import Path

import httpx
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

from aufgaben_tools import STATUS_AUS_CONTENT, register_aufgaben_tools  # noqa: E402

ABSCHNITT = ("GET", "/api/v1/aufgaben/abschnitt/6725/t-562624f27c5b")


def _http_fehler(status: int, code: str) -> RuntimeError:
    """So wie `_fetch_json` es wirft: RuntimeError mit der httpx-Antwort als Ursache."""
    antwort = httpx.Response(status, json={"detail": {"code": code, "text": code}},
                             request=httpx.Request("PATCH", "https://project.example/api/v1/aufgaben/7"))
    fehler = RuntimeError(f"Upstream {status}: {code}")
    fehler.__cause__ = httpx.HTTPStatusError(code, request=antwort.request, response=antwort)
    return fehler


class AufgabenWerkzeugeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []
        self.antworten = {}
        self.fehler = {}

        async def transport(method, path, **kwargs):
            self.calls.append((method, path, kwargs))
            folge = self.fehler.get((method, path))
            if folge:
                f = folge.pop(0)
                if f is not None:
                    raise f
            wert = self.antworten.get((method, path), {"ok": True})
            return wert.pop(0) if isinstance(wert, list) else wert

        self.mcp = FastMCP("isolated-aufgaben")
        register_aufgaben_tools(self.mcp, transport)

    async def rufe(self, name, args):
        return await self.mcp.call_tool(name, args)

    async def fehler_von(self, name, args) -> str:
        """Ein Fehler des Werkzeugs kommt bei FastMCP als ToolError mit dem Text der project-api zurück."""
        with self.assertRaises(ToolError) as fall:
            await self.mcp.call_tool(name, args)
        return str(fall.exception)

    async def test_werkzeuge(self):
        namen = {t.name for t in await self.mcp.list_tools()}
        self.assertEqual(namen, {"paket_status", "aufgabe_anlegen", "aufgabe_aendern", "aufgabe_lesen",
                                 "aufgaben_meine", "aufgaben_liste", "aufgabe_anhaenge"})

    async def test_paket_status_aendert_die_aufgabe_nicht_content(self):
        self.antworten[ABSCHNITT] = {"id": 7, "version": 3}
        await self.rufe("paket_status", {"post_id": 6725, "section_id": "t-562624f27c5b", "status": "in_arbeit"})
        self.assertEqual(self.calls, [
            ("GET", "/api/v1/aufgaben/abschnitt/6725/t-562624f27c5b", {}),
            ("PATCH", "/api/v1/aufgaben/7", {"json_body": {"status": "in_arbeit", "version": 3}}),
        ])
        self.assertTrue(all(p.startswith("/api/v1/aufgaben") for _, p, _ in self.calls))

    async def test_content_woerter_nach_vertrag(self):
        self.assertEqual(STATUS_AUS_CONTENT, {"open": "offen", "in_progress": "in_arbeit", "blocked": "wartet",
                                              "resolved": "erledigt", "declined": "verworfen"})
        for content, vertrag in STATUS_AUS_CONTENT.items():
            self.calls.clear()
            self.antworten[ABSCHNITT] = {"id": 7, "version": 1}
            await self.rufe("paket_status", {"post_id": 6725, "section_id": "t-562624f27c5b", "status": content})
            self.assertEqual(self.calls[-1][2]["json_body"]["status"], vertrag)

    async def test_unbekannter_status_geht_unveraendert_an_die_project_api(self):
        self.antworten[ABSCHNITT] = {"id": 7, "version": 1}
        await self.rufe("paket_status", {"post_id": 6725, "section_id": "t-562624f27c5b", "status": "fertig"})
        self.assertEqual(self.calls[-1][2]["json_body"]["status"], "fertig")

    async def test_warten_und_uebergabe(self):
        self.antworten[ABSCHNITT] = {"id": 7, "version": 5}
        await self.rufe("paket_status", {
            "post_id": 6725, "section_id": "t-562624f27c5b", "status": "blocked",
            "wartet_auf": "agent:Cloud-release", "wartet_was": "Cloud-release spielt den Stand im Takt aus.",
            "wartet_kurz": "Takt abwarten"})
        self.assertEqual(self.calls[-1], ("PATCH", "/api/v1/aufgaben/7", {"json_body": {
            "status": "wartet", "wartet_auf": "agent:Cloud-release",
            "wartet_was": "Cloud-release spielt den Stand im Takt aus.", "wartet_kurz": "Takt abwarten",
            "version": 5}}))
        self.calls.clear()
        await self.rufe("paket_status", {"post_id": 6725, "section_id": "t-562624f27c5b",
                                         "zustaendig": "agent:Cloud", "notiz": None})
        self.assertEqual(self.calls[-1][2]["json_body"], {"zustaendig": "agent:Cloud", "version": 5})

    async def test_wartegruppe_geht_unveraendert_an_die_project_api(self):
        """#4609 (Vertrag 6736 Abschnitt 11, #4540): `wartet_gruppe` landet im PATCH-Rumpf, geprüft wird nur dort.
        Gegenprobe: am alten Stand kannte das Werkzeug den Parameter nicht."""
        self.antworten[ABSCHNITT] = {"id": 7, "version": 6}
        await self.rufe("paket_status", {
            "post_id": 6725, "section_id": "t-562624f27c5b", "status": "blocked",
            "wartet_auf": "user:mensch@example.test", "wartet_was": "Testrechner mit Heinz klären.",
            "wartet_kurz": "Testrechner klären", "wartet_gruppe": "issue:4382"})
        self.assertEqual(self.calls[-1], ("PATCH", "/api/v1/aufgaben/7", {"json_body": {
            "status": "wartet", "wartet_auf": "user:mensch@example.test",
            "wartet_was": "Testrechner mit Heinz klären.", "wartet_kurz": "Testrechner klären",
            "wartet_gruppe": "issue:4382", "version": 6}}))

    async def test_wartegruppe_422_der_project_api_durchgereicht(self):
        """Keine zweite Regel im Werkzeug: Ein Fehler der project-api kommt unverändert zurück, ohne Wiederholung."""
        self.antworten[ABSCHNITT] = {"id": 7, "version": 6}
        self.fehler[("PATCH", "/api/v1/aufgaben/7")] = [_http_fehler(422, "feld_ungueltig")]
        ergebnis = await self.fehler_von("paket_status", {"post_id": 6725, "section_id": "t-562624f27c5b",
                                                    "status": "in_arbeit", "wartet_gruppe": "issue:4382"})
        self.assertIn("feld_ungueltig", ergebnis)
        patches = [c for c in self.calls if c[0] == "PATCH"]
        self.assertEqual(len(patches), 1)
        self.assertEqual(patches[0][2]["json_body"]["wartet_gruppe"], "issue:4382")

    async def test_wartet_mit_geht_unveraendert_an_die_project_api(self):
        """#7965: `wartet_mit` landet im PATCH-Rumpf, geprüft wird nur in der project-api.
        Gegenprobe: am alten Stand kannte das Werkzeug den Parameter nicht."""
        self.antworten[ABSCHNITT] = {"id": 7, "version": 6}
        await self.rufe("paket_status", {
            "post_id": 6725, "section_id": "t-562624f27c5b", "status": "wartet",
            "wartet_auf": "user:mensch@example.test", "wartet_kurz": "UI-Test lesen", "wartet_mit": "Skydive"})
        self.assertEqual(self.calls[-1], ("PATCH", "/api/v1/aufgaben/7", {"json_body": {
            "status": "wartet", "wartet_auf": "user:mensch@example.test", "wartet_kurz": "UI-Test lesen",
            "wartet_mit": "Skydive", "version": 6}}))

    async def test_ohne_aenderung_kein_aufruf(self):
        ergebnis = await self.fehler_von("paket_status", {"post_id": 6725, "section_id": "t-562624f27c5b"})
        self.assertIn("nichts zu ändern", str(ergebnis))
        self.assertEqual(self.calls, [])

    async def test_veraltet_einmal_nachladen(self):
        self.antworten[ABSCHNITT] = [{"id": 7, "version": 3}, {"id": 7, "version": 4}]
        self.fehler[("PATCH", "/api/v1/aufgaben/7")] = [_http_fehler(409, "veraltet"), None]
        await self.rufe("paket_status", {"post_id": 6725, "section_id": "t-562624f27c5b", "status": "erledigt",
                                         "notiz": "Werkzeuge ausgerollt."})
        patches = [c for c in self.calls if c[0] == "PATCH"]
        self.assertEqual([p[2]["json_body"]["version"] for p in patches], [3, 4])
        self.assertEqual(len([c for c in self.calls if c[0] == "GET"]), 2)

    async def test_zweites_veraltet_geht_durch(self):
        self.antworten[ABSCHNITT] = [{"id": 7, "version": 3}, {"id": 7, "version": 4}]
        self.fehler[("PATCH", "/api/v1/aufgaben/7")] = [_http_fehler(409, "veraltet"), _http_fehler(409, "veraltet")]
        ergebnis = await self.fehler_von("paket_status", {"post_id": 6725, "section_id": "t-562624f27c5b",
                                                    "status": "in_arbeit"})
        self.assertIn("veraltet", str(ergebnis))
        self.assertEqual(len([c for c in self.calls if c[0] == "PATCH"]), 2)

    async def test_403_ohne_wiederholung_durchgereicht(self):
        self.antworten[ABSCHNITT] = {"id": 7, "version": 3}
        self.fehler[("PATCH", "/api/v1/aufgaben/7")] = [_http_fehler(403, "nicht_zustaendig")]
        ergebnis = await self.fehler_von("paket_status", {"post_id": 6725, "section_id": "t-562624f27c5b",
                                                    "status": "in_arbeit"})
        self.assertIn("nicht_zustaendig", str(ergebnis))
        self.assertEqual(len([c for c in self.calls if c[0] == "PATCH"]), 1)

    async def test_abschnitt_ohne_aufgabe_404_durchgereicht(self):
        self.fehler[ABSCHNITT] = [_http_fehler(404, "aufgabe_unbekannt")]
        ergebnis = await self.fehler_von("paket_status", {"post_id": 6725, "section_id": "t-562624f27c5b",
                                                    "status": "in_arbeit"})
        self.assertIn("aufgabe_unbekannt", str(ergebnis))
        self.assertEqual([c[0] for c in self.calls], ["GET"])

    async def test_aufgabe_anlegen(self):
        await self.rufe("aufgabe_anlegen", {"titel": "Angebot prüfen", "zustaendig": "agent:Cloud",
                                            "faellig": "2026-12-03", "prioritaet": "hoch", "status": "open"})
        self.assertEqual(self.calls, [("POST", "/api/v1/aufgaben", {"json_body": {
            "titel": "Angebot prüfen", "zustaendig": "agent:Cloud", "faellig": "2026-12-03",
            "prioritaet": "hoch", "status": "offen"}})])

    async def test_aufgabe_aendern_mit_und_ohne_version(self):
        await self.rufe("aufgabe_aendern", {"aufgabe_id": 32, "version": 2, "prioritaet": "dringend"})
        self.assertEqual(self.calls, [("PATCH", "/api/v1/aufgaben/32",
                                       {"json_body": {"prioritaet": "dringend", "version": 2}})])
        self.calls.clear()
        self.antworten[("GET", "/api/v1/aufgaben/32")] = {"id": 32, "version": 6}
        await self.rufe("aufgabe_aendern", {"aufgabe_id": 32, "leeren": ["faellig", "zustaendig"]})
        self.assertEqual(self.calls, [
            ("GET", "/api/v1/aufgaben/32", {}),
            ("PATCH", "/api/v1/aufgaben/32", {"json_body": {"faellig": None, "zustaendig": None, "version": 6}}),
        ])

    async def test_wiederholung_im_werkzeugvertrag(self):
        werkzeuge = {t.name: t for t in await self.mcp.list_tools()}
        for name in ("aufgabe_anlegen", "aufgabe_aendern"):
            werkzeug = werkzeuge[name]
            self.assertIn("wiederholung", werkzeug.inputSchema["properties"])
            self.assertNotIn("wiederholung", werkzeug.inputSchema.get("required", []))
            for wort in ("monatlich", "leer", "faellig", "Einzelaufgaben", "Monatsende"):
                self.assertIn(wort, werkzeug.description)

    async def test_wiederholung_nur_bei_angabe(self):
        """#6427: Eine ältere project-api lehnt selbst ein unbekanntes Feld mit null ab."""
        for zusatz in ({}, {"wiederholung": None}, {"wiederholung": "monatlich"}):
            erwartet = {"wiederholung": "monatlich"} if zusatz.get("wiederholung") else {}
            daten = {"titel": "Skripte proben", "faellig": "2027-01-31"}
            self.calls.clear()
            await self.rufe("aufgabe_anlegen", {**daten, **zusatz})
            await self.rufe("aufgabe_aendern", {"aufgabe_id": 7, "version": 3, **daten, **zusatz})
            self.assertEqual(self.calls, [
                ("POST", "/api/v1/aufgaben", {"json_body": {**daten, **erwartet}}),
                ("PATCH", "/api/v1/aufgaben/7", {"json_body": {**daten, **erwartet, "version": 3}}),
            ])

    async def test_wiederholung_fehler_der_project_api(self):
        for status, code in ((422, "feld_ungueltig"), (403, "nicht_zustaendig")):
            self.calls.clear()
            self.fehler[("PATCH", "/api/v1/aufgaben/7")] = [_http_fehler(status, code)]
            args = {"aufgabe_id": 7, "version": 2, "wiederholung": "taeglich" if status == 422 else "monatlich"}
            self.assertIn(code, await self.fehler_von("aufgabe_aendern", args))
            self.assertEqual(len(self.calls), 1)
            self.assertEqual(self.calls[0][2]["json_body"]["wiederholung"], args["wiederholung"])

    async def test_aufgabe_aendern_mit_version_kein_nachladen(self):
        self.fehler[("PATCH", "/api/v1/aufgaben/32")] = [_http_fehler(409, "veraltet")]
        ergebnis = await self.fehler_von("aufgabe_aendern", {"aufgabe_id": 32, "version": 2, "titel": "Neu"})
        self.assertIn("veraltet", str(ergebnis))
        self.assertEqual([c[0] for c in self.calls], ["PATCH"])

    async def test_leeren_nur_erlaubte_felder(self):
        for leeren in (["titel"], ["status"], ["faellig"]):
            self.calls.clear()
            args = {"aufgabe_id": 32, "leeren": leeren}
            if leeren == ["faellig"]:
                args["faellig"] = "2026-12-24"
            ergebnis = await self.fehler_von("aufgabe_aendern", args)
            self.assertIn("leeren", str(ergebnis))
            self.assertEqual(self.calls, [])

    async def test_lesen_und_eigene_liste(self):
        await self.rufe("aufgabe_lesen", {"aufgabe_id": 32})
        await self.rufe("aufgaben_meine", {})
        self.assertEqual([c[:2] for c in self.calls], [("GET", "/api/v1/aufgaben/32"), ("GET", "/api/v1/aufgaben/meine")])


def test_echter_weg_im_gateway(monkeypatch):
    """projekt-MCP -> call_projekt_api -> _fetch_json: das Agenten-JWT geht unverändert durch, ein 409 der
    project-api wird als solches erkannt (einmal nachladen), und Content bekommt keinen Aufruf."""
    import server

    anfragen = []
    versionen = iter([3, 4])

    def handler(request: httpx.Request) -> httpx.Response:
        anfragen.append((request.method, request.url.path, request.headers.get("authorization"),
                         json.loads(request.content) if request.content else None))
        if request.method == "GET":
            return httpx.Response(200, json={"id": 7, "version": next(versionen)})
        if len([a for a in anfragen if a[0] == "PATCH"]) == 1:
            return httpx.Response(409, json={"detail": {"code": "veraltet", "text": "Version passt nicht."}})
        return httpx.Response(200, json={"id": 7, "version": 5, "status": "in_arbeit"})

    echter_client = httpx.AsyncClient
    monkeypatch.setattr(server.httpx, "AsyncClient",
                        lambda **kw: echter_client(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(server, "_caller_auth_headers",
                        lambda api_key_fallback="": {"Authorization": "Bearer agenten-jwt"})
    monkeypatch.setattr(server, "PROJEKT_API_BASE", "https://project.example/agenten")

    ergebnis = asyncio.run(server.projekt_mcp.call_tool(
        "paket_status", {"post_id": 6725, "section_id": "t-562624f27c5b", "status": "in_progress"}))
    assert "in_arbeit" in str(ergebnis) and "veraltet" not in str(ergebnis)
    assert [(m, p) for m, p, _, _ in anfragen] == [
        ("GET", "/agenten/api/v1/aufgaben/abschnitt/6725/t-562624f27c5b"),
        ("PATCH", "/agenten/api/v1/aufgaben/7"),
        ("GET", "/agenten/api/v1/aufgaben/abschnitt/6725/t-562624f27c5b"),
        ("PATCH", "/agenten/api/v1/aufgaben/7"),
    ]
    assert {a for _, _, a, _ in anfragen} == {"Bearer agenten-jwt"}
    assert [b for m, _, _, b in anfragen if m == "PATCH"] == [{"status": "in_arbeit", "version": 3},
                                                              {"status": "in_arbeit", "version": 4}]


def test_wartegruppe_auf_dem_echten_weg_im_gateway(monkeypatch):
    """#4609: projekt-MCP -> call_projekt_api -> _fetch_json. `wartet_gruppe` steht im PATCH an die project-api,
    mit dem Agenten-JWT. Gegenprobe: am alten Stand verwarf das Werkzeug den Parameter still, der PATCH ging
    ohne ihn hinaus."""
    import server

    anfragen = []

    def handler(request: httpx.Request) -> httpx.Response:
        anfragen.append((request.method, request.url.path, request.headers.get("authorization"),
                         json.loads(request.content) if request.content else None))
        if request.method == "GET":
            return httpx.Response(200, json={"id": 7, "version": 2})
        return httpx.Response(200, json={"id": 7, "version": 3, "status": "wartet", "wartet_gruppe": "issue:4382"})

    echter_client = httpx.AsyncClient
    monkeypatch.setattr(server.httpx, "AsyncClient",
                        lambda **kw: echter_client(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(server, "_caller_auth_headers",
                        lambda api_key_fallback="": {"Authorization": "Bearer agenten-jwt"})
    monkeypatch.setattr(server, "PROJEKT_API_BASE", "https://project.example/agenten")

    asyncio.run(server.projekt_mcp.call_tool("paket_status", {
        "post_id": 6725, "section_id": "t-562624f27c5b", "status": "wartet",
        "wartet_auf": "user:mensch@example.test", "wartet_was": "Testrechner mit Heinz klären.",
        "wartet_kurz": "Testrechner klären", "wartet_gruppe": "issue:4382"}))
    assert [(m, p) for m, p, _, _ in anfragen] == [
        ("GET", "/agenten/api/v1/aufgaben/abschnitt/6725/t-562624f27c5b"),
        ("PATCH", "/agenten/api/v1/aufgaben/7"),
    ]
    assert {a for _, _, a, _ in anfragen} == {"Bearer agenten-jwt"}
    assert anfragen[1][3] == {"status": "wartet", "wartet_auf": "user:mensch@example.test",
                              "wartet_was": "Testrechner mit Heinz klären.", "wartet_kurz": "Testrechner klären",
                              "wartet_gruppe": "issue:4382", "version": 2}


def test_wiederholung_im_gateway_beenden(monkeypatch):
    """Der leere Text muss auch nach dem automatischen Lesen der Version im PATCH stehen."""
    import server

    anfragen = []

    def handler(request):
        anfragen.append((request.method, request.url.path, json.loads(request.content) if request.content else None))
        return httpx.Response(200, json={"id": 7, "version": 3})

    client = httpx.AsyncClient
    monkeypatch.setattr(server.httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(server, "_caller_auth_headers", lambda **kw: {"Authorization": "Bearer test-only"})
    monkeypatch.setattr(server, "PROJEKT_API_BASE", "https://project.example/agenten")
    asyncio.run(server.projekt_mcp.call_tool("aufgabe_aendern", {"aufgabe_id": 7, "wiederholung": ""}))
    assert anfragen == [
        ("GET", "/agenten/api/v1/aufgaben/7", None),
        ("PATCH", "/agenten/api/v1/aufgaben/7", {"version": 3, "wiederholung": ""}),
    ]


def test_projekt_server_traegt_die_aufgabenwerkzeuge():
    import server
    namen = {t.name for t in asyncio.run(server.projekt_mcp.list_tools())}
    assert {"paket_status", "aufgabe_anlegen", "aufgabe_aendern", "aufgabe_lesen", "aufgaben_meine"} <= namen
