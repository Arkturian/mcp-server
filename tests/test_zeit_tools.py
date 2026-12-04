"""zeit_tag (cloud-MCP, Post #5880): Tagesantwort von cloud-api in Summen.

Die Groessengrenze wird gegen einen ERZEUGTEN Tag belegt (fester Seed), nie gegen
echte Daten: Agentennamen, Ordner und Zeiten einer echten Antwort sind Kunden- und
Arbeitsdaten und gehoeren in kein Repository, auch nicht pseudonymisiert (Cloud
11.11.2026). Der Erzeuger hat die Form der echten Antwort vom 11.11. bis 22:17:
1882 Zuege, 374 Bloecke, 122 Abschnitte, 71 Ordner, 36 Agenten, Feldlaengen wie
dort oder laenger (Namen, Pfade, Zahlen), also eher zu gross als zu klein.
"""
from __future__ import annotations

import asyncio
import json
import random
import unittest
from datetime import datetime, timedelta, timezone

from mcp.server.fastmcp import FastMCP

from zeit_tools import (MAX_AGENTEN, MAX_ZUEGE, TOP_ORDNER, ZIEL_BYTES, aufgabe_setzen_body,
                        register_zeit_tools, tag_zusammenfassen)

TAG_BEGINN = datetime(2026, 11, 10, 23, 0, tzinfo=timezone.utc)      # 11.11. 00:00 in Wien
ARTEN = (("agent", 619), ("mensch", 521), ("direkt", 487), (None, 136), ("system", 95), ("queue", 24))


def _iso(t: datetime) -> str:
    return t.isoformat(timespec="microseconds")


def _laenge(text: str, n: int, fuell: str = "x") -> str:
    return (text + "-" + fuell * n)[:n] if len(text) < n else text


def erzeugter_tag(zuege: int = 1882, bloecke: int = 374, abschnitte: int = 122, ordner: int = 71,
                  agenten: int = 36, seed: int = 11112026) -> dict:
    """Ein voller Tag in der Form von GET /api/usage/tag, ohne echte Daten."""
    r = random.Random(seed)
    namen = [_laenge(f"agent-{i + 1:02d}", 8 + (i * 7) % 12) for i in range(agenten)]   # 8..19 Zeichen
    gewicht = [1 / (i + 1) ** 1.1 for i in range(agenten)]                            # wenige viel, viele wenig
    personen = ["person1@beispiel.test", "person2@beispiel.test"]
    arten = [a for a, _ in ARTEN]
    zl = []
    for _ in range(zuege):
        agent = r.choices(namen, gewicht)[0]
        art = r.choices(arten, [n for _, n in ARTEN])[0]
        beginn = TAG_BEGINN + timedelta(seconds=r.uniform(0, 22 * 3600))
        dauer = None if r.random() < 0.001 else min(9000.0, r.lognormvariate(3.0, 1.6))
        tokens = None if r.random() < 0.001 else {
            "anfragen": r.randint(1, 40), "input": r.randint(0, 99_999), "output": int(r.lognormvariate(7.2, 1.0)),
            "cache_read": r.randint(0, 24_999_999), "cache_write": r.randint(0, 999_999), "reasoning": r.randint(0, 9_999)}
        hinzu = r.randint(1, 814) if r.random() < 0.05 else 0
        zl.append({"turn_id": f"p3:{r.getrandbits(128):032x}"[:39], "agent": agent, "node": "knoten-01",
                   "beginn": _iso(beginn), "ende": _iso(beginn + timedelta(seconds=dauer or 0)),
                   "dauer_s": dauer, "ausloeser_art": art,
                   "ausloeser": r.choice(personen) if art == "mensch" else (r.choice(namen) if art == "agent" else None),
                   "zeilen": {"dateien": 1 if hinzu else 0, "hinzu": hinzu, "geaendert": 0, "entfernt": 0},
                   "tokens": tokens})
    zl.sort(key=lambda z: z["beginn"])
    bl = [{"quelle": r.choice(("portal", "extension")), "geraet": f"geraet{r.randint(1, 6)}",
           "beginn": _iso(TAG_BEGINN + timedelta(minutes=900 + i * 3)),
           "ende": _iso(TAG_BEGINN + timedelta(minutes=902 + i * 3)), "zustand": "aktiv",
           "kontext": {"agenten": [r.choice(namen)], "host": f"host{r.randint(1, 12)}.beispiel.test"},
           "herkunft": "gemessen", "mandant": "", } for i in range(bloecke)]
    ab = [{"beginn": _iso(TAG_BEGINN + timedelta(minutes=900 + i * 8)),
           "ende": _iso(TAG_BEGINN + timedelta(minutes=905 + i * 8)),
           "zustand": "passiv" if i % 20 == 19 else "aktiv"} for i in range(abschnitte)]
    od = sorted(({"ordner": _laenge(f"/home/nutzer/code/projekt-{i + 1:02d}/src", 32 + (i * 13) % 46, "y"),
                  "zuege": r.randint(1, 17), "agenten": r.randint(1, 2), "dateien": r.randint(1, 26),
                  "hinzu": r.randint(0, 1100), "geaendert": r.randint(0, 99), "entfernt": r.randint(0, 99)}
                 for i in range(ordner)), key=lambda o: -(o["hinzu"] + o["geaendert"] + o["entfernt"]))
    return {"person": personen[0], "datum": "2026-11-11", "zeitzone": "Europe/Vienna",
            "von": _iso(TAG_BEGINN), "bis": _iso(TAG_BEGINN + timedelta(days=1)), "hinweis": None,
            "mensch": {"bloecke": bl, "vereinigt": {"aktiv_s": 16783, "passiv_s": 45, "abschnitte": ab}},
            "agenten": zl, "ordner": od,
            "summen": {"mensch_aktiv_s": 16783, "mensch_passiv_s": 45, "zuege": zuege, "zuege_von_person": 153,
                       "agenten": agenten, "agent_s": 119397,
                       "tokens": {"anfragen": 7546, "input": 4547259, "output": 5071074, "cache_read": 2985283558,
                                  "cache_write": 29194117, "reasoning": 158709},
                       "zeilen": {"dateien": 194, "hinzu": 14976, "geaendert": 255, "entfernt": 61}}}


def _bytes(o) -> int:
    return len(json.dumps(o, ensure_ascii=False).encode("utf-8"))


def _zug(tid, agent, beginn, dauer, art=None, wer=None, output=0, hinzu=0):
    return {"turn_id": tid, "agent": agent, "node": "mac", "beginn": beginn, "ende": None,
            "dauer_s": dauer, "ausloeser_art": art, "ausloeser": wer,
            "zeilen": {"dateien": 1, "hinzu": hinzu, "geaendert": 0, "entfernt": 0},
            "tokens": {"anfragen": 1, "input": 10, "output": output, "cache_read": 0,
                       "cache_write": 0, "reasoning": 0}}


def _kleiner_tag(zuege=None, ordner=None) -> dict:
    return {
        "person": "alex@x.at", "datum": "2026-11-11", "zeitzone": "Europe/Vienna",
        "von": "2026-11-10T23:00:00+00:00", "bis": "2026-11-11T23:00:00+00:00", "hinweis": None,
        "mensch": {"bloecke": [{"quelle": "portal"}],
                   "vereinigt": {"aktiv_s": 600, "passiv_s": 60, "abschnitte": [
                       {"beginn": "2026-11-11T14:00:00+00:00", "ende": "2026-11-11T14:10:00+00:00",
                        "zustand": "aktiv"}]}},
        "agenten": zuege if zuege is not None else [
            _zug("u1", "A", "2026-11-11T08:00:00+00:00", 60, "mensch", "alex@x.at", output=5, hinzu=3),
            _zug("u2", "A", "2026-11-11T09:00:00+00:00", 30, "agent", "Cloud", output=1),
            _zug("u3", "B", "2026-11-11T10:00:00+00:00", 300, "mensch", "tommy@x.at")],
        "ordner": ordner if ordner is not None else [{"ordner": "/r", "zuege": 1, "agenten": 1, "dateien": 1,
                                                      "hinzu": 3, "geaendert": 0, "entfernt": 0}],
        "summen": {"zuege": 3},
    }


class Verdichten(unittest.TestCase):
    def test_agenten_je_name_mit_summen(self):
        out = tag_zusammenfassen(_kleiner_tag())
        self.assertEqual([a["agent"] for a in out["agenten"]], ["B", "A"])        # nach Dauer
        a = out["agenten"][1]
        self.assertEqual((a["zuege"], a["von_person"], a["dauer_s"], a["zeilen"]), (2, 1, 90, 3))
        self.assertEqual(a["tokens"]["output"], 6)
        self.assertEqual(out["agenten"][0]["von_person"], 0)                       # Tommys Zug zaehlt nicht

    def test_mensch_als_vereinigung_in_ortszeit(self):
        m = tag_zusammenfassen(_kleiner_tag())["mensch"]
        self.assertEqual(m["abschnitte"], [["15:00", "15:10", "aktiv"]])          # UTC+1 im November
        self.assertEqual((m["aktiv_s"], m["passiv_s"], m["bloecke"]), (600, 60, 1))

    def test_top_ordner_und_gesamtzahl(self):
        ordner = [{"ordner": f"/o{i}", "zuege": 1, "agenten": 1, "dateien": 1, "hinzu": 100 - i,
                   "geaendert": 0, "entfernt": 0} for i in range(25)]
        out = tag_zusammenfassen(_kleiner_tag(ordner=ordner))
        self.assertEqual([o["ordner"] for o in out["ordner"]], [f"/o{i}" for i in range(TOP_ORDNER)])
        self.assertEqual(out["ordner_gesamt"], 25)

    def test_zuege_nur_auf_wunsch(self):
        self.assertNotIn("zuege", tag_zusammenfassen(_kleiner_tag()))
        out = tag_zusammenfassen(_kleiner_tag(), zuege=True)
        self.assertEqual([z["agent"] for z in out["zuege"]], ["A", "A", "B"])
        self.assertEqual(out["zuege_hinweis"], "alle 3 Zuege")
        self.assertEqual(out["zuege"][0]["beginn"], "09:00:00")

    def test_zuege_gekuerzt_auf_die_laengsten(self):
        viele = [_zug(f"u{i}", "A", f"2026-11-11T{8 + i // 60:02d}:{i % 60:02d}:00+00:00", i)
                 for i in range(MAX_ZUEGE + 30)]
        out = tag_zusammenfassen(_kleiner_tag(zuege=viele), zuege=True)
        self.assertEqual(len(out["zuege"]), MAX_ZUEGE)
        self.assertEqual(min(z["dauer_s"] for z in out["zuege"]), 30)               # die 50 laengsten
        self.assertEqual([z["dauer_s"] for z in out["zuege"]], list(range(30, 80)))  # nach Beginn = nach Dauer hier
        self.assertEqual(out["zuege_hinweis"], f"{MAX_ZUEGE} von {MAX_ZUEGE + 30} Zuegen, "
                                               "die laengsten, nach Beginn sortiert")


class VollerTag(unittest.TestCase):
    """Groessengrenze gegen einen erzeugten vollen Tag (Cloud 11.11.2026: unter ~20 KB)."""

    @classmethod
    def setUpClass(cls):
        cls.tag = erzeugter_tag()

    def test_erzeuger_hat_die_form_eines_vollen_tages(self):
        self.assertEqual(len(self.tag["agenten"]), 1882)
        self.assertEqual(len(self.tag["mensch"]["bloecke"]), 374)
        self.assertEqual(len(self.tag["ordner"]), 71)
        self.assertEqual(len({z["agent"] for z in self.tag["agenten"]}), 36)
        self.assertGreater(_bytes(self.tag), 800_000)                     # echt: 964 KB
        self.assertEqual(erzeugter_tag(), self.tag)                        # fester Seed

    def test_doppelt_so_viele_agenten_bleiben_unter_der_grenze(self):
        """Die Grenze darf nicht an der Zahl der Agenten haengen."""
        tag = erzeugter_tag(agenten=72, zuege=3000, seed=7)
        out = tag_zusammenfassen(tag, zuege=True)
        self.assertEqual(len(out["agenten"]), MAX_AGENTEN + 1)
        self.assertLess(_bytes(out), ZIEL_BYTES)

    def test_summen_unter_der_grenze(self):
        self.assertLess(_bytes(tag_zusammenfassen(self.tag)), ZIEL_BYTES)

    def test_mit_zuegen_unter_der_grenze(self):
        out = tag_zusammenfassen(self.tag, zuege=True)
        self.assertEqual(len(out["zuege"]), MAX_ZUEGE)
        self.assertIn(f"von {len(self.tag['agenten'])} Zuegen", out["zuege_hinweis"])
        self.assertLess(_bytes(out), ZIEL_BYTES)

    def test_nichts_geht_beim_verdichten_verloren(self):
        out = tag_zusammenfassen(self.tag)
        self.assertEqual(len(out["agenten"]), MAX_AGENTEN + 1)
        self.assertEqual(out["agenten"][-1]["agent"], f"+{36 - MAX_AGENTEN} weitere")
        self.assertEqual(sum(a["zuege"] for a in out["agenten"]), len(self.tag["agenten"]))
        self.assertEqual(sum(a["zeilen"] for a in out["agenten"]),
                         sum(sum(z["zeilen"].values()) - z["zeilen"]["dateien"] for z in self.tag["agenten"]))
        self.assertEqual(out["summen"], self.tag["summen"])
        self.assertEqual(len(out["mensch"]["abschnitte"]),
                         len(self.tag["mensch"]["vereinigt"]["abschnitte"]))


def _geliefert(ergebnis) -> str:
    """Der Text, den der Agent wirklich bekommt (call_tool liefert je nach mcp-Version
    eine Liste oder ein Paar aus Liste und strukturiertem Inhalt)."""
    teile = ergebnis[0] if isinstance(ergebnis, tuple) else ergebnis
    return "".join(getattr(t, "text", "") for t in teile)


class GeliefertesFormat(unittest.IsolatedAsyncioTestCase):
    """Gemessen wird, was durch FastMCP hinausgeht, nicht ein json.dumps im Test:
    Am 11.11. lag die Pruefung bei 17,4 KB, geliefert wurden 27,5 KB (eingerueckt)."""

    async def asyncSetUp(self):
        tag = erzeugter_tag()

        async def transport(method, path, **kwargs):
            return tag
        self.mcp = FastMCP("isolated-zeit-format")
        register_zeit_tools(self.mcp, transport)

    async def test_geliefert_unter_der_grenze(self):
        for zuege in (False, True):
            text = _geliefert(await self.mcp.call_tool("zeit_tag", {"person": "p@x.at", "zuege": zuege}))
            self.assertLess(len(text.encode("utf-8")), ZIEL_BYTES, f"zuege={zuege}")

    async def test_geliefert_ist_kompaktes_json(self):
        text = _geliefert(await self.mcp.call_tool("zeit_tag", {"person": "p@x.at"}))
        self.assertNotIn("\n", text)
        self.assertEqual(json.loads(text)["summen"]["zuege"], 1882)


class Werkzeug(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []
        self.antwort = _kleiner_tag()

        async def transport(method, path, **kwargs):
            self.calls.append((method, path, kwargs))
            return self.antwort

        self.mcp = FastMCP("isolated-zeit")
        register_zeit_tools(self.mcp, transport)

    async def test_ruft_die_tagesroute_mit_person_und_datum(self):
        await self.mcp.call_tool("zeit_tag", {"datum": " 2026-11-11 ", "person": "alex@x.at"})
        self.assertEqual(self.calls, [("GET", "/api/usage/tag",
                                       {"params": {"datum": "2026-11-11", "person": "alex@x.at"},
                                        "timeout": 90})])

    async def test_leere_angaben_gehen_nicht_mit(self):
        await self.mcp.call_tool("zeit_tag", {})
        self.assertEqual(self.calls[0][2]["params"], {})

    async def test_fremde_antwort_unveraendert(self):
        self.antwort = {"detail": "x"}
        out = str(await self.mcp.call_tool("zeit_tag", {"person": "a@b.at"}))
        self.assertIn("detail", out)
        self.assertNotIn("agenten", out)                 # nicht verdichtet, nichts erfunden

    async def test_beschreibung_nennt_personendaten_und_pflicht_person(self):
        tool = {t.name: t for t in await self.mcp.list_tools()}["zeit_tag"]
        self.assertIn("Personendatum", tool.description)
        self.assertIn("`person`", tool.description)


def _quellen():
    """`quellen` in der Form von cloud-api (Post #5898, Nachtrag Zugriffsregel)."""
    return [{"foederation": "arkturian", "status": "ok", "umfang": "alles"},
            {"foederation": "p3", "status": "ok", "umfang": "eigene", "bloecke": 12, "zuege": 70},
            {"foederation": "ele", "status": "verweigert", "grund": "usage_lesen_aus"},
            {"foederation": "x", "status": "keine_antwort", "grund": "keine Antwort in 20 s"}]


class Foederationen(unittest.IsolatedAsyncioTestCase):
    """Andere Foederationen ueber die Bruecke (Post #5898)."""

    async def asyncSetUp(self):
        self.calls = []
        self.antwort = {**erzeugter_tag(), "quellen": _quellen()}

        async def transport(method, path, **kwargs):
            self.calls.append(kwargs)
            return self.antwort
        self.mcp = FastMCP("isolated-zeit-foed")
        register_zeit_tools(self.mcp, transport)

    async def test_foederationen_geht_mit(self):
        await self.mcp.call_tool("zeit_tag", {"person": "p@x.at", "foederationen": " p3 "})
        self.assertEqual(self.calls[0]["params"], {"person": "p@x.at", "foederationen": "p3"})

    async def test_quellen_mit_status_und_grund(self):
        q = json.loads(_geliefert(await self.mcp.call_tool("zeit_tag", {"person": "p@x.at"})))["quellen"]
        self.assertEqual([(x["foederation"], x["status"]) for x in q],
                         [("arkturian", "ok"), ("p3", "ok"), ("ele", "verweigert"), ("x", "keine_antwort")])
        self.assertEqual(q[2]["grund"], "usage_lesen_aus")
        self.assertEqual(q[1], {"foederation": "p3", "status": "ok", "umfang": "eigene", "bloecke": 12, "zuege": 70})

    async def test_umfang_geht_mit(self):
        self.antwort = {**erzeugter_tag(), "umfang": "alles"}
        self.assertEqual(json.loads(_geliefert(await self.mcp.call_tool("zeit_tag", {"person": "p@x.at"})))["umfang"],
                         "alles")

    async def test_beschreibung_nennt_das_recht(self):
        tool = {t.name: t for t in await self.mcp.list_tools()}["zeit_tag"]
        self.assertIn("zeit:lesen", tool.description)
        self.assertNotIn("benannten Agenten", tool.description)

    async def test_mit_quellen_unter_der_grenze(self):
        for zuege in (False, True):
            text = _geliefert(await self.mcp.call_tool("zeit_tag", {"person": "p@x.at", "zuege": zuege}))
            self.assertLess(len(text.encode("utf-8")), ZIEL_BYTES, f"zuege={zuege}")

    async def test_ohne_quellen_kein_feld(self):
        self.antwort = erzeugter_tag()
        self.assertNotIn("quellen", json.loads(_geliefert(await self.mcp.call_tool("zeit_tag", {"person": "p@x.at"}))))


class ImServer(unittest.TestCase):
    def test_im_cloud_mcp_registriert(self):
        import os
        os.environ.setdefault("MCP_SERVERS", "cloud")
        import server
        namen = {t.name for t in asyncio.run(server.cloud_mcp.list_tools())}
        self.assertIn("zeit_tag", namen)
        self.assertIn("token_lage", namen)
        self.assertIn("aufgabe", namen)


if __name__ == "__main__":
    unittest.main()


def _entwurf():
    """Antwort von cloud-api GET /api/usage/tagesentwurf (erfunden, Form echt)."""
    p = lambda pid, *pfad, art="ordner": {"id": pid, "name": pfad[-1], "pfad": list(pfad), "art": art}  # noqa: E731
    return {
        "person": "alex@x.at", "datum": "2026-11-12", "zeitzone": "Europe/Vienna", "umfang": "alles",
        "quellen": [{"foederation": "arkturian", "status": "ok", "umfang": "alles"}],
        "eintraege": [
            {"von": "2026-11-12T08:00:00+00:00", "bis": "2026-11-12T08:30:00+00:00", "von_lokal": "09:00",
             "bis_lokal": "09:30", "dauer_s": 1800, "projekt": p("a", "AgentOS", "Portal & Apps"),
             "zuordnung": {"art": "agent", "sicherheit": 0.8, "grund": "x"}, "vorschlag": None,
             "nebenbei": [p("o", "O'Neal")], "notiz": "Eingaben an CloudV2 (3)", "eingaben": 3,
             "agenten": [], "websites": [], "zeilen": {}},
            {"von": "2026-11-12T09:00:00+00:00", "bis": "2026-11-12T09:10:00+00:00", "von_lokal": "10:00",
             "bis_lokal": "10:10", "dauer_s": 600, "projekt": None,
             "zuordnung": {"art": "offen", "sicherheit": 0.0, "grund": "keine Regel passt"},
             "vorschlag": {"projekt": p("o", "O'Neal"), "sicherheit": 0.41, "quelle": "jev"},
             "nebenbei": [], "notiz": "", "eingaben": 0, "agenten": [], "websites": [], "zeilen": {}},
        ],
        "summen": {"aktiv_s": 2400, "zugeordnet_s": 1800, "ohne_ordner_s": 0, "offen_s": 600, "passiv_s": 60,
                   "je_projekt": [{**p("a", "AgentOS", "Portal & Apps"), "sekunden": 1800}]},
        "jev": {"agenten": {"gefragt": 0}, "bloecke": {"gefragt": 1, "neu_gefragt": 1, "ok": True}},
    }


class Tagesentwurf(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []
        self.antwort = _entwurf()

        async def transport(method, path, **kwargs):
            self.calls.append((method, path, kwargs))
            return self.antwort
        self.mcp = FastMCP("isolated-zeit-entwurf")
        register_zeit_tools(self.mcp, transport)

    async def test_ruft_die_entwurfsroute(self):
        await self.mcp.call_tool("zeit_tagesentwurf", {"person": "alex@x.at", "datum": "2026-11-12", "jev": False})
        self.assertEqual(self.calls, [("GET", "/api/usage/tagesentwurf",
                                       {"params": {"datum": "2026-11-12", "person": "alex@x.at", "jev": "false"},
                                        "timeout": 90})])

    async def test_kompakt_je_block_eine_zeile(self):
        d = json.loads(_geliefert(await self.mcp.call_tool("zeit_tagesentwurf", {"person": "alex@x.at"})))
        self.assertEqual(d["eintraege"][0], {"von": "09:00", "bis": "09:30", "min": 30,
                                             "projekt": "AgentOS › Portal & Apps", "art": "agent",
                                             "sicherheit": 0.8, "notiz": "Eingaben an CloudV2 (3)",
                                             "nebenbei": ["O'Neal"]})
        self.assertEqual(d["eintraege"][1]["vorschlag"], {"projekt": "O'Neal", "sicherheit": 0.41})
        self.assertNotIn("projekt", d["eintraege"][1])
        self.assertEqual(d["summen"]["je_projekt"], [{"projekt": "AgentOS › Portal & Apps", "art": "ordner", "min": 30}])
        self.assertEqual(d["summen"]["offen_s"], 600)

    async def test_fremde_antwort_unveraendert(self):
        self.antwort = {"detail": "nur die eigene Zeit, sonst Recht zeit:lesen"}
        self.assertIn("zeit:lesen", str(await self.mcp.call_tool("zeit_tagesentwurf", {"person": "a@b.at"})))

    async def test_beschreibung(self):
        tool = {t.name: t for t in await self.mcp.list_tools()}["zeit_tagesentwurf"]
        for wort in ("Personendatum", "`person`", "ohne_ordner", "nebenbei", "keine_freigabe", "Kundeninstanz"):
            self.assertIn(wort, tool.description)


def _woche():
    """Form von GET /api/usage/woche (cloud-api, #3089), erfundene Werte."""
    def arbeit(n, h, out, hinzu=0):
        return {"zuege": n, "dauer_h": h, "output": out, "zeilen": {"hinzu": hinzu, "geaendert": 0, "entfernt": 0}}
    pf = {"id": "a", "name": "Portal & Apps", "pfad": ["AgentOS", "Portal & Apps"], "art": "ordner"}
    return {"person": "alex@x.at", "von": "2026-11-09", "bis": "2026-11-10", "zeitzone": "Europe/Vienna",
            "umfang": "alles", "einheit": "Stunden",
            "woche": {"tage": 2, "tage_gemessen": {"mensch": 1, "agenten": 2, "kette": 1},
                      "mensch": {"aktiv_h": 1.5, "passiv_h": 0.2, "zugeordnet_h": 1.0, "ohne_ordner_h": 0.0,
                                 "offen_h": 0.5},
                      "direkt": arbeit(3, 0.8, 300, 15), "kette": arbeit(2, 0.1, 57)},
            "projekte": [{"projekt": pf, "mensch_aktiv_h": 1.0, "direkt": arbeit(2, 0.3, 200, 15),
                          "kette": arbeit(0, 0.0, 0)},
                         {"projekt": {"id": "agent:Inno", "name": "Inno", "pfad": ["Inno"], "art": "agent"},
                          "mensch_aktiv_h": 0.0, "direkt": arbeit(0, 0.0, 0), "kette": arbeit(2, 0.1, 57)}],
            "tage": [{"datum": "2026-11-09", "wochentag": "Mo",
                      "messung": {"mensch": True, "agenten": True, "kette": True},
                      "mensch": {"aktiv_h": 1.5, "passiv_h": 0.2, "zugeordnet_h": 1.0, "ohne_ordner_h": 0.0,
                                 "offen_h": 0.5},
                      "direkt": arbeit(2, 0.3, 200, 15), "kette": arbeit(2, 0.1, 57)},
                     {"datum": "2026-11-10", "wochentag": "Di",
                      "messung": {"mensch": False, "agenten": True, "kette": False},
                      "mensch": None, "direkt": arbeit(1, 0.5, 100), "kette": None}],
            "quellen": [{"foederation": "arkturian", "status": "ok"}],
            "jev": {"gefragt": 1, "neu_gefragt": 0, "tage_ausgefallen": 0}, "regeln": {"projekte": 3}}


class Woche(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []
        self.antwort = _woche()

        async def transport(method, path, **kwargs):
            self.calls.append((method, path, kwargs))
            return self.antwort
        self.mcp = FastMCP("isolated-zeit-woche")
        register_zeit_tools(self.mcp, transport)

    async def test_ruft_die_wochenroute(self):
        await self.mcp.call_tool("zeit_woche", {"person": "alex@x.at", "von": "2026-11-09", "jev": False})
        self.assertEqual(self.calls, [("GET", "/api/usage/woche",
                                       {"params": {"person": "alex@x.at", "von": "2026-11-09", "jev": "false"},
                                        "timeout": 180})])

    async def test_kompakt_und_keine_messung_bleibt_null(self):
        d = json.loads(_geliefert(await self.mcp.call_tool("zeit_woche", {"person": "alex@x.at"})))
        self.assertEqual(d["projekte"][0], {"projekt": "AgentOS › Portal & Apps", "art": "ordner", "mensch_h": 1.0,
                                            "direkt": {"zuege": 2, "h": 0.3, "output": 200,
                                                       "zeilen": {"hinzu": 15, "geaendert": 0, "entfernt": 0}}})
        self.assertEqual(d["projekte"][1], {"projekt": "Inno", "art": "agent",
                                            "kette": {"zuege": 2, "h": 0.1, "output": 57}})
        tag2 = d["tage"][1]
        self.assertIsNone(tag2["mensch"])
        self.assertIsNone(tag2["kette"])
        self.assertEqual(tag2["direkt"], {"zuege": 1, "h": 0.5, "output": 100})
        self.assertEqual(d["woche"]["tage_gemessen"], {"mensch": 1, "agenten": 2, "kette": 1})

    async def test_fremde_antwort_unveraendert(self):
        self.antwort = {"detail": "nur die eigene Zeit, sonst Recht zeit:lesen"}
        self.assertIn("zeit:lesen", str(await self.mcp.call_tool("zeit_woche", {"person": "a@b.at"})))

    async def test_mails_termine_gesamt_kommen_mit(self):
        """#2837: neue Felder der cloud-api kommen kompakt durch; ohne sie bleibt alles wie bisher."""
        pr = self.antwort["projekte"][0]
        pr.update(mails={"ein": 3, "aus_selbst": 1, "aus_agent": 0}, termine={"anzahl": 2, "dauer_h": 1.5},
                  gesamt={"gesamt_h": 2.6, "bildschirm_h": 1.0, "termine_h": 1.5, "mail_annahme_h": 0.1})
        self.antwort["projekte"][1].update(mails={"ein": 0, "aus_selbst": 0, "aus_agent": 0},
                                           termine={"anzahl": 0, "dauer_h": 0.0},
                                           gesamt={"gesamt_h": 0.0, "bildschirm_h": 0.0, "termine_h": 0.0,
                                                   "mail_annahme_h": 0.0})
        self.antwort["tage"][0].update(mails={"ein": 3, "aus_selbst": 1, "aus_agent": 0}, termine=None, gesamt=None)
        self.antwort["woche"]["gesamt"] = {"gesamt_h": 2.6, "mail_annahme": 1}
        d = json.loads(_geliefert(await self.mcp.call_tool("zeit_woche", {"person": "alex@x.at"})))
        self.assertEqual(d["projekte"][0]["mails"], {"ein": 3, "aus_selbst": 1})
        self.assertEqual(d["projekte"][0]["termine"], {"anzahl": 2, "dauer_h": 1.5})
        self.assertEqual(d["projekte"][0]["gesamt"]["gesamt_h"], 2.6)
        self.assertNotIn("mails", d["projekte"][1])
        self.assertNotIn("termine", d["projekte"][1])
        self.assertNotIn("gesamt", d["projekte"][1])
        self.assertIsNone(d["tage"][0]["termine"])                  # null = nicht erfasst, bleibt null
        self.assertNotIn("mails", d["tage"][1])                     # alte Antwort ohne Feld: wie bisher
        self.assertEqual(d["woche"]["gesamt"], {"gesamt_h": 2.6, "mail_annahme": 1})
        self.assertNotIn("termine", d["woche"])

    async def test_beschreibung(self):
        tool = {t.name: t for t in await self.mcp.list_tools()}["zeit_woche"]
        for wort in ("Personendatum", "`person`", "KEINE MESSUNG", "kette", "direkt", "Montag", "31 Tage",
                     "ANGENOMMENE", "termine"):
            self.assertIn(wort, tool.description)


def _aufgaben_tag():
    """Form von GET /api/aufgaben/tag (cloud-api, 13.11.2026), erfundene Werte."""
    pf = {"id": "kern", "name": "Kern-Dienste", "pfad": ["AgentOS", "Kern-Dienste"], "art": "ordner"}
    return {"person": "p@x.at", "datum": "2026-11-13", "noch_offen": 1,
            "schritte": [
                {"turn_id": "t1", "agent": "Cloud", "beginn": "2026-11-13T08:22:00+00:00", "dauer_s": 60,
                 "zeit_s": 600, "aufgabe_id": 64, "titel": "Eigenes Drive", "projekt_id": "kern", "projekt": pf,
                 "quelle": "luna", "projekt_quelle": "luna", "geerbt": 3, "eingabe_kurz": None, "satz": None},
                {"turn_id": "t2", "agent": "Cloud", "beginn": "2026-11-13T09:00:00+00:00", "dauer_s": 30,
                 "zeit_s": 300, "aufgabe_id": 64, "titel": "Eigenes Drive", "projekt_id": "kern", "projekt": pf,
                 "quelle": "folge", "projekt_quelle": "folge", "geerbt": 0},
                {"turn_id": "t3", "agent": "Comm", "beginn": "2026-11-13T10:00:00+00:00", "dauer_s": 120,
                 "zeit_s": 120, "aufgabe_id": None, "titel": None, "projekt_id": None, "projekt": None,
                 "quelle": "ohne", "projekt_quelle": "ohne", "geerbt": 0}],
            "katalog": [{"id": "kern", "pfad": ["AgentOS", "Kern-Dienste"]},
                        {"id": "d3f3", "pfad": ["EDERA", "INSECTA"]}]}


class Aufgaben(unittest.IsolatedAsyncioTestCase):
    """aufgaben_tag / aufgaben_umordnen (Alex ueber CloudV2-time, 13.11.2026)."""

    async def asyncSetUp(self):
        self.calls = []
        self.antwort = _aufgaben_tag()

        async def transport(method, path, **kwargs):
            self.calls.append((method, path, kwargs))
            return self.antwort
        self.mcp = FastMCP("isolated-aufgaben")
        register_zeit_tools(self.mcp, transport)

    async def test_tag_summen_katalog_und_aufruf(self):
        d = json.loads(_geliefert(await self.mcp.call_tool("aufgaben_tag", {"person": " p@x.at ", "agent": "Cloud"})))
        self.assertEqual(self.calls, [("GET", "/api/aufgaben/tag", {
            "params": {"person": "p@x.at", "agent": "Cloud", "katalog": "true"}, "timeout": 60})])
        self.assertEqual(d["aufgaben"][0], {"aufgabe_id": 64, "titel": "Eigenes Drive",
                                            "projekt": "AgentOS › Kern-Dienste", "schritte": 2, "min": 15,
                                            "agenten": ["Cloud"]})
        self.assertEqual(d["projekte"][1], {"projekt": None, "schritte": 1, "min": 2})
        self.assertEqual(d["schritte"][0], {"turn_id": "t1", "uhr": "09:22", "agent": "Cloud", "min": 10.0,
                                            "aufgabe_id": 64, "titel": "Eigenes Drive",
                                            "projekt": "AgentOS › Kern-Dienste", "quelle": "luna",
                                            "projekt_quelle": "luna", "geerbt": 3})
        self.assertEqual(d["katalog"][1], {"id": "d3f3", "pfad": "EDERA › INSECTA"})
        self.assertEqual(d["noch_offen"], 1)

    async def test_tag_texte_nur_auf_wunsch(self):
        """Alex 14.11.2026: Seine Agenten lesen seine Eingaben, um die Zuordnung zu beurteilen."""
        self.antwort["schritte"][1].update(eingabe_kurz="Bau das Drive", satz="Drive gebaut.")
        ohne = json.loads(_geliefert(await self.mcp.call_tool("aufgaben_tag", {"person": "p@x.at"})))
        self.assertNotIn("eingabe", ohne["schritte"][1])
        mit = json.loads(_geliefert(await self.mcp.call_tool("aufgaben_tag", {"person": "p@x.at", "texte": True})))
        self.assertEqual((mit["schritte"][1]["eingabe"], mit["schritte"][1]["satz"]), ("Bau das Drive", "Drive gebaut."))
        self.assertNotIn("eingabe", mit["schritte"][0])          # nicht geliefert: kein Feld

    async def test_gekappte_null_bleibt_null(self):
        """#3173: zeit_s ist gekappt und darf 0 sein; dann nicht auf dauer_s zurueckfallen."""
        self.antwort["schritte"][1]["zeit_s"] = 0
        d = json.loads(_geliefert(await self.mcp.call_tool("aufgaben_tag", {"person": "p@x.at"})))
        self.assertEqual(d["schritte"][1]["min"], 0.0)
        self.assertEqual(d["aufgaben"][0]["min"], 10)                      # nur t1 (600 s)

    async def test_aufwand_mit_tokens(self):
        """#3175: Tokens, Ende und Durchlaufzeit je Schritt und Aufgabe, nur mit tokens=true."""
        t1, t2 = self.antwort["schritte"][0], self.antwort["schritte"][1]
        t1.update(tokens={"anfragen": 3, "input": 8, "output": 4608, "cache_read": 1372154, "cache_write": 4018,
                          "reasoning": 0}, ende_letzter="2026-11-13T08:32:30+00:00", durchlauf_s=630.0, zuege_offen=0)
        t2.update(tokens={"anfragen": 2, "input": 2, "output": 100, "cache_read": 0, "cache_write": 0,
                          "reasoning": 0}, ende_letzter="2026-11-13T09:05:00+00:00", durchlauf_s=300.0, zuege_offen=1)
        d = json.loads(_geliefert(await self.mcp.call_tool("aufgaben_tag", {"person": "p@x.at", "tokens": True})))
        self.assertEqual(self.calls[-1][2]["params"]["tokens"], "true")
        s1 = d["schritte"][0]
        self.assertEqual((s1["uhr"], s1["ende"], s1["durchlauf_min"]), ("09:22:00", "09:32:30", 10.5))
        self.assertEqual(s1["tokens"], {"anfragen": 3, "input": 8, "output": 4608, "cache_read": 1372154,
                                        "cache_write": 4018})                     # Nullen fallen weg
        self.assertNotIn("offen", s1)
        self.assertEqual(d["schritte"][1]["offen"], 1)
        a = d["aufgaben"][0]
        self.assertEqual(a["tokens"], {"anfragen": 5, "input": 10, "output": 4708, "cache_read": 1372154,
                                       "cache_write": 4018})
        self.assertEqual((a["von"], a["bis"], a["durchlauf_min"], a["offen"]), ("09:22:00", "10:05:00", 43.0, 1))
        self.antwort = _aufgaben_tag()                                    # cloud-api ohne tokens=true
        ohne = json.loads(_geliefert(await self.mcp.call_tool("aufgaben_tag", {"person": "p@x.at"})))
        self.assertNotIn("tokens", self.calls[-1][2]["params"])
        self.assertNotIn("tokens", ohne["aufgaben"][0])
        self.assertEqual(ohne["schritte"][0]["uhr"], "09:22")

    async def test_beschreibung_nennt_aufwand(self):
        tool = {t.name: t for t in await self.mcp.list_tools()}["aufgaben_tag"]
        for wort in ("tokens=true", "durchlauf_min", "getrennt", "Cache", "erst nach seinem Ende"):
            self.assertIn(wort, tool.description)

    async def test_umordnen_baut_ziel_und_auswahl(self):
        self.antwort = {"geaendert": 1}
        await self.mcp.call_tool("aufgaben_umordnen", {"person": "p@x.at", "projekt_id": "d3f3", "aufgaben": [64]})
        await self.mcp.call_tool("aufgaben_umordnen", {"person": "p@x.at", "aufgabe_id": 53, "turn_ids": ["t1"]})
        await self.mcp.call_tool("aufgaben_umordnen", {"person": "p@x.at", "neu_titel": " FileSync ",
                                                      "projekt_id": "d3f3", "agent": "Cloud", "datum": "2026-11-13"})
        bodies = [(m, p, k["json_body"]) for m, p, k in self.calls]
        self.assertEqual(bodies, [
            ("POST", "/api/aufgaben/umordnen", {"person": "p@x.at", "ziel": {"projekt_id": "d3f3"},
                                                "auswahl": {"aufgaben": [64]}}),
            ("POST", "/api/aufgaben/umordnen", {"person": "p@x.at", "ziel": {"aufgabe_id": 53},
                                                "auswahl": {"turn_ids": ["t1"]}}),
            ("POST", "/api/aufgaben/umordnen", {"person": "p@x.at",
                                                "ziel": {"neu": {"titel": "FileSync", "projekt_id": "d3f3"}},
                                                "auswahl": {"agent": "Cloud", "datum": "2026-11-13"}})])

    async def test_beschreibung_nennt_das_tor(self):
        tools = {t.name: t for t in await self.mcp.list_tools()}
        self.assertIn("genau diese Person deinen laufenden Zug selbst begonnen hat", tools["aufgaben_umordnen"].description)
        self.assertIn("Nie aus eigenem Antrieb", tools["aufgaben_umordnen"].description)
        self.assertIn("zeit:lesen", tools["aufgaben_tag"].description)

    async def test_fremde_antwort_unveraendert(self):
        self.antwort = {"detail": {"grund": "kette"}}
        self.assertIn("kette", str(await self.mcp.call_tool("aufgaben_tag", {"person": "p@x.at"})))


def _aufgabe_schritte(n: int = 3):
    """Form von GET /api/aufgaben/{id}/schritte (cloud-api, 19.11.2026), erfundene Werte; neueste zuerst."""
    pf = {"id": "kern", "name": "Kern-Dienste", "pfad": ["AgentOS", "Kern-Dienste"], "art": "ordner"}
    beginn = datetime(2026, 11, 19, 11, 59, tzinfo=timezone.utc)
    schritte = [{"turn_id": f"t{i}", "ts": _iso(beginn + timedelta(minutes=5 * i)), "agent": "Cloud",
                 "eingabe_kurz": f"Eingabe {i} " + "x" * 280, "satz": f"Satz {i} " + "y" * 180,
                 "quelle": "luna" if i == 0 else "folge", "sicherheit": None, "korrigiert_von": None,
                 "knoten": None, "knoten_quelle": None, "zuege": 2, "zeit_s": 300} for i in range(n)]
    return {"aufgabe": {"id": 308, "titel": "Parser-Darstellungsfehler korrigieren", "projekt": pf,
                        "zustand": "laeuft", "zustand_grund": None, "agenten": ["Cloud"],
                        "agenten_letzter_schritt": [], "issue": None, "zeit_s": {"heute": 1800, "woche": 1800},
                        "konversation": None, "mails": {"heute": 0, "woche": 0}, "letzter_schritt": None,
                        "erledigt_am": None, "angelegt_durch": "luna", "projekt_quelle": "luna",
                        "kurz": "Parser-Darstellung", "satz": "agy-Darstellung im Parser korrigieren.",
                        "kurz_am": None, "kurz_quelle": "minihirn", "mehrere_ziele": ["Parser", "lesser2-Agent"]},
            "schritte": list(reversed(schritte))}


class EineAufgabe(unittest.IsolatedAsyncioTestCase):
    """aufgabe(id) (#3430, Alex 19.11.2026): der Agent liest die Aufgabe aus der Marke nach."""

    async def asyncSetUp(self):
        self.calls = []
        self.antwort = _aufgabe_schritte()

        async def transport(method, path, **kwargs):
            self.calls.append((method, path, kwargs))
            return self.antwort
        self.mcp = FastMCP("isolated-aufgabe")
        register_zeit_tools(self.mcp, transport)

    async def test_kopf_und_schritte_aelteste_zuerst_mit_texten(self):
        d = json.loads(_geliefert(await self.mcp.call_tool("aufgabe", {"id": 308})))
        self.assertEqual(self.calls, [("GET", "/api/aufgaben/308/schritte", {"params": None, "timeout": 60})])
        self.assertEqual(d["aufgabe"], {"id": 308, "titel": "Parser-Darstellungsfehler korrigieren",
                                        "kurz": "Parser-Darstellung", "satz": "agy-Darstellung im Parser korrigieren.",
                                        "mehrere_ziele": ["Parser", "lesser2-Agent"],
                                        "projekt": "AgentOS › Kern-Dienste", "projekt_quelle": "luna",
                                        "zustand": "laeuft", "agenten": ["Cloud"], "angelegt_durch": "luna",
                                        "min_heute": 30, "min_woche": 30})
        self.assertEqual([s["turn_id"] for s in d["schritte"]], ["t0", "t1", "t2"])
        s0 = d["schritte"][0]
        self.assertEqual((s0["wann"], s0["agent"], s0["quelle"], s0["min"], s0["zuege"]),
                         ("19.11. 12:59", "Cloud", "luna", 5.0, 2))
        self.assertTrue(s0["eingabe"].startswith("Eingabe 0") and s0["satz"].startswith("Satz 0"))
        self.assertEqual(d["schritte_gesamt"], 3)
        self.assertNotIn("schritte_hinweis", d)

    async def test_phase_und_systeme_im_kopf(self):
        # #3503: Phase mit Quelle und Zeit (Wien), Systeme als owner/repo
        self.antwort["aufgabe"].update({"phase": "review", "phase_quelle": "agent:Cloud",
                                        "phase_am": "2026-11-20T09:15:00+00:00",
                                        "systeme": [{"repo": "apopovic77/cloud-api", "quelle": "zeilen", "zeilen": 40}]})
        k = json.loads(_geliefert(await self.mcp.call_tool("aufgabe", {"id": 308})))["aufgabe"]
        self.assertEqual((k["phase"], k["phase_quelle"], k["phase_seit"], k["systeme"]),
                         ("review", "agent:Cloud", "20.11. 10:15", ["apopovic77/cloud-api"]))
        self.antwort = _aufgabe_schritte()                   # ohne Phase: kein Feld, keine leere Liste
        k = json.loads(_geliefert(await self.mcp.call_tool("aufgabe", {"id": 308})))["aufgabe"]
        self.assertFalse({"phase", "phase_quelle", "phase_seit", "systeme"} & set(k))

    async def test_aufgabe_setzen_schickt_patch(self):
        self.antwort = {"id": 308, "phase": "review"}
        await self.mcp.call_tool("aufgabe_setzen", {"id": 308, "phase": "Review", "beleg": "an Cloud, Commit 9c72e495",
                                                    "systeme_hinzu": ["apopovic77/cloud-api"]})
        self.assertEqual(self.calls, [("PATCH", "/api/aufgaben/308", {
            "json_body": {"phase": "review", "beleg": "an Cloud, Commit 9c72e495",
                          "systeme": {"hinzu": ["apopovic77/cloud-api"]}}, "timeout": 60})])

    async def test_aufgabe_setzen_prueft_vor_dem_aufruf(self):
        for args in ({"id": 1, "phase": "fertig"}, {"id": 1}, {"id": 1, "beleg": "nur ein Beleg"}):
            d = _geliefert(await self.mcp.call_tool("aufgabe_setzen", args))
            self.assertIn("fehler", d)
        self.assertEqual(self.calls, [])

    def test_body_phase_keine_und_systeme(self):
        self.assertEqual(aufgabe_setzen_body("keine"), {"phase": None})
        self.assertEqual(aufgabe_setzen_body("", "Beleg ohne Phase", None, ["a/b", " "]), {"systeme": {"weg": ["a/b"]}})
        self.assertEqual(aufgabe_setzen_body(), {})

    async def test_ohne_texte_und_mit_tokens(self):
        self.antwort["schritte"][0]["tokens"] = {"anfragen": 2, "input": 5, "output": 90, "cache_read": 0}
        d = json.loads(_geliefert(await self.mcp.call_tool("aufgabe", {"id": 308, "texte": False, "tokens": True})))
        self.assertEqual(self.calls[-1][2]["params"], {"tokens": "true"})
        self.assertTrue(all("eingabe" not in s and "satz" not in s for s in d["schritte"]))
        self.assertEqual(d["schritte"][-1]["tokens"], {"anfragen": 2, "input": 5, "output": 90})

    async def test_lange_aufgabe_gekappt_unter_der_grenze(self):
        self.antwort = _aufgabe_schritte(200)
        text = _geliefert(await self.mcp.call_tool("aufgabe", {"id": 308}))
        self.assertLess(len(text.encode("utf-8")), ZIEL_BYTES)
        d = json.loads(text)
        self.assertEqual(len(d["schritte"]), 30)
        self.assertEqual((d["schritte"][0]["turn_id"], d["schritte"][-1]["turn_id"]), ("t170", "t199"))
        self.assertIn("30 von 200", d["schritte_hinweis"])

    async def test_ohne_texte_von_der_cloud_api_kein_feld(self):
        for s in self.antwort["schritte"]:
            s["eingabe_kurz"] = s["satz"] = None              # Leser ohne Texte (_texte_erlaubt)
        d = json.loads(_geliefert(await self.mcp.call_tool("aufgabe", {"id": 308})))
        self.assertTrue(all("eingabe" not in s for s in d["schritte"]))

    async def test_fremde_antwort_unveraendert(self):
        self.antwort = {"detail": "nur die eigene Zeit, sonst Recht zeit:lesen"}
        self.assertIn("zeit:lesen", str(await self.mcp.call_tool("aufgabe", {"id": 308})))

    async def test_beschreibung_nennt_marke_tor_und_personendaten(self):
        tool = {t.name: t for t in await self.mcp.list_tools()}["aufgabe"]
        for wort in ("[Aufgabe 308 ·", "Details: aufgabe(308)", "zeit:lesen", "eigenen Zug", "Personendaten",
                     "bevor du antwortest"):
            self.assertIn(wort, tool.description)


class Projekt(unittest.IsolatedAsyncioTestCase):
    """Projektsicht fuer den Projektmanager (cloud-api #3122): Aufrufe und Weitergabe."""

    async def asyncSetUp(self):
        self.calls = []
        self.antwort = {"projekt": {"id": "insecta"}, "aufgaben": [{"id": 1, "titel": "Ä", "knoten": "200"}],
                        "schritte": [{"turn_id": "t1"}], "knoten": [], "menschenzeit": None}

        async def transport(method, path, **kwargs):
            self.calls.append((method, path, kwargs))
            return self.antwort
        self.mcp = FastMCP("isolated-zeit-projekt")
        register_zeit_tools(self.mcp, transport)

    async def test_projekt_ruft_die_route_kompakt(self):
        text = _geliefert(await self.mcp.call_tool("zeit_projekt", {"von": "2026-11-09", "menschenzeit": False}))
        self.assertEqual(self.calls, [("GET", "/api/usage/projekt",
                                       {"params": {"von": "2026-11-09", "menschenzeit": "false"}, "timeout": 180})])
        self.assertEqual(json.loads(text)["aufgaben"][0], {"id": 1, "titel": "Ä", "knoten": "200"})
        self.assertNotIn(": ", text)                                    # kompakt, ohne Einrueckung
        self.assertIn("Ä", text)

    async def test_schritte_ueber_dasselbe_werkzeug(self):
        """Die Freigabe 6162 v3 nennt nur zeit_projekt und zeit_projekt_zuordnen."""
        namen = {t.name for t in await self.mcp.list_tools() if t.name.startswith("zeit_projekt")}
        self.assertEqual(namen, {"zeit_projekt", "zeit_projekt_zuordnen"})
        await self.mcp.call_tool("zeit_projekt", {"aufgabe_id": 50, "projekt": " sim "})
        self.assertEqual(self.calls, [("GET", "/api/usage/projekt/aufgaben/50/schritte",
                                       {"params": {"projekt": "sim"}, "timeout": 60})])

    async def test_zuordnen_reicht_die_aenderungen_durch(self):
        self.antwort = {"geaendert": 1, "ergebnisse": [{"art": "knoten", "ergebnis": "ok"}]}
        aenderungen = [{"art": "knoten", "aufgabe": 50, "knoten": "200"},
                       {"art": "verschieben", "schritt": "t2", "aufgabe": 51}]
        await self.mcp.call_tool("zeit_projekt_zuordnen", {"aenderungen": aenderungen})
        self.assertEqual(self.calls, [("POST", "/api/usage/projekt/zuordnen",
                                       {"timeout": 120, "json_body": {"aenderungen": aenderungen}})])

    async def test_fehler_der_route_kommt_unveraendert(self):
        self.antwort = {"detail": {"grund": "agent_ohne_projekt"}}
        text = _geliefert(await self.mcp.call_tool("zeit_projekt", {}))
        self.assertIn("agent_ohne_projekt", text)

    async def test_beschreibung_nennt_grenze_der_menschenzeit(self):
        """#3171: mit Menschenzeit hoechstens 14 Tage, eine Wiederholung bekommt das Ergebnis."""
        tool = {t.name: t for t in await self.mcp.list_tools()}["zeit_projekt"]
        for wort in ("hoechstens 14 Tage", "menschenzeit_zu_lang", "wiederholen", "menschenzeit=false",
                     "ausserhalb", "regeln_stand"):
            self.assertIn(wort, tool.description)

    async def test_beschreibung_nennt_weitere_menschen_nur_mit_zustimmung(self):
        """#3170, 6162 Nachtrag 3: andere Menschen je Person, nur mit Zustimmung, nie an
        andere Projektmitglieder; "nie die anderer Menschen" gilt nicht mehr."""
        tool = {t.name: t for t in await self.mcp.list_tools()}["zeit_projekt"]
        for wort in ("menschenzeit.weitere", "selbst zugestimmt", "Bildschirmzeit", "nur du und dein Besitzer",
                     "nie je Person"):
            self.assertIn(wort, tool.description)
        self.assertNotIn("nie die anderer Menschen", tool.description)
