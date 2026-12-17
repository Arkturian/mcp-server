from pathlib import Path
import sys
import unittest
import httpx
sys.path.insert(0, str(Path.cwd() / "tests"))
from test_zeitauftrag_tools_7078 import Welt

class Rueckmeldung(unittest.IsolatedAsyncioTestCase):
    async def probe(self, antwort):
        welt = Welt(antwort=antwort)
        ergebnis = await welt.rufe("zeitauftrag_anlegen", {"an":"Planer", "cron":"0 * * * *", "text":"Tagesplan"})
        self.assertEqual(len(welt.anfragen),1)
        self.assertIn("error", ergebnis)
    async def test_leere_erfolgsantwort(self):
        await self.probe(httpx.Response(201))
    async def test_umleitung(self):
        await self.probe(httpx.Response(307,headers={"location":"/anderer-pfad"}))
    async def test_keine_json_antwort(self):
        await self.probe(httpx.Response(200,text="Service unavailable"))
