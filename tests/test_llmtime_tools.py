import unittest

from mcp.server.fastmcp import FastMCP

from llmtime_tools import AUSSCHLUSS, FORECAST_RULE, register_llmtime_tools


class LlmtimeToolsTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []

        async def transport(method, path, **kwargs):
            self.calls.append((method, path, kwargs))
            return {"ok": True}

        self.mcp = FastMCP("isolated-llmtime")
        register_llmtime_tools(self.mcp, transport)

    async def test_tool_set(self):
        names = {t.name for t in await self.mcp.list_tools()}
        self.assertEqual(names, {
            "item_add", "item_start", "item_finish", "item_discard", "items_list",
            "forecast_when", "forecast_how_many", "forecast_aufwand", "forecast_rueckblick",
            "vergleich_plattform", "import_merges", "rules_get", "rules_set",
        })

    async def test_forecast_tools_carry_the_rule(self):
        tools = {t.name: t for t in await self.mcp.list_tools()}
        for name in ("forecast_when", "forecast_how_many", "forecast_aufwand"):
            self.assertIn(FORECAST_RULE, tools[name].description, name)

    async def test_exclusion_is_described_as_one_off_events_not_quiet_days(self):
        tools = {t.name: t for t in await self.mcp.list_tools()}
        for name in ("forecast_when", "forecast_how_many"):
            self.assertIn(AUSSCHLUSS, tools[name].description, name)
            self.assertNotIn("Tage ohne Arbeit", tools[name].description, name)

    async def test_items_list_passes_aufwand(self):
        """#7062: the weekly report read null effort per package; only with aufwand the API fills it."""
        await self.mcp.call_tool("items_list", {"projekt": "cloud-api", "status": "fertig", "aufwand": True})
        self.assertEqual(self.calls, [("GET", "/api/v1/items",
                                       {"params": {"projekt": "cloud-api", "status": "fertig", "aufwand": True}})])
        tools = {t.name: t for t in await self.mcp.list_tools()}
        self.assertIn("aufwand=true", tools["items_list"].description)

    async def test_item_add_drops_only_unset_fields(self):
        await self.mcp.call_tool("item_add", {"projekt": "demo", "meilenstein": "M1"})
        self.assertEqual(self.calls, [("POST", "/api/v1/items",
                                       {"json_body": {"projekt": "demo", "meilenstein": "M1"}})])

    async def test_finish_keeps_zero_tokens_and_quotes_id(self):
        await self.mcp.call_tool("item_finish", {"id": "a/b", "tokens": 0})
        self.assertEqual(self.calls, [("POST", "/api/v1/items/a%2Fb/finish",
                                       {"json_body": {"tokens": 0}})])

    async def test_finish_passes_zeilen_and_aufwand_names_new_sizes(self):
        await self.mcp.call_tool("item_finish", {"id": "x", "zeilen": 42})
        self.assertEqual(self.calls[-1][2]["json_body"], {"zeilen": 42})
        tools = {t.name: t for t in await self.mcp.list_tools()}
        for groesse in ("aktiv_stunden", "zeilen", "tokens", "stunden"):
            self.assertIn(groesse, tools["forecast_aufwand"].description)

    async def test_when_joins_exclusions(self):
        await self.mcp.call_tool("forecast_when", {
            "projekt": "demo", "rest": 0,
            "bis_ausschluss": ["2026-12-24..2026-12-26", "2026-12-31"],
        })
        method, path, kw = self.calls[0]
        self.assertEqual((method, path), ("GET", "/api/v1/forecast/when"))
        self.assertEqual(kw["params"], {"projekt": "demo", "rest": 0,
                                        "bis_ausschluss": "2026-12-24..2026-12-26,2026-12-31"})

    async def test_when_passes_zufluss_only_when_set(self):
        await self.mcp.call_tool("forecast_when", {"projekt": "demo", "rest": 3, "zufluss": False})
        self.assertEqual(self.calls[-1][2]["params"], {"projekt": "demo", "rest": 3, "zufluss": "false"})
        await self.mcp.call_tool("forecast_when", {"projekt": "demo"})
        self.assertNotIn("zufluss", self.calls[-1][2]["params"])
        tools = {t.name: t for t in await self.mcp.list_tools()}
        self.assertIn("nicht konvergent", tools["forecast_when"].description)

    async def test_rueckblick_without_arguments_asks_for_all_projects(self):
        await self.mcp.call_tool("forecast_rueckblick", {})
        self.assertEqual(self.calls[-1], ("GET", "/api/v1/forecast/rueckblick", {"params": {}}))

    async def test_rueckblick_passes_its_parameters(self):
        await self.mcp.call_tool("forecast_rueckblick", {
            "projekt": "cloud-api", "horizont_tage": 7, "stichtage": 21, "block_tage": 1,
        })
        self.assertEqual(self.calls[-1][2]["params"], {
            "projekt": "cloud-api", "horizont_tage": 7, "stichtage": 21, "block_tage": 1,
        })
        tools = {t.name: t for t in await self.mcp.list_tools()}
        desc = tools["forecast_rueckblick"].description
        for word in ("erreicht", "faktor_p50", "0,85", "block_tage"):
            self.assertIn(word, desc)

    async def test_aufwand_says_tokens_come_from_turns(self):
        tools = {t.name: t for t in await self.mcp.list_tools()}
        desc = tools["forecast_aufwand"].description
        self.assertIn("Turns", desc)
        self.assertNotIn("Tokens gibt es nur, wenn Pakete", desc)

    async def test_capacity_parameters_only_when_set(self):
        await self.mcp.call_tool("forecast_how_many", {"projekt": "demo", "bis": "2026-11-21",
                                                       "stunden_je_tag": 8})
        self.assertEqual(self.calls[-1][2]["params"], {"projekt": "demo", "bis": "2026-11-21",
                                                       "stunden_je_tag": 8})
        await self.mcp.call_tool("forecast_when", {"projekt": "demo", "rest": 4, "kapazitaet": True})
        self.assertEqual(self.calls[-1][2]["params"], {"projekt": "demo", "rest": 4, "kapazitaet": "true"})
        await self.mcp.call_tool("forecast_rueckblick", {"kapazitaet": False})
        self.assertEqual(self.calls[-1][2]["params"], {"kapazitaet": "false"})
        tools = {t.name: t for t in await self.mcp.list_tools()}
        for name in ("forecast_when", "forecast_how_many"):
            self.assertIn("stunden_je_tag", tools[name].description)
            self.assertIn("annahmen.kapazitaet", tools[name].description)

    async def test_platform_filter_and_comparison(self):
        await self.mcp.call_tool("forecast_aufwand", {"typ": "fix", "plattform": "codex", "groesse": "aktiv_stunden"})
        self.assertEqual(self.calls[-1], ("GET", "/api/v1/forecast/aufwand", {"params": {
            "typ": "fix", "plattform": "codex", "groesse": "aktiv_stunden"}}))
        await self.mcp.call_tool("vergleich_plattform", {})
        self.assertEqual(self.calls[-1], ("GET", "/api/v1/vergleich/plattform", {"params": {}}))
        await self.mcp.call_tool("vergleich_plattform", {"von": "2026-10-01", "projekt": "cloud-api",
                                                         "mindest_pakete": 10})
        self.assertEqual(self.calls[-1][2]["params"], {"von": "2026-10-01", "projekt": "cloud-api",
                                                       "mindest_pakete": 10})
        tools = {t.name: t for t in await self.mcp.list_tools()}
        self.assertIn("plattform", tools["forecast_aufwand"].description)
        for word in ("Mengen, kein Wert", "je_typ", "unbekannt"):
            self.assertIn(word, tools["vergleich_plattform"].description)

    async def test_aufwand_per_task_and_raw_draws(self):
        await self.mcp.call_tool("forecast_aufwand", {"agent": "Cloud-worker", "einheit": "aufgabe",
                                                      "ziehungen": True, "stichproben": 1000})
        self.assertEqual(self.calls[-1], ("GET", "/api/v1/forecast/aufwand", {"params": {
            "agent": "Cloud-worker", "einheit": "aufgabe", "ziehungen": "true", "stichproben": 1000}}))
        tools = {t.name: t for t in await self.mcp.list_tools()}
        for word in ("einheit", "aufgabe", "ziehungen", "einheit_hinweis"):
            self.assertIn(word, tools["forecast_aufwand"].description)

    async def test_how_many_requires_bis(self):
        await self.mcp.call_tool("forecast_how_many", {"projekt": "demo", "bis": "2026-11-21"})
        self.assertEqual(self.calls[0][2]["params"], {"projekt": "demo", "bis": "2026-11-21"})

    async def test_import_merges_sends_flag_explicitly(self):
        merges = [{"commit": "aaa", "nachricht": "fix(x): y (#1)",
                   "merged_at": "2026-11-05T12:00:00+00:00",
                   "first_commit_at": "2026-11-03T12:00:00+00:00", "meilenstein": "M8"}]
        await self.mcp.call_tool("import_merges", {"projekt": "p", "merges": merges})
        body = self.calls[0][2]["json_body"]
        self.assertIs(body["aktualisieren"], False)
        self.assertNotIn("regeln", body)  # absent = stored project rules apply
        self.assertEqual(body["merges"], merges)

    async def test_rules_set_sends_list_body_even_when_empty(self):
        await self.mcp.call_tool("rules_set", {"projekt": "p q", "regeln": []})
        self.assertEqual(self.calls, [("PUT", "/api/v1/projects/p%20q/rules", {"json_body": []})])


class LlmtimeHeadersTests(unittest.TestCase):
    def test_instance_key_wins_over_caller_jwt(self):
        import server

        old = server.LLMTIME_API_KEY
        try:
            server.LLMTIME_API_KEY = "k"
            self.assertEqual(server._llmtime_headers(), {"X-API-Key": "k"})
        finally:
            server.LLMTIME_API_KEY = old

    def test_without_key_caller_headers_are_used(self):
        import server

        old = server.LLMTIME_API_KEY
        try:
            server.LLMTIME_API_KEY = ""
            self.assertNotIn("X-API-Key", server._llmtime_headers())
        finally:
            server.LLMTIME_API_KEY = old


if __name__ == "__main__":
    unittest.main()
