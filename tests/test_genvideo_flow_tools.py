"""genvideo_flow-Werkzeuge (AiApi, Alex 14.11.2026): Rumpf nur mit gesetzten
Feldern, Aufrufer-Kennung wie bei genimage, Job-ID sicher im Pfad."""
from __future__ import annotations
import asyncio
import os
import unittest
from unittest.mock import AsyncMock, patch

os.environ.setdefault("MCP_SERVERS", "ai")
import auth  # noqa: E402
import server  # noqa: E402


class GenvideoFlowTests(unittest.TestCase):
    def _lauf(self, coro_fn, *a, **k):
        with patch.object(auth, "current_caller_jwt", return_value="jwt-1"), \
             patch.object(auth, "current_caller_agent_name", return_value="Bauleiter"), \
             patch.object(auth, "current_caller_verified_agent", return_value="Bauleiter"), \
             patch.object(server, "_fetch_json", new=AsyncMock(return_value={"ok": 1})) as f:
            asyncio.run(coro_fn(*a, **k))
        return f.call_args

    def test_abgabe_rumpf_und_kennung(self):
        c = self._lauf(server.ai_genvideo_flow, "Katze", confirm_api_billing=True,
                       aspect_ratio="portrait", start_image=4711)
        self.assertEqual(c.args[0], "POST")
        self.assertTrue(c.args[1].endswith("/ai/genvideo/flow"))
        self.assertEqual(c.kwargs["json_body"], {"prompt": "Katze", "confirm_api_billing": True,
                                                 "aspect_ratio": "portrait", "start_image": "4711"})
        self.assertEqual(c.kwargs["headers"]["X-Agent-Name"], "Bauleiter")

    def test_video_bearbeiten_geht_in_den_rumpf(self):
        c = self._lauf(server.ai_genvideo_flow, "Studiolicht", confirm_api_billing=True, reference_video=4711,
                       video_end_s=5, resolution="360p")
        self.assertEqual(c.kwargs["json_body"], {"prompt": "Studiolicht", "confirm_api_billing": True,
                                                 "resolution": "360p", "reference_video": "4711", "video_end_s": 5})

    def _werkzeug(self, **argumente):
        """Ueber das MCP-Schema, wie ein Agent es aufruft."""
        return self._lauf(server.ai_mcp.call_tool, "genvideo_flow",
                          {"prompt": "Studiolicht", "confirm_api_billing": True, **argumente})

    def test_leere_videoquelle_bestellt_nie_ein_neues_video(self):
        for leer in ("", "   "):
            with self.assertRaisesRegex(Exception, "reference_video ist leer"):
                self._werkzeug(reference_video=leer)
            with self.assertRaisesRegex(Exception, "reference_video ist leer"):
                self._werkzeug(reference_video=leer, video_start_s=0)
        self.assertEqual(self._werkzeug().kwargs["json_body"],
                         {"prompt": "Studiolicht", "confirm_api_billing": True})      # ohne Quelle wie bisher

    def test_ungueltige_quellen_erreichen_die_api_nie(self):
        """ReviewCodex 32904: Der Text "null" fiel still weg, true und false wurden zu den Dateien 1 und 0."""
        faelle = [{"reference_video": w} for w in ("null", " null ", None, True, False, 4.5, [4711], {"id": 1})]
        faelle += [{feld: w} for feld in ("start_image", "end_image") for w in (True, False, 4.5, [4711])]
        for fall in faelle:
            for mehr in ({}, {"video_start_s": 0}):
                with self.subTest(fall=fall, mehr=mehr), patch.object(server, "_fetch_json", new=AsyncMock()) as f:
                    with self.assertRaises(Exception):
                        asyncio.run(server.ai_mcp.call_tool(
                            "genvideo_flow", {"prompt": "x", "confirm_api_billing": True, **fall, **mehr}))
                    f.assert_not_called()

    def test_storage_id_als_zahl_und_als_text(self):
        for wert in (4711, "4711"):
            c = self._werkzeug(reference_video=wert)
            self.assertEqual(c.kwargs["json_body"]["reference_video"], "4711")
            c = self._werkzeug(start_image=wert, end_image=wert)
            self.assertEqual((c.kwargs["json_body"]["start_image"], c.kwargs["json_body"]["end_image"]), ("4711", "4711"))
            self.assertNotIn("reference_video", c.kwargs["json_body"])

    def test_ohne_freigabe_geht_false_mit(self):
        c = self._lauf(server.ai_genvideo_flow, "x")
        self.assertIs(c.kwargs["json_body"]["confirm_api_billing"], False)

    def test_status_kodiert_schraegstrich(self):
        c = self._lauf(server.ai_genvideo_flow_status, "j1-user:3-a/../b")
        self.assertTrue(c.args[1].endswith("/ai/genvideo/flow/status/j1-user:3-a%2F..%2Fb"))

    def test_private_geht_in_den_rumpf_und_fehlt_sonst(self):
        c = self._lauf(server.ai_genvideo_flow, "x", confirm_api_billing=True, private=True)
        self.assertIs(c.kwargs["json_body"]["private"], True)
        c = self._lauf(server.ai_genvideo_flow, "x", confirm_api_billing=True)
        self.assertNotIn("private", c.kwargs["json_body"])


class GenimageFlowTests(GenvideoFlowTests):
    def test_bild_rumpf(self):
        c = self._lauf(server.ai_genimage_flow, "Haus", confirm_api_billing=True,
                       aspect_ratio="16:9", reference_images=[4711, "https://x/y.png"])
        self.assertTrue(c.args[1].endswith("/ai/genimage/flow"))
        self.assertEqual(c.kwargs["json_body"], {"prompt": "Haus", "confirm_api_billing": True,
                                                 "aspect_ratio": "16:9",
                                                 "reference_images": ["4711", "https://x/y.png"]})
        self.assertEqual(c.kwargs["headers"]["X-Agent-Name"], "Bauleiter")

    def test_bild_private_und_upscale(self):
        c = self._lauf(server.ai_genimage_flow, "Haus", confirm_api_billing=True,
                       upscale="4k", private=True)
        self.assertEqual(c.kwargs["json_body"], {"prompt": "Haus", "confirm_api_billing": True,
                                                 "private": True, "upscale": "4k"})
        c = self._lauf(server.ai_genimage_flow, "Haus", confirm_api_billing=True)
        self.assertNotIn("private", c.kwargs["json_body"])
        self.assertNotIn("upscale", c.kwargs["json_body"])

    def test_bild_nb3_optionen_gehen_mit(self):
        # #5976: resolution und thinking_level gehen nur mit, wenn gesetzt.
        c = self._lauf(server.ai_genimage_flow, "Haus", confirm_api_billing=True,
                       resolution="2k", thinking_level="high", upscale="8k")
        self.assertEqual(c.kwargs["json_body"], {"prompt": "Haus", "confirm_api_billing": True,
                                                 "upscale": "8k", "resolution": "2k",
                                                 "thinking_level": "high"})
        c = self._lauf(server.ai_genimage_flow, "Haus", confirm_api_billing=True)
        self.assertNotIn("resolution", c.kwargs["json_body"])
        self.assertNotIn("thinking_level", c.kwargs["json_body"])

    def test_beschreibung_nennt_nb3_als_vorgabe(self):
        tools = {t.name: t for t in server.ai_mcp._tool_manager.list_tools()}
        self.assertIn("nano-banana-3 (Vorgabe", tools["genimage_flow"].description)
        self.assertNotIn("nano-banana-2 (Vorgabe)", tools["genimage_flow"].description)
        self.assertIn("subq_text", tools)


class SubqTextTests(GenvideoFlowTests):
    def test_subq_rumpf_nur_gesetzte_felder(self):
        c = self._lauf(server.ai_subq_text, "Fasse zusammen", system="knapp", effort="max",
                       confirm_api_billing=True)
        self.assertEqual(c.args[0], "POST")
        self.assertTrue(c.args[1].endswith("/ai/subq"))
        self.assertEqual(c.kwargs["json_body"], {"prompt": "Fasse zusammen", "confirm_api_billing": True,
                                                 "system": "knapp", "effort": "max"})
        self.assertEqual(c.kwargs["headers"]["X-Agent-Name"], "Bauleiter")

    def test_subq_ohne_freigabe_geht_false_mit_und_modell_als_query(self):
        c = self._lauf(server.ai_subq_text, "x", model="subq-savant-1.4")
        self.assertIs(c.kwargs["json_body"]["confirm_api_billing"], False)
        self.assertTrue(c.args[1].endswith("/ai/subq?model=subq-savant-1.4"))
        self.assertNotIn("temperature", c.kwargs["json_body"])


if __name__ == "__main__":
    unittest.main()
