"""Projekt 36, I5: send_email und send_message reichen `meldungsart` an
comm-api durch (Kundensperre). Ohne Angabe bleibt der Rumpf wie bisher."""
from __future__ import annotations
import asyncio
import os
import unittest
from unittest.mock import AsyncMock, patch

os.environ.setdefault("MCP_SERVERS", "comm")
import server  # noqa: E402


class MeldungsartTests(unittest.TestCase):
    def test_send_email(self):
        with patch.object(server, "call_comm_api", new=AsyncMock(return_value={})) as call:
            asyncio.run(server.comm_send_email("k@x.at", "S", "B", meldungsart="fehler"))
            self.assertEqual(call.call_args.kwargs["json_body"]["meldungsart"], "fehler")
            asyncio.run(server.comm_send_email("k@x.at", "S", "B"))
            self.assertNotIn("meldungsart", call.call_args.kwargs["json_body"])

    def test_send_message(self):
        with patch.object(server, "call_comm_api", new=AsyncMock(return_value={})) as call:
            asyncio.run(server.comm_send_message("discord", "123", "B", meldungsart="sicherheit"))
            args, kwargs = call.call_args
            self.assertEqual(args, ("POST", "/api/v1/send"))
            self.assertEqual(kwargs["json_body"]["meldungsart"], "sicherheit")
            asyncio.run(server.comm_send_message("discord", "123", "B"))
            self.assertNotIn("meldungsart", call.call_args.kwargs["json_body"])


if __name__ == "__main__":
    unittest.main()
