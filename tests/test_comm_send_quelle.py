"""send_message schickt `source` nur, wenn der Agent es nennt. Sonst wählt
comm-api die Quelle des Kanals (WhatsApp → `whatsapp`). Vorher stand
`arkturian` fest im Rumpf, und WhatsApp scheiterte mit 422 (03.12.2026)."""
from __future__ import annotations
import asyncio
import os
import unittest
from unittest.mock import AsyncMock, patch

os.environ.setdefault("MCP_SERVERS", "comm")
import server  # noqa: E402


class QuelleTests(unittest.TestCase):
    def test_ohne_source_kein_feld(self):
        with patch.object(server, "call_comm_api", new=AsyncMock(return_value={})) as call:
            asyncio.run(server.comm_send_message("whatsapp", "t@x.at", "Hallo"))
            self.assertNotIn("source", call.call_args.kwargs["json_body"])

    def test_mit_source_durchgereicht(self):
        with patch.object(server, "call_comm_api", new=AsyncMock(return_value={})) as call:
            asyncio.run(server.comm_send_message("email", "t@x.at", "Hallo", source="noreply", subject="S"))
            self.assertEqual(call.call_args.kwargs["json_body"]["source"], "noreply")


if __name__ == "__main__":
    unittest.main()
