"""#5239: Die Werkzeuge für Gmail-Regeln rufen die Routen von comm-api mit
dem richtigen Pfad und Rumpf. Zugang prüft comm-api selbst."""
from __future__ import annotations
import asyncio
import os
import unittest
from unittest.mock import AsyncMock, patch

os.environ.setdefault("MCP_SERVERS", "comm")
import server  # noqa: E402


def _ruf(coro):
    with patch.object(server, "call_comm_api", new=AsyncMock(return_value={})) as call:
        asyncio.run(coro())
    return call.call_args.args, call.call_args.kwargs


class RegelnWerkzeuge(unittest.TestCase):
    def test_regel_anlegen(self):
        args, kw = _ruf(lambda: server.comm_gmail_rule_create(
            "apopovic", {"from": "x@y"}, {"removeLabelIds": ["INBOX"]}))
        self.assertEqual(args, ("POST", "/api/v1/gmail/apopovic/regeln"))
        self.assertEqual(kw["json_body"], {"kriterien": {"from": "x@y"}, "aktion": {"removeLabelIds": ["INBOX"]}})

    def test_regel_loeschen_kodiert_id(self):
        args, _ = _ruf(lambda: server.comm_gmail_rule_delete("apopovic", "a/b"))
        self.assertEqual(args[0], "DELETE")
        self.assertNotIn("a/b", args[1])

    def test_bereinigen_probe_ist_vorgabe(self):
        args, kw = _ruf(lambda: server.comm_gmail_cleanup("apopovic", "from:x", "archivieren"))
        self.assertEqual(args, ("POST", "/api/v1/gmail/apopovic/bereinigen"))
        self.assertIs(kw["json_body"]["probe"], True)
        self.assertNotIn("label_id", kw["json_body"])

    def test_listen_und_labels(self):
        self.assertEqual(_ruf(lambda: server.comm_gmail_rules("apopovic"))[0],
                         ("GET", "/api/v1/gmail/apopovic/regeln"))
        self.assertEqual(_ruf(lambda: server.comm_gmail_labels("apopovic"))[0],
                         ("GET", "/api/v1/gmail/apopovic/labels"))
        args, kw = _ruf(lambda: server.comm_gmail_label_create("apopovic", "Newsletter"))
        self.assertEqual(kw["json_body"], {"name": "Newsletter"})


if __name__ == "__main__":
    unittest.main()
