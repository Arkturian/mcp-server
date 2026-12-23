"""#8259: send_message setzt bei einer Mail-Antwort den Bezug auf die Ursprungsmail."""
from __future__ import annotations
import asyncio
import os
import unittest
from unittest.mock import AsyncMock, patch

os.environ.setdefault("MCP_SERVERS", "comm")
import server  # noqa: E402

FELDER = {"in_reply_to_message_id", "references", "reply_to_gmail_message_id", "inherit_cc", "antwort_auf"}


class AntwortAufTests(unittest.TestCase):
    def _rumpf(self, *args, **kw):
        with patch.object(server, "call_comm_api", new=AsyncMock(return_value={})) as call:
            asyncio.run(server.comm_send_message(*args, **kw))
            self.assertEqual(call.call_args.args, ("POST", "/api/v1/send"))
            return call.call_args.kwargs["json_body"]

    def test_rfc_message_id(self):
        for wert in ("<a.1@x.at>", "a.1@x.at", "  <a.1@x.at> "):
            r = self._rumpf("email", "k@x.at", "B", subject="Re: S", antwort_auf=wert)
            self.assertEqual(r["in_reply_to_message_id"], "<a.1@x.at>")
            self.assertEqual(r["references"], ["<a.1@x.at>"])

    def test_gmail_message_id_ohne_cc(self):
        r = self._rumpf("email", "k@x.at", "B", antwort_auf="19b0c1d2e3f4a5b6")
        self.assertEqual((r["reply_to_gmail_message_id"], r["inherit_cc"]), ("19b0c1d2e3f4a5b6", False))
        self.assertNotIn("in_reply_to_message_id", r)

    def test_ohne_angabe_rumpf_wie_bisher(self):
        self.assertEqual(self._rumpf("email", "k@x.at", "B"), {"channel": "email", "to": "k@x.at", "body": "B"})
        self.assertFalse(FELDER & set(self._rumpf("whatsapp", "k@x.at", "B")))

    def test_ungueltig_sendet_nicht(self):
        for kanal, wert in (("whatsapp", "<a@x.at>"), ("email", "irgendwas"), ("email", "<a@x.at>\r\nBcc: b@x.at"),
                            ("email", "<a@x.at> <b@x.at>")):
            with patch.object(server, "call_comm_api", new=AsyncMock(return_value={})) as call:
                with self.assertRaises(ValueError):
                    asyncio.run(server.comm_send_message(kanal, "k@x.at", "B", antwort_auf=wert))
                call.assert_not_called()


if __name__ == "__main__":
    unittest.main()
