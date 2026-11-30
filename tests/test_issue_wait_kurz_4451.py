"""Das Werkzeug `wait` reicht `kurz` an die issue-api durch (#4451, issue-api 33717e8).

`kurz` ist die Zeile in „Wartet auf dich“ (zwei bis vier Wörter, nur bei wer="user:…"). Die issue-api prüft den
Wert; das Werkzeug gibt ihn unverändert weiter und schickt ohne `kurz` genau dieselbe Anfrage wie vorher.
"""
import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")


def _attrappe(monkeypatch):
    import server
    calls = []

    async def _f(method, path, json_body=None, params=None, **kw):
        calls.append({"method": method, "path": path, "json": json_body})
        return {"ok": True}

    monkeypatch.setattr(server, "call_issue_api", _f)
    return server, calls


def test_wait_mit_kurz(monkeypatch):
    server, calls = _attrappe(monkeypatch)
    asyncio.run(server.issue_wait(id=7, wer="user:a@b.example", was="Bitte die Probesendung anhoeren",
                                  kurz="Probesendung anhören"))
    assert calls == [{"method": "POST", "path": "/api/v1/issues/7/warten",
                      "json": {"wer": "user:a@b.example", "was": "Bitte die Probesendung anhoeren",
                               "kurz": "Probesendung anhören"}}]


def test_wait_ohne_kurz_wie_vorher(monkeypatch):
    server, calls = _attrappe(monkeypatch)
    asyncio.run(server.issue_wait(id=7, wer="agent:Comm", was="Freigabe fuer den Export",
                                  nachfassen_am="2026-12-01T09:00:00Z"))
    assert calls[0]["json"] == {"wer": "agent:Comm", "was": "Freigabe fuer den Export",
                                "nachfassen_am": "2026-12-01T09:00:00Z"}
