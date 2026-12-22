"""auswertung_monat (#7784): Datei der tree-api mit dem Ausweis des Aufrufers holen, privat ablegen."""
import asyncio
import hashlib
import os

import httpx
import pytest

for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

import server  # noqa: E402

INHALT = b"PK-erfundene-datei"
MAIL = "a@example.com"


@pytest.fixture()
def welt(monkeypatch):
    """tree-api als MockTransport, Storage als Aufzeichnung, Aufrufer ist ein Agent."""
    w = {"anfragen": [], "ablage": [], "antwort": httpx.Response(
        200, content=INHALT, headers={"content-disposition": 'attachment; filename="liste-1-eigene-2026-12.xlsx"'})}

    def tree(request):
        w["anfragen"].append(request)
        return w["antwort"]

    echt = httpx.AsyncClient
    monkeypatch.setattr(server.httpx, "AsyncClient",
                        lambda **kw: echt(transport=httpx.MockTransport(tree), **kw))

    async def ablegen(inhalt, name, *, form_fields=None, share_scopes=None):
        w["ablage"].append((inhalt, name, form_fields, share_scopes))
        return {"id": 4711, "file_url": "https://storage.example/geheim"}
    monkeypatch.setattr(server, "call_storage_upload", ablegen)
    monkeypatch.setattr(server, "_caller_auth_headers", lambda *a, **k: {"Authorization": "Bearer aufrufer"})
    monkeypatch.setattr(server, "_require_agent", lambda name: None)
    return w


def _rufe(**args):
    return asyncio.run(server.tree_mcp._tool_manager.get_tool("auswertung_monat").fn(**args))


def test_datei_landet_privat_beim_aufrufer(welt):
    r = _rufe(project_id=5, monat="2026-12", liste="eigene", ab="2026-11", person=MAIL, plan_person_id=4)
    anfrage, = welt["anfragen"]
    assert str(anfrage.url).startswith(server.TREE_API_BASE + "/api/v1/projects/5/auswertung?")
    assert dict(anfrage.url.params) == {"monat": "2026-12", "liste": "eigene", "ab": "2026-11", "format": "xlsx",
                                        "person": MAIL, "plan_person_id": "4"}
    assert anfrage.headers["authorization"] == "Bearer aufrufer"
    (inhalt, name, felder, teilen), = welt["ablage"]
    assert (inhalt, name, teilen) == (INHALT, "liste-1-eigene-2026-12.xlsx", None)
    assert felder["private"] == "true" and felder["is_public"] == "false" and felder["ai_mode"] == "none"
    assert MAIL not in str(felder)
    assert (r["storage_id"], r["sha256"]) == (4711, hashlib.sha256(INHALT).hexdigest())
    assert "geheim" not in str(r)  # keine Adresse der Datei, nur ihre Nummer


def test_nur_gesetzte_parameter(welt):
    _rufe(project_id=5, monat="2026-12")
    assert dict(welt["anfragen"][0].url.params) == {"monat": "2026-12", "liste": "arbeitspakete", "format": "xlsx"}


@pytest.mark.parametrize("status,detail", [(403, "stunden_nicht_freigegeben"), (422, "plan_person_fehlt"),
                                           (404, "Project not found")])
def test_absage_legt_nichts_ab_und_nennt_die_person_nicht(welt, status, detail):
    welt["antwort"] = httpx.Response(status, json={"detail": detail})
    with pytest.raises(RuntimeError) as exc:
        _rufe(project_id=5, monat="2026-12", liste="eigene", person=MAIL)
    assert f"Upstream {status}" in str(exc.value) and detail in str(exc.value) and MAIL not in str(exc.value)
    assert welt["ablage"] == []


def test_antwort_ohne_datei_wird_nicht_abgelegt(welt):
    welt["antwort"] = httpx.Response(200, json={"ok": True})
    with pytest.raises(RuntimeError):
        _rufe(project_id=5, monat="2026-12")
    assert welt["ablage"] == []


def test_nur_fuer_agenten():
    with pytest.raises(ValueError, match="auswertung_monat_requires_agent"):
        _rufe(project_id=5, monat="2026-12")


def test_stufe_lesen():
    assert server.TREE_WERKZEUG_STUFEN["auswertung_monat"] == "read"
