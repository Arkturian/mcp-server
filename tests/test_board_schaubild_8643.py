"""#8643: Ganze Schaubilder aus einer Datei aufs Board, Bilder gleich gebunden (content-MCP)."""
import asyncio
import json
import os

import httpx
import pytest

for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

import board_tools  # noqa: E402
import server  # noqa: E402

NOTIZ = {"id": "a", "art": "notiz", "x": 0, "y": 0, "w": 10, "h": 10, "text": "Hallo"}
SIGNIERT = "https://oeffentlich.example/storage/media/77?exp=1&kid=k1&sig=abc"


def _bild(oid, nr):
    return {"id": oid, "art": "bild", "x": 0, "y": 0, "w": 10, "h": 10, "storage_id": nr}


def _rufe(name, argumente):
    ergebnis = asyncio.run(server.content_mcp.call_tool(name, argumente))
    teile = ergebnis[0] if isinstance(ergebnis, tuple) else ergebnis
    return json.loads(teile[0].text)


@pytest.fixture
def netz(monkeypatch):
    """content-api, cloud-api und Storage als Attrappen. `n.datei`: Inhalt, den Storage liefert."""
    class N:
        content, cloud, abrufe = [], [], []
        datei, item, meta, status, fehler = b"[]", {"id": 77, "url": SIGNIERT}, {"id": 77}, 200, {}
        agent = "INSECTA"
    n = N()
    n.content, n.cloud, n.abrufe = [], [], []

    async def _content(method, endpoint, *, params=None, json_body=None):
        n.content.append((method, endpoint, json_body))
        nr = (json_body or {}).get("storage_id")
        if nr in n.fehler:
            raise RuntimeError(n.fehler[nr])
        return {"post_id": 7, "doc_version": 3, "angelegt": 1}

    async def _cloud(method, endpoint, *, params=None, json_body=None):
        n.cloud.append((method, endpoint, json_body))
        return {"items": [n.item]}

    async def _meta(item, object_id):
        return n.meta

    def _storage(request):
        n.abrufe.append(request)
        return httpx.Response(n.status, content=n.datei)
    echt = httpx.AsyncClient
    monkeypatch.setattr(server, "call_content_api", _content)
    monkeypatch.setattr(server, "call_cloud_api", _cloud)
    monkeypatch.setattr(server, "_meta_zum_link", _meta)
    monkeypatch.setattr(server, "STORAGE_API_BASE", "http://storage.intern:8002")
    monkeypatch.setattr(server.httpx, "AsyncClient",
                        lambda **kw: echt(transport=httpx.MockTransport(_storage), **kw))
    import auth
    monkeypatch.setattr(auth, "current_caller_verified_agent", lambda: n.agent)
    return n


def test_datei_wird_mit_dem_ausweis_des_agenten_geholt_und_gesetzt(netz):
    netz.datei = json.dumps([NOTIZ]).encode()
    aus = _rufe("board_schaubild_setzen", {"post_id": 7, "name": "plan", "storage_id": 77})
    assert netz.cloud == [("POST", "/api/agents/self/media-urls", {"ids": [77]})]
    ziel = netz.abrufe[0].url
    assert ziel.host == "storage.intern" and ziel.params["sig"] == "abc", "nie der Host aus dem Link"
    assert not {"x-api-key", "authorization"} & set(netz.abrufe[0].headers), "nur die Signatur, kein Dienstschluessel"
    assert netz.content == [("PUT", "/api/v1/posts/7/board/schaubilder/plan",
                             {"objekte": [NOTIZ], "ueberschreiben": False})]
    assert aus == {"post_id": 7, "doc_version": 3, "angelegt": 1}


def test_versatz_praefix_und_ueberschreiben_gehen_mit_null_auch(netz):
    netz.datei = json.dumps({"objekte": [NOTIZ]}).encode()
    _rufe("board_schaubild_setzen", {"post_id": 7, "name": "plan", "storage_id": 77, "x": 0, "y": -5.5,
                                     "praefix": "", "ueberschreiben": True})
    assert netz.content[0][2] == {"objekte": [NOTIZ], "ueberschreiben": True, "x": 0, "y": -5.5, "praefix": ""}


@pytest.mark.parametrize("daten", [[NOTIZ], {"objekte": [NOTIZ]}, {"post_id": 7, "text": "", "objekte": [NOTIZ]},
                                   {"result": {"objekte": [NOTIZ]}}])
def test_erlaubte_formen_der_datei(daten):
    assert board_tools.objekte_aus(json.dumps(daten).encode()) == [NOTIZ]
    assert board_tools.objekte_aus(b"\xef\xbb\xbf" + json.dumps(daten).encode()) == [NOTIZ]


@pytest.mark.parametrize("inhalt,code", [(b"kein json", "board_datei_kein_json"), (b"\xff\xfe", "board_datei_kein_json"),
                                         (b"[]", "board_datei_ohne_objekte"), (b"{}", "board_datei_ohne_objekte"),
                                         (b"[1]", "board_datei_ohne_objekte"), (b"7", "board_datei_ohne_objekte")])
def test_unbrauchbare_datei_erreicht_das_board_nicht(netz, inhalt, code):
    netz.datei = inhalt
    with pytest.raises(Exception, match=code):
        _rufe("board_schaubild_setzen", {"post_id": 7, "name": "plan", "storage_id": 77})
    assert netz.content == []


@pytest.mark.parametrize("aendern,fehler", [
    ({"item": {"id": 77, "error": "not_granted"}}, "not_granted"),
    ({"item": {"id": 78, "url": SIGNIERT}}, "not_granted"),
    ({"meta": {"encrypted": True}}, "encrypted_not_supported"),
    ({"status": 403}, "storage_403"),
    ({"datei": b"[" + b" " * board_tools.MAX_BYTES + b"]"}, "too_large"),
])
def test_nicht_lesbare_datei_erreicht_das_board_nicht(netz, aendern, fehler):
    for k, v in aendern.items():
        setattr(netz, k, v)
    aus = _rufe("board_schaubild_setzen", {"post_id": 7, "name": "plan", "storage_id": 77})
    assert aus["error"] == fehler and netz.content == []


def test_fremder_link_wird_nicht_abgerufen(netz):
    """Ein Link auf ein anderes Objekt: geholt wird nur die genannte Nummer beim eigenen Storage, ohne Signatur."""
    netz.item = {"id": 77, "url": SIGNIERT.replace("/77", "/99")}
    netz.status = 403
    assert _rufe("board_schaubild_setzen", {"post_id": 7, "name": "p", "storage_id": 77})["error"] == "storage_403"
    assert str(netz.abrufe[0].url) == "http://storage.intern:8002/storage/media/77"


def test_nur_fuer_agenten(netz):
    netz.agent = ""
    with pytest.raises(Exception, match="requires_agent"):
        _rufe("board_schaubild_setzen", {"post_id": 7, "name": "plan", "storage_id": 77})
    assert netz.cloud == [] and netz.content == []


def test_bilder_werden_gebunden_und_ungebundene_genannt(netz):
    netz.datei = json.dumps([NOTIZ, _bild("b1", 11), _bild("b2", 12), _bild("b3", 11), _bild("b4", 13)]).encode()
    netz.fehler = {12: 'Upstream 403 from POST http://intern/x: {"error": "not_own_file", "message": "geheim"}',
                   13: "Upstream 502 from POST http://intern/x: kaputt"}
    aus = _rufe("board_schaubild_setzen", {"post_id": 7, "name": "plan", "storage_id": 77})
    assert netz.content[0][0] == "PUT", "erst das Schaubild, dann die Bilder"
    assert sorted(b["storage_id"] for m, e, b in netz.content[1:]) == [11, 12, 13]
    assert {e for m, e, b in netz.content[1:]} == {"/api/v1/posts/7/media-grants"}
    assert aus["bilder"]["gebunden"] == 1
    assert aus["bilder"]["nicht_gebunden"] == {"12": "not_own_file", "13": "http_502"}
    assert "intern" not in json.dumps(aus)


def test_abgewiesenes_schaubild_bindet_nichts(netz):
    netz.datei = json.dumps([_bild("b1", 11)]).encode()

    async def _nein(method, endpoint, **kw):
        netz.content.append((method, endpoint, None))
        raise RuntimeError('Upstream 404 from PUT http://intern/x: Post not found')
    server.call_content_api = _nein                      # von monkeypatch gesetzt, wird dort zurueckgenommen
    with pytest.raises(Exception, match="404"):
        _rufe("board_schaubild_setzen", {"post_id": 7, "name": "plan", "storage_id": 77})
    assert [m for m, *_ in netz.content] == ["PUT"]


def test_anlegen_bindet_bilder_ohne_bild_bleibt_die_antwort_gleich(netz):
    assert _rufe("board_objekte_anlegen", {"post_id": 7, "objekte": [NOTIZ]}) == {
        "post_id": 7, "doc_version": 3, "angelegt": 1}
    aus = _rufe("board_objekte_anlegen", {"post_id": 7, "objekte": [_bild("b1", 11)]})
    assert aus["bilder"] == {"gebunden": 1}
    assert netz.content[-1] == ("POST", "/api/v1/posts/7/media-grants", {"storage_id": 11})


def test_board_get_knapp(monkeypatch):
    gesehen = []

    async def _content(method, endpoint, *, params=None, json_body=None):
        gesehen.append((method, endpoint, params))
        return {}
    monkeypatch.setattr(server, "call_content_api", _content)
    asyncio.run(server.content_mcp.call_tool("board_get", {"post_id": 7, "detail": "knapp"}))
    asyncio.run(server.content_mcp.call_tool("board_get", {"post_id": 7}))
    assert gesehen == [("GET", "/api/v1/posts/7/board", {"detail": "knapp"}), ("GET", "/api/v1/posts/7/board", None)]
