"""#8643: Ganze Schaubilder aus einer Datei aufs Board, genannte Bilder gleich gebunden (content-MCP)."""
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


def _zusage(nr, **anders):
    """Antwort der content-api auf eine Bindung (post_media.bind_media)."""
    return {"storage_id": nr, "scope": "content-post:7", "created": True, **anders}


@pytest.fixture
def netz(monkeypatch):
    """content-api, cloud-api und Storage als Attrappen. `n.datei`: Inhalt, den Storage liefert."""
    class N:
        content, cloud, abrufe = [], [], []
        datei, item, meta, status = b"[]", {"id": 77, "url": SIGNIERT}, {"id": 77}, 200
        agent = "INSECTA"
    n = N()
    n.content, n.cloud, n.abrufe, n.gebunden = [], [], [], []
    n.am_board, n.absagen = None, {}          # Bilder laut content-api; Bildnummer zu Antwort oder Ausnahme beim Binden

    async def _content(method, endpoint, *, params=None, json_body=None):
        n.content.append((method, endpoint, json_body))
        return {"post_id": 7, "doc_version": 3, "angelegt": 1, **({"bilder": n.am_board} if n.am_board else {})}

    async def _cloud(method, endpoint, *, params=None, json_body=None):
        n.cloud.append((method, endpoint, json_body))
        return {"items": [n.item]}

    async def _meta(item, object_id):
        return n.meta

    def _storage(request):
        if request.url.path.endswith("/media-grants"):
            nr = json.loads(request.content)["storage_id"]
            n.gebunden.append((str(request.url), nr, dict(request.headers)))
            antwort = n.absagen.get(nr, httpx.Response(201, json=_zusage(nr)))
            if isinstance(antwort, Exception):
                raise antwort
            return antwort
        n.abrufe.append(request)
        return httpx.Response(n.status, content=n.datei)
    echt = httpx.AsyncClient
    monkeypatch.setattr(server, "call_content_api", _content)
    monkeypatch.setattr(server, "call_cloud_api", _cloud)
    monkeypatch.setattr(server, "_meta_zum_link", _meta)
    monkeypatch.setattr(server, "STORAGE_API_BASE", "http://storage.intern:8002")
    monkeypatch.setattr(server, "CONTENT_API_BASE", "http://content.intern:8015")
    monkeypatch.setattr(server, "CONTENT_API_KEY", "dienst-schluessel")
    monkeypatch.setattr(server.httpx, "AsyncClient",
                        lambda **kw: echt(transport=httpx.MockTransport(_storage), **kw))
    import auth
    monkeypatch.setattr(auth, "current_caller_verified_agent", lambda: n.agent)
    monkeypatch.setattr(auth, "current_caller_jwt", lambda: "ausweis-des-agenten")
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


def _schaubild(netz, bilder, **kw):
    netz.datei = json.dumps([NOTIZ, *(_bild(f"b{i}", nr) for i, nr in enumerate(bilder))]).encode()
    return _rufe("board_schaubild_setzen", {"post_id": 7, "name": "plan", "storage_id": 77, **kw})


def test_datei_allein_macht_kein_bild_sichtbar(netz):
    """ReviewCodex 46373 M2: Die Vorlage kann von jemand anderem sein. Ohne genannte Nummern wird nichts gebunden."""
    netz.am_board = [11, 12]
    aus = _schaubild(netz, [11, 12])
    assert netz.gebunden == [] and aus["bilder"] == [11, 12] and "bindung" not in aus
    assert "bindung" not in _schaubild(netz, [11, 12], bilder_binden=[]) and netz.gebunden == []


def test_nur_genannte_und_bestaetigte_bilder_werden_gebunden(netz):
    """M1: 21 steht in der Datei, liegt aber laut content-api nicht am Board. 99 steht nicht einmal in der Datei."""
    netz.am_board = [22, 23]
    aus = _schaubild(netz, [21, 22, 23], bilder_binden=[21, 22, 22, 99])
    assert [nr for _u, nr, _h in netz.gebunden] == [22]
    assert aus["bindung"] == {"gebunden": 1, "nicht_gebunden": {
        "anzahl": 2, "gruende": {"21": "nicht_am_board", "99": "nicht_am_board"}}}
    url, _nr, kopf = netz.gebunden[0]
    assert url == "http://content.intern:8015/api/v1/posts/7/media-grants"
    assert kopf["authorization"] == "Bearer ausweis-des-agenten" and "x-api-key" not in kopf


def test_ohne_bestaetigung_der_content_api_wird_nichts_gebunden(netz):
    netz.am_board = None                                  # aeltere content-api ohne das Feld
    aus = _schaubild(netz, [21], bilder_binden=[21])
    assert netz.gebunden == [] and aus["bindung"]["nicht_gebunden"]["gruende"] == {"21": "nicht_am_board"}


def test_abgewiesenes_schaubild_bindet_nichts(netz, monkeypatch):
    async def _nein(method, endpoint, **kw):
        raise RuntimeError("Upstream 404 from PUT http://intern/x: Post not found")
    monkeypatch.setattr(server, "call_content_api", _nein)
    with pytest.raises(Exception, match="404"):
        _schaubild(netz, [11], bilder_binden=[11])
    with pytest.raises(Exception, match="404"):
        _rufe("board_objekte_anlegen", {"post_id": 7, "objekte": [_bild("b1", 11)]})
    assert netz.gebunden == []


def test_gruende_sind_bekannte_codes_und_kein_dienstwort_steht_im_protokoll(netz, caplog):
    """M3: Was die Gegenstelle schreibt, kommt weder in die Antwort noch ins Journal."""
    geheim = "PRUEFTEXT-GEHEIM"
    netz.absagen = {
        11: httpx.Response(403, json={"detail": {"error": "not_own_file", "message": geheim}}),
        12: httpx.Response(403, json={"detail": geheim}),
        13: httpx.Response(502, text=geheim),
        14: httpx.Response(422, json={"detail": {"error": geheim}}),
        15: httpx.Response(422, json={"detail": {"error": "unbekannterwert"}}),
        16: httpx.ReadTimeout(geheim),
        17: httpx.Response(201, text=geheim),
        18: httpx.Response(422, json=[geheim]),
    }
    netz.am_board = list(range(11, 20))
    with caplog.at_level("DEBUG"):
        aus = _schaubild(netz, range(11, 20), bilder_binden=list(range(11, 20)))
    assert aus["bindung"] == {"gebunden": 1, "nicht_gebunden": {"anzahl": 8, "gruende": {
        "11": "not_own_file", "12": "http_403", "13": "http_502", "14": "http_422", "15": "http_422",
        "16": "nicht_erreichbar", "17": "unerwartete_antwort", "18": "http_422"}}}
    assert "not_own_file" in caplog.text, "der Code steht im Journal"
    for wort in (geheim, "unbekannterwert", "ausweis-des-agenten"):
        assert wort not in caplog.text and wort not in json.dumps(aus), wort


@pytest.mark.parametrize("antwort", [
    httpx.Response(201), httpx.Response(204), httpx.Response(201, json={}), httpx.Response(201, json=[]),
    httpx.Response(201, json=None), httpx.Response(201, json=_zusage(12)),
    httpx.Response(201, json=_zusage(11, scope="content-post:8")), httpx.Response(201, json=_zusage(11, scope=None)),
    httpx.Response(201, json=_zusage(11, created=None)), httpx.Response(201, json=_zusage(11, created="ja"))])
def test_erfolg_ohne_bestaetigung_zaehlt_nicht_als_gebunden(netz, antwort):
    """ReviewCodex 46378: Nur die Zusage fuer genau dieses Bild an genau diesem Board zaehlt."""
    netz.absagen, netz.am_board = {11: antwort}, [11]
    offen = {"gebunden": 0, "nicht_gebunden": {"anzahl": 1, "gruende": {"11": "unerwartete_antwort"}}}
    assert _schaubild(netz, [11], bilder_binden=[11])["bindung"] == offen
    assert _rufe("board_objekte_anlegen", {"post_id": 7, "objekte": [_bild("b1", 11)]})["bindung"] == offen


def test_schon_gebunden_zaehlt_als_gebunden(netz):
    netz.absagen, netz.am_board = {11: httpx.Response(201, json=_zusage(11, created=False))}, [11]
    assert _schaubild(netz, [11], bilder_binden=[11])["bindung"] == {"gebunden": 1}


def test_viele_absagen_nennen_die_gesamtzahl(netz):
    nummern = list(range(100, 151))
    netz.am_board = nummern
    netz.absagen = {nr: httpx.Response(404, json={"detail": {"error": "not_owner_or_missing"}}) for nr in nummern}
    offen = _schaubild(netz, nummern, bilder_binden=nummern)["bindung"]["nicht_gebunden"]
    assert offen["anzahl"] == 51 and len(offen["gruende"]) == 50


def test_anlegen_bindet_die_genannten_bilder_ohne_bild_bleibt_die_antwort_gleich(netz):
    assert _rufe("board_objekte_anlegen", {"post_id": 7, "objekte": [NOTIZ]}) == {
        "post_id": 7, "doc_version": 3, "angelegt": 1}
    aus = _rufe("board_objekte_anlegen", {"post_id": 7, "objekte": [_bild("b1", 11), _bild("b2", 11)]})
    assert aus["bindung"] == {"gebunden": 1} and [nr for _u, nr, _h in netz.gebunden] == [11]


def test_ein_dokument_wird_nicht_gebunden(netz):
    """#8762: Die Karte gibt niemandem ein Recht an der Datei, auch wenn sie eine Storage-Nummer traegt."""
    karte = {**_bild("d1", 12), "art": "dokument", "text": "Bericht"}
    aus = _rufe("board_objekte_anlegen", {"post_id": 7, "objekte": [karte]})
    assert "bindung" not in aus and netz.gebunden == []


def test_werkzeugtexte_sagen_wer_die_bilder_sieht():
    tools = {t.name: t.description for t in asyncio.run(server.content_mcp.list_tools())}
    for name in ("board_objekte_anlegen", "board_schaubild_setzen"):
        text = " ".join(tools[name].split())
        assert "everyone who may read the board" in text and "media_bind" in text, name


def test_board_get_knapp(monkeypatch):
    gesehen = []

    async def _content(method, endpoint, *, params=None, json_body=None):
        gesehen.append((method, endpoint, params))
        return {}
    monkeypatch.setattr(server, "call_content_api", _content)
    asyncio.run(server.content_mcp.call_tool("board_get", {"post_id": 7, "detail": "knapp"}))
    asyncio.run(server.content_mcp.call_tool("board_get", {"post_id": 7}))
    assert gesehen == [("GET", "/api/v1/posts/7/board", {"detail": "knapp"}), ("GET", "/api/v1/posts/7/board", None)]
