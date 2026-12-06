"""#5272 (Alex 06.12., Entscheidung Cloud 20075): Werkzeug `profilbild_setzen(session_name, storage_id|null)` ruft
`PUT /api/sessions/<name>/profilbild` mit `{"storage_id": …}`. Pruefung, Kopie und Rechte liegen in der cloud-api.

Wie test_session_config_parent: die Werkzeugfunktion wird aus server.py herausgeloest und AUSGEFUEHRT, mit
ersetztem call_cloud_api. Gegenprobe: am alten Stand gibt es das Werkzeug nicht.
"""
import ast
import asyncio
import pathlib
import urllib.parse
from typing import Any, Dict, Optional

import httpx

QUELLE = pathlib.Path(__file__).resolve().parents[1] / "server.py"


def _werkzeug(antwort=None):
    baum = ast.parse(QUELLE.read_text())
    fns = [n for n in baum.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
           and n.name in ("cloud_profilbild_setzen", "_sitzung_pfad", "_ist_fehler", "_cloud_antwort")]
    for fn in fns:
        fn.decorator_list = []
    rufe = []

    async def call_cloud_api(method, path, json_body=None, **k):
        rufe.append((method, path, json_body))
        if isinstance(antwort, Exception):
            raise antwort
        return antwort if antwort is not None else {"action": "updated"}
    ns = {"Dict": Dict, "Any": Any, "Optional": Optional, "urllib": urllib, "httpx": httpx,
          "call_cloud_api": call_cloud_api}
    exec(compile(ast.fix_missing_locations(ast.Module(body=fns, type_ignores=[])), str(QUELLE), "exec"), ns)
    return ns["cloud_profilbild_setzen"], rufe


def test_setzt_und_nimmt_weg():
    f, rufe = _werkzeug()
    asyncio.run(f("CloudV2", 138955))
    asyncio.run(f("CloudV2", None))
    assert rufe == [("PUT", "/api/sessions/CloudV2/profilbild", {"storage_id": 138955}),
                    ("PUT", "/api/sessions/CloudV2/profilbild", {"storage_id": None})]


def test_name_ist_ein_pfadsegment():
    f, rufe = _werkzeug()
    asyncio.run(f("../x/restart", 1))
    assert rufe[0][1] == "/api/sessions/..%2Fx%2Frestart/profilbild"


def test_ablehnung_kommt_mit_grund_zurueck():
    req = httpx.Request("PUT", "http://cloud.test/api/sessions/X/profilbild")
    fehler = httpx.HTTPStatusError("422", request=req, response=httpx.Response(
        422, request=req, json={"error": "privat", "message": "Das Objekt ist privat."}))
    f, _ = _werkzeug(fehler)
    erg = asyncio.run(f("X", 5))
    assert erg.get("status") == 422 and erg.get("error") == "privat", erg


def test_storage_id_ist_pflicht():
    """null nimmt das Bild weg; ein vergessener Wert darf es nicht tun."""
    baum = ast.parse(QUELLE.read_text())
    (fn,) = [n for n in baum.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "cloud_profilbild_setzen"]
    namen = [a.arg for a in fn.args.args]
    assert namen == ["session_name", "storage_id"] and not fn.args.defaults
