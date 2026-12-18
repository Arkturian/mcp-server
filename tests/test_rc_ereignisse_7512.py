"""Vertragsproben #7512, ohne Netz. Nur die Testkonten des lokalen Pruefers."""
import asyncio
import json
import logging
import httpx
import pytest
from starlette.applications import Starlette
from test_rc_7512 import auth, gw, dot, v, server, DOT
from test_assistent_ereignisse_7512 import KOPF, _rpc, _post, _vorbau, ae


@pytest.fixture
def gateway(dot,monkeypatch):
    app=Starlette()
    app.mount(server.ASSISTENT_PATH,server.assistent_app)
    app.add_middleware(auth.JWTAuthMiddleware)
    gesehen=[]
    async def ruf(methode="events/subscribe",aud=DOT,scope="mcp:assistent",pfad="/assistent/",grund="ok"):
        t = v._token(v._connector(aud=aud,scope=scope,eng=True,superadmin=False)) if aud else None
        koepfe=dict(KOPF)
        if t:
            koepfe.update(Authorization="Bearer "+t)
        async def innen(method,url,*,headers,json_body,**kw):
            gesehen.append((method,url.split("/api/")[-1],headers=={"Authorization":"Bearer "+t}))
            if grund=="netz":
                raise httpx.ConnectError("Testausfall")
            if grund=="probe":
                r = httpx.Response(422,json={"error":"abo_abgelehnt","grund":"challenge_failed"},
                                   request=httpx.Request("POST",url))
                r.raise_for_status()
            return {} if "abbestellen" in url else dict(id="sub_x",refreshBefore=None,cursor=None,truncated=False)
        monkeypatch.setattr(server,"_fetch_json",innen)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app,raise_app_exceptions=False),
                                     base_url="http://127.0.0.1:8000") as c:
            if methode=="GET":
                return await c.get(pfad,headers=koepfe)
            d=dict(mode="webhook",url="https://hooks.example.com/test")
            if methode=="events/subscribe":
                d["secret"]="testmarker-7512"
            return await c.post(pfad,headers=koepfe,content=_rpc(methode,dict(name="nachricht",delivery=d),17))
    return lambda *a, **k: asyncio.run(ruf(*a, **k)),gesehen


@pytest.mark.parametrize("aud,scope", [(DOT, "openid"),(v.CHATGPT, "mcp:assistent"),(None,"")])
def test_anmeldung(gateway,aud,scope):
    ruf,gesehen=gateway
    r=ruf(aud=aud,scope=scope)
    assert r.status_code==403 and gesehen==[]


def test_get(gateway):
    ruf,gesehen=gateway
    r=ruf("GET")
    assert (r.status_code,r.headers.get("allow"))==(405,"POST, DELETE") and gesehen==[]


@pytest.mark.parametrize("methode,weg",[("events/subscribe","assistent/abos"),
    ("events/unsubscribe","assistent/abos/abbestellen")])
def test_ausweis_im_weg(gateway,caplog,methode,weg):
    ruf,gesehen=gateway
    caplog.set_level(logging.DEBUG)
    r=ruf(methode)
    assert r.status_code==200 and "result" in r.json() and r.json()["id"]==17
    assert gesehen==[("POST",weg,True)]
    assert "testmarker-7512" not in r.text + caplog.text


def test_probe(gateway):
    ruf,gesehen=gateway
    r=ruf(grund="probe")
    assert r.status_code==200 and r.json()["error"]["code"]==-32015
    assert r.json()["error"]["data"]=={"reason":"challenge_failed"}


def test_netz(gateway):
    ruf,gesehen=gateway
    r=ruf(grund="netz")
    assert r.status_code==200 and r.json()["error"]["code"]==-32603
    assert r.json()["id"]==17


def test_fremder_unterpfad(gateway):
    ruf,gesehen=gateway
    r=ruf(pfad="/assistent/anderer")
    assert r.status_code==404 and gesehen==[]


def test_unveraendert_bei_anderer_methode():
    vor, innen, gesehen=_vorbau()
    r=asyncio.run(_post(vor,_rpc("tools/list",{"_meta":{"test":"x"*ae.KOERPER_MAX}})))
    assert r.status_code==200 and len(innen.gesehen)==1 and gesehen==[]
