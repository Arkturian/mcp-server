"""Vergleich am echten MCP-Server, eigene Testausweise, keine Netzaufrufe. Allein starten."""
import asyncio
import httpx
from starlette.applications import Starlette
from test_rc_7512 import auth, gw, dot, v, server, DOT


def test_vergleich(dot,monkeypatch):
    async def ruf(*a,**k):
        return {"id":"sub_test"}
    monkeypatch.setattr(server,"_cloud_antwort",ruf)
    monkeypatch.setattr(server.assistent_mcp.session_manager,"_has_started",False)  # angepasst: gemeinsame Suite
    app=Starlette()
    app.mount(server.ASSISTENT_PATH,server.assistent_app)
    app.add_middleware(auth.JWTAuthMiddleware)
    t=v._token(v._connector(aud=DOT,scope="mcp:assistent",eng=True,superadmin=False))
    h={"accept":"application/json, text/event-stream","authorization":"Bearer "+t}
    async def go():
        async with server.assistent_mcp.session_manager.run():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app,raise_app_exceptions=False),
                        base_url="http://127.0.0.1:8000",headers=h) as c:
                async def senden(weg, name, params):
                    r=await c.post(weg,json={"jsonrpc":"2.0","id":13,"method":name,"params":params})
                    if r.status_code==200 and b'"result"' not in r.content:
                        return "rpc_fehler"
                    return r.status_code
                return (await senden("/assistent/","tools/list",{}),
                    await senden("/assistent/","tools/list",{"_meta":{"test":"x"*1048576}}),
                    await senden("/assistent/anderer","events/subscribe",dict(name="nachricht",
                        delivery={"mode":"webhook","url":"https://hooks.example.com/test","secret":"testmarker"})))
    status=asyncio.run(go())
    assert status == (200,200,404)
