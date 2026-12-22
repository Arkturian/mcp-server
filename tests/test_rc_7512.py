"""Vertragsproben mit dem vorhandenen lokalen Test-Pruefer, ohne Netz.

Proben von ReviewCodex (37799). Angepasst von Cloud-worker2 (`# angepasst`): Nach der Trennung der Clients (37787) nimmt
/assistent/ nur einen Client aus MCP_ASSISTENT_AUD an; die Proben laufen deshalb mit diesem Client statt mit dem
ChatGPT-Connector von /cloud/. Dazu zwei Proben fuer den ChatGPT-Connector selbst.
"""
import os
for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):   # angepasst: Importreihenfolge
    os.environ.setdefault(_k, "test-only")
import pytest
import auth
import server
import test_agentos_jwt_3161 as v
from test_agentos_jwt_3161 import gw
from test_assistent_7512 import CALL

DOT = "dot-client-7512"


@pytest.fixture
def dot(monkeypatch, gw):                                       # angepasst: eigener Client fuer /assistent/
    monkeypatch.setattr(auth, "_ASSISTENT_AUD", [DOT])
    async def zugang(token):
        return DOT
    monkeypatch.setattr(auth, "_zugang", zugang)
    gw.neu()
    return gw

@pytest.mark.parametrize('scope, erwartet',[
    ('mcp:assistent',200), ('openid mcp:assistent',200),
    ('mcp:*',403), ('mcp:cloud',403), ('mcp:assistent:*',403),
    ('mcp:assistent:nachrichten_lesen',403), ('openid',403)])
def test_scope_ueber_pruefer(monkeypatch,dot,scope,erwartet):  # angepasst
    monkeypatch.setattr(v,'CALL',CALL)
    status=dot.ruf(v._token(v._connector(aud=DOT,scope=scope,eng=True,superadmin=False)), '/assistent/').status_code  # angepasst
    assert status==erwartet

def test_zielgruppe_ohne_eintrag(monkeypatch,dot):  # angepasst
    monkeypatch.setattr(v,'CALL',CALL)
    status=dot.ruf(v._token(v._connector(aud='neuer-client',scope='mcp:assistent',eng=True,superadmin=False)), '/assistent/').status_code
    assert status==401

def test_menschen_kopf(monkeypatch,dot):  # angepasst
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route
    erwartet = v._token(v._connector(aud=DOT,scope='mcp:assistent',eng=True,superadmin=False))  # angepasst
    async def ausgabe(request):
        return JSONResponse({'gleich':server._caller_auth_headers()=={'Authorization':'Bearer '+erwartet}})
    app = Starlette(routes=[Route('/assistent/',ausgabe,methods=['POST'])])
    app.add_middleware(auth.JWTAuthMiddleware)
    monkeypatch.setattr(v,'CALL',CALL)
    monkeypatch.setattr(v,'_app',lambda:app)
    assert dot.ruf(erwartet,'/assistent/').json()=={'gleich':True}


@pytest.mark.parametrize("pfad,erwartet", [("/assistent/", 403), ("/cloud/", 200)])
def test_chatgpt_connector_bleibt_bei_cloud(monkeypatch, dot, pfad, erwartet):   # neu: Trennung von /cloud/
    monkeypatch.setattr(v, 'CALL', CALL)
    t = v._token(v._connector(scope='mcp:assistent mcp:cloud', superadmin=False))
    assert dot.ruf(t, pfad).status_code == erwartet


def test_dot_client_nicht_an_cloud(monkeypatch, dot):                              # neu
    monkeypatch.setattr(v, 'CALL', CALL)
    t = v._token(v._connector(aud=DOT, scope='mcp:assistent mcp:cloud', superadmin=True))
    assert dot.ruf(t, '/cloud/').status_code == 403
