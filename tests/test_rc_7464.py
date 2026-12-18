"""Vertrag am selben ASGI-Eingang wie #7463, nur Testdaten."""
import pytest
from test_discover_ohne_token_7463 import ruf, _disc, WEITER

@pytest.mark.parametrize('i', [0, -1, '', 'grün-一'])
def test_reply(ruf,i):
    q = _disc(i)
    q['params'] = {'_meta': {'client': 'test'}}
    q['extra'] = 'nicht spiegeln'
    r = ruf(q)
    assert r.status_code == 200 and WEITER == []
    assert r.json() == {'jsonrpc':'2.0','id':i,'error':{'code':-32601,'message':'Method not found'}}

@pytest.mark.parametrize('i', [False,None,1.25, []])
def test_id_typ(ruf,i):
    r = ruf(_disc(i))
    assert r.status_code == 403 and WEITER == []

@pytest.mark.parametrize('p', ['/cloud/sonst/', '/CLOUD/'])
def test_wirklicher_endpunkt(ruf,p):
    r = ruf(_disc(),pfad=p)
    assert WEITER == []
    assert r.status_code == 403
