"""#5168: Die Host-Pruefung von mcp >= 1.24 und die Probe am oeffentlichen Namen.

05.12.2026: mcp-server mit mcp 1.27.1 am Hub, Health 200, `mcp-werkzeuge-zaehlen` gruen, aber jeder MCP-Aufruf
ueber mcp.arkturian.com bekam 421 "Invalid Host header": am Hub fehlte MCP_ALLOWED_HOSTS, nginx reicht
`Host $host` durch. Health und Zaehlung fragen localhost und sahen das nicht.

- `scripts/oeffentlich_pruefen.sh` (Pruefung von Hand; der Deploy macht dieselbe selbst, MCP_PROBE, #5382) muss eine solche Antwort rot melden.
  Die Tests laufen gegen einen lokalen Stellvertreter, der wie das Gateway antwortet.
- Die ASGI-Tests halten am echten Wrapper (`server.FastMCP`) fest, was die Bibliothek tut: ohne Variable 421 fuer
  den oeffentlichen Host, mit Variable durch, fremder Origin 403.
"""
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SKRIPT = ROOT / "scripts" / "oeffentlich_pruefen.sh"
sys.path.insert(0, str(ROOT))
for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")

PING = {"jsonrpc": "2.0", "id": 1, "method": "ping"}


class _Stellvertreter:
    """Lokaler HTTP-Server, der jede Anfrage mit (code, rumpf) beantwortet und sie festhaelt."""

    def __init__(self, code, rumpf):
        self.anfragen = []
        aussen = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                laenge = int(self.headers.get("Content-Length") or 0)
                aussen.anfragen.append({"pfad": self.path, "kopf": dict(self.headers),
                                        "rumpf": self.rfile.read(laenge).decode()})
                daten = rumpf.encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(daten)))
                self.end_headers()
                self.wfile.write(daten)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/cloud/"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def schliessen(self):
        self.server.shutdown()
        self.server.server_close()


def _pruefen(url):
    return subprocess.run(["bash", str(SKRIPT), url], capture_output=True, text=True, timeout=30)


@pytest.fixture
def stellvertreter():
    offen = []

    def bauen(code, rumpf):
        s = _Stellvertreter(code, rumpf)
        offen.append(s)
        return s

    yield bauen
    for s in offen:
        s.schliessen()


def test_421_invalid_host_ist_rot(stellvertreter):
    s = stellvertreter(421, "Invalid Host header")
    r = _pruefen(s.url)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "abgewiesen" in r.stderr and "MCP_ALLOWED_HOSTS" in r.stderr


def test_403_invalid_origin_ist_rot(stellvertreter):
    s = stellvertreter(403, "Invalid Origin header")
    r = _pruefen(s.url)
    assert r.returncode == 1 and "abgewiesen" in r.stderr, r.stdout + r.stderr


def test_200_ist_gruen_und_anfrage_ist_anonymer_ping(stellvertreter):
    s = stellvertreter(200, json.dumps({"jsonrpc": "2.0", "id": 1, "result": {}}))
    r = _pruefen(s.url)
    assert r.returncode == 0, r.stdout + r.stderr
    assert len(s.anfragen) == 1                                   # kein Wiederholen
    a = s.anfragen[0]
    assert a["pfad"] == "/cloud/" and json.loads(a["rumpf"]) == PING
    assert not any(k.lower() == "authorization" for k in a["kopf"])   # ohne Zugangsdaten


def test_401_verdeckt_nichts_und_ist_rot(stellvertreter):
    """Ein 401 koennte eine Host-Pruefung hinter der Anmeldung verdecken: nur 2xx zaehlt."""
    s = stellvertreter(401, '{"detail":"Not authenticated"}')
    r = _pruefen(s.url)
    assert r.returncode == 1 and "401" in r.stderr, r.stdout + r.stderr


def test_nicht_erreichbar_ist_rot(stellvertreter):
    s = stellvertreter(200, "{}")
    url = s.url
    s.schliessen()
    r = _pruefen(url)
    assert r.returncode == 1 and "nicht erreichbar" in r.stderr, r.stdout + r.stderr


# --------------------------------------------------------------------------- #
# Was die Bibliothek am echten Wrapper tut (Fassung aus constraints.txt)
# --------------------------------------------------------------------------- #

def _antwort(monkeypatch, erlaubt, kopf):
    pytest.importorskip("mcp.server.transport_security")
    from starlette.testclient import TestClient

    import server
    if erlaubt is None:
        monkeypatch.delenv("MCP_ALLOWED_HOSTS", raising=False)
    else:
        monkeypatch.setenv("MCP_ALLOWED_HOSTS", erlaubt)
    m = server.FastMCP(name="probe", streamable_http_path="/", stateless_http=True)
    with TestClient(m.streamable_http_app(), base_url="http://127.0.0.1:8004") as c:
        return c.post("/", json=PING, headers={"Accept": "application/json, text/event-stream", **kopf})


def _schutz_von_selbst():
    """mcp >= 1.24 schaltet den Schutz fuer einen Server auf 127.0.0.1 selbst ein."""
    from importlib.metadata import version
    teile = tuple(int(x) for x in version("mcp").split(".")[:2])
    return teile >= (1, 24)


def test_ohne_variable_oeffentlicher_host_421(monkeypatch):
    if not _schutz_von_selbst():
        pytest.skip("mcp < 1.24 schaltet den Schutz nicht selbst ein")
    r = _antwort(monkeypatch, None, {"Host": "mcp.arkturian.com"})
    assert r.status_code == 421 and "Invalid Host header" in r.text


def test_mit_variable_oeffentlicher_host_durch(monkeypatch):
    r = _antwort(monkeypatch, "mcp.arkturian.com", {"Host": "mcp.arkturian.com"})
    assert r.status_code == 200, (r.status_code, r.text[:200])


def test_mit_variable_fremder_origin_403(monkeypatch):
    r = _antwort(monkeypatch, "mcp.arkturian.com",
                 {"Host": "mcp.arkturian.com", "Origin": "https://fremd.example"})
    assert r.status_code == 403 and "Invalid Origin header" in r.text
