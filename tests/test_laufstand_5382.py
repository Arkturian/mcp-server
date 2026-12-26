"""#5382: `GET /` nennt den Commit des laufenden Prozesses, daran erkennt der Deploy einen gelungenen Start. Der Workflow
kommt ohne Docker-Action und ohne Secrets aus. Den Rueckweg bei roter oeffentlicher Probe (#5177) testet agentos-betrieb,
tests/test_python_release_5382.py: Dort steht das Programm, das ihn faehrt."""
import hashlib
import os
import sys
from pathlib import Path

import pytest
import yaml
from starlette.testclient import TestClient

WURZEL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WURZEL))
for _k in ("ARKTURIAN_API_KEY", "ONEAL_STORAGE_API_KEY", "JWT_PUBLIC_KEY", "COMM_API_KEY"):
    os.environ.setdefault(_k, "test-only")
A = "a" * 40


@pytest.mark.parametrize("inhalt, soll", [
    (A + "\n", A), ("", None), ("main\n", None), (A[:12], None), (A.upper(), None), ("ä" * 40, None), (None, None)])
def test_commit_nur_wenn_gueltig(tmp_path, inhalt, soll):
    import laufstand
    if inhalt is not None:
        (tmp_path / ".deployed-commit").write_text(inhalt, encoding="utf-8")
    assert laufstand.lies_commit(tmp_path) == soll


@pytest.mark.parametrize("commit", [A, None])
def test_wurzel_nennt_den_commit_ohne_ausweis(monkeypatch, commit):
    """Anonym wie der Deploy, ohne `with`: kein Start der Server. Ohne Datei `null`, kein Fehler (Kundeninstanzen)."""
    import laufstand
    import server
    monkeypatch.setattr(laufstand, "COMMIT", commit)
    antwort = TestClient(server.app).get("/")
    assert antwort.status_code == 200
    d = antwort.json()
    assert d["commit"] == commit and d["name"] == "arkturian-mcp" and isinstance(d["servers"], list)
    assert set(d) == {"name", "version", "commit", "nachweis", "servers"}      # nichts Internes dazu (#2893)


def test_workflow_ohne_docker_secrets_und_fremden_zweig():
    text = (WURZEL / ".github/workflows/deploy.yml").read_text(encoding="utf-8")
    w = yaml.safe_load(text)
    ausloeser = w[True]                                            # YAML 1.1 liest `on` als true
    assert ausloeser["push"]["branches"] == ["main"] and ausloeser["push"]["paths-ignore"] == ["**.md", "docs/**"]
    assert set(ausloeser) == {"push", "workflow_dispatch"}         # kein pull_request (#7443)
    assert "secrets" not in text and w["permissions"] == {"contents": "read"}
    genutzt = [s["uses"] for j in w["jobs"].values() for s in j["steps"] if "uses" in s]
    assert genutzt == ["actions/checkout@v4"]
    d = w["jobs"]["deploy"]
    assert d["needs"] == "build"
    assert [s["run"] for s in d["steps"]] == [
        'sudo -n /usr/local/sbin/agentos-deploy-hub mcp-server "$GITHUB_SHA"']


def test_install_ist_die_freigegebene_zeile():
    """root fuehrt nur diese Fassung aus (INSTALL_SHA256 in agentos-betrieb, in jedem Repo bytegleich)."""
    assert hashlib.sha256((WURZEL / "deploy/install.sh").read_bytes()).hexdigest() == (
        "6e2e26a7bdd2ec91d4ec72189705fa56aa26ff8d4873d9ac0bb040e206bf16e5")


def test_eine_liste_der_fassungen():
    """Hub (requirements.lock), CI und Kundenlauf (constraints.txt) installieren dieselben Fassungen, jede Anforderung ist fest."""
    lock = WURZEL / "requirements.lock"
    assert os.readlink(lock) == "constraints.txt" and lock.read_bytes() == (WURZEL / "constraints.txt").read_bytes()

    def name(z):
        for t in "[=><":
            z = z.split(t)[0]
        return z.strip().lower().replace("_", "-")
    fest = {name(z) for z in lock.read_text(encoding="utf-8").splitlines() if "==" in z and z[0] != "#"}
    soll = {name(z) for z in (WURZEL / "requirements.txt").read_text(encoding="utf-8").splitlines() if z.strip() and z[0] != "#"}
    assert soll <= fest, soll - fest
