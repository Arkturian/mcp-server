"""#5177: Der Deploy am Hub geht selbst zurueck, wenn der neue Stand rot ist.

Am 05.12.2026 lief der Hub zweimal auf einem Stand, dessen oeffentliche Probe rot war (421 fuer jeden MCP-Aufruf
ueber mcp.arkturian.com), bis jemand von Hand zurueckging. Jetzt merkt sich das Deploy-Skript den Stand davor und
faehrt ihn wieder an, wenn Health oder Probe rot sind; der Lauf bleibt rot.

Getestet wird genau der Text aus `.github/workflows/deploy.yml` (Schritt "Deploy to server"), mit bash und
Attrappen fuer git, pip, sudo/systemctl, curl und sleep. Nur `DEPLOY_PATH` zeigt auf ein Testverzeichnis. Die
oeffentliche Probe ist das echte `scripts/oeffentlich_pruefen.sh`, die Attrappe von curl antwortet ihr.
"""
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "deploy.yml"
NEU = "a" * 40
ALT = "b" * 40

ATTRAPPEN = {
    # Phase = Zahl der `git reset`: 1 neuer Stand, 2 Rueckweg.
    "git": r'''#!/bin/bash
echo "git $*" >> "$LOG"
case "$1" in
  rev-parse) [ -n "${VORHER:-}" ] && { echo "$VORHER"; exit 0; }; exit 1 ;;
  reset)
    if [ "$3" = "${VORHER:-}" ]; then
      [ "${GIT_RESET_ROT_ALT:-}" = 1 ] && exit 1
      [ "${ALT_OHNE_CONSTRAINTS:-}" = 1 ] && rm -f constraints.txt
      [ "${ALT_OHNE_PROBE:-}" = 1 ] && rm -f scripts/oeffentlich_pruefen.sh
    fi ;;
esac
exit 0
''',
    "pip": r'''#!/bin/bash
echo "pip $*" >> "$LOG"
phase=$(grep -c '^git reset' "$LOG")
[ "$1" = install ] && [ "$2" = -r ] && case " ${PIP_ROT_PHASEN:-} " in *" $phase "*) exit 1 ;; esac
exit 0
''',
    "sudo": '#!/bin/bash\nexec "$@"\n',
    "systemctl": r'''#!/bin/bash
echo "systemctl $*" >> "$LOG"
[ "$1" = status ] && exit 3
phase=$(grep -c '^git reset' "$LOG")
[ "$1" = restart ] && case " ${RESTART_ROT_PHASEN:-} " in *" $phase "*) exit 1 ;; esac
exit 0
''',
    "curl": r'''#!/bin/bash
phase=$(grep -c '^git reset' "$LOG")
case "$*" in
  *localhost:8004/health*)
    echo "curl health $phase" >> "$LOG"
    case " ${HEALTH_ROT_PHASEN:-} " in *" $phase "*) exit 22 ;; esac
    exit 0 ;;
  *mcp.arkturian.com*)
    echo "curl probe $phase" >> "$LOG"
    case " ${PROBE_ROT_PHASEN:-} " in *" $phase "*) printf 'Invalid Host header\n421'; exit 0 ;; esac
    printf '{"jsonrpc":"2.0","id":1,"result":{}}\n200'; exit 0 ;;
esac
exit 7
''',
    "sleep": "#!/bin/bash\nexit 0\n",
}


def _skript(workflow: Path, pfad: Path) -> str:
    d = yaml.safe_load(workflow.read_text())
    [schritt] = [s for s in d["jobs"]["build-and-deploy"]["steps"] if s.get("name") == "Deploy to server"]
    text = schritt["with"]["script"]
    alt = 'DEPLOY_PATH="/var/www/mcp.arkturian.com"'
    assert text.count(alt) == 1, "genau eine Stelle fuer den Pfad"
    return text.replace(alt, f'DEPLOY_PATH="{pfad}"')


def deploy(tmp_path, workflow=WORKFLOW, **schalter):
    hub = tmp_path / "hub"
    (hub / ".git").mkdir(parents=True)
    (hub / ".venv" / "bin").mkdir(parents=True)
    (hub / ".venv" / "bin" / "activate").write_text(":\n")
    (hub / "scripts").mkdir()
    shutil.copy2(ROOT / "scripts" / "oeffentlich_pruefen.sh", hub / "scripts" / "oeffentlich_pruefen.sh")
    (hub / "constraints.txt").write_text("mcp==1.27.1\n")
    (hub / "requirements.txt").write_text("mcp\n")
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    for name, inhalt in ATTRAPPEN.items():
        (bin_ / name).write_text(inhalt)
        (bin_ / name).chmod(0o755)
    log = tmp_path / "log"
    log.write_text("")
    env = {"PATH": f"{bin_}:/usr/bin:/bin", "HOME": str(tmp_path), "LOG": str(log), "MCP_DEPLOY_SHA": NEU,
           "VORHER": ALT, **{k: str(v) for k, v in schalter.items()}}
    r = subprocess.run(["bash", "-c", _skript(workflow, hub)], cwd=tmp_path, env=env, capture_output=True,
                       text=True, timeout=60)
    zeilen = log.read_text().splitlines()
    return r, zeilen


def _resets(zeilen):
    return [z.split()[-1] for z in zeilen if z.startswith("git reset")]


def _installs(zeilen):
    return [z for z in zeilen if z.startswith("pip install -r")]


def test_gruen_kein_rueckweg(tmp_path):
    r, z = deploy(tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert _resets(z) == [NEU] and z.count("systemctl restart mcp-server") == 1
    assert _installs(z) == ["pip install -r requirements.txt -c constraints.txt --quiet"]
    assert "curl probe 1" in z


def test_probe_rot_faehrt_den_rueckweg_und_bleibt_rot(tmp_path):
    r, z = deploy(tmp_path, PROBE_ROT_PHASEN="1")
    assert r.returncode == 1, r.stdout + r.stderr
    assert _resets(z) == [NEU, ALT]
    assert len(_installs(z)) == 2 and z.count("systemctl restart mcp-server") == 2
    assert "curl probe 2" in z, "nach dem Rueckweg noch einmal geprueft"
    assert f"Hub laeuft wieder auf {ALT}" in r.stdout


def test_health_rot_faehrt_den_rueckweg(tmp_path):
    r, z = deploy(tmp_path, HEALTH_ROT_PHASEN="1")
    assert r.returncode == 1 and _resets(z) == [NEU, ALT]
    assert z.count("curl health 1") == 10 and "curl probe 1" not in z, "ohne Health keine Probe"
    assert f"Hub laeuft wieder auf {ALT}" in r.stdout


def test_rueckweg_selbst_rot_endet_laut(tmp_path):
    r, z = deploy(tmp_path, PROBE_ROT_PHASEN="1 2")
    assert r.returncode == 2 and _resets(z) == [NEU, ALT]
    assert "RUECKWEG ROT" in r.stdout


def test_installation_im_rueckweg_scheitert_laut(tmp_path):
    r, z = deploy(tmp_path, PROBE_ROT_PHASEN="1", PIP_ROT_PHASEN="2")
    assert r.returncode == 2 and "RUECKWEG ROT" in r.stdout
    assert z.count("systemctl restart mcp-server") == 1, "kein Neustart mit halber Installation"


def test_installation_des_neuen_stands_scheitert_faehrt_zurueck(tmp_path):
    """Cloud-worker2 S1 zu #5177: sonst laege der neue Stand mit halben Abhaengigkeiten auf der Platte."""
    r, z = deploy(tmp_path, PIP_ROT_PHASEN="1")
    assert r.returncode == 1, r.stdout + r.stderr
    assert _resets(z) == [NEU, ALT] and len(_installs(z)) == 2
    assert z.count("systemctl restart mcp-server") == 1, "nur der Neustart auf den vorigen Stand"
    assert f"Installation von {NEU} gescheitert" in r.stdout and f"Hub laeuft wieder auf {ALT}" in r.stdout


def test_neustart_des_neuen_stands_scheitert_faehrt_zurueck(tmp_path):
    r, z = deploy(tmp_path, RESTART_ROT_PHASEN="1")
    assert r.returncode == 1 and _resets(z) == [NEU, ALT]
    assert f"Neustart auf {NEU} gescheitert" in r.stdout and f"Hub laeuft wieder auf {ALT}" in r.stdout


@pytest.mark.parametrize("schalter,text", [({"GIT_RESET_ROT_ALT": 1}, "git reset auf"),
                                           ({"RESTART_ROT_PHASEN": "2"}, "Neustart auf")])
def test_schritt_im_rueckweg_scheitert_laut(tmp_path, schalter, text):
    """Cloud-worker2 H1 zu #5177: ein Fehler im Rueckweg endet mit 2, nie mit 1 (das hiesse "Hub laeuft wieder")."""
    r, z = deploy(tmp_path, PROBE_ROT_PHASEN="1", **schalter)
    assert r.returncode == 2 and "RUECKWEG ROT" in r.stdout and text in r.stdout


def test_alter_stand_ohne_constraints_installiert_ohne_c(tmp_path):
    r, z = deploy(tmp_path, PROBE_ROT_PHASEN="1", ALT_OHNE_CONSTRAINTS=1)
    assert r.returncode == 1
    assert _installs(z) == ["pip install -r requirements.txt -c constraints.txt --quiet",
                            "pip install -r requirements.txt --quiet"]


def test_alter_stand_ohne_probe_prueft_nur_health(tmp_path):
    r, z = deploy(tmp_path, PROBE_ROT_PHASEN="1", ALT_OHNE_PROBE=1)
    assert r.returncode == 1 and "curl probe 2" not in z and "curl health 2" in z
    assert "ohne scripts/oeffentlich_pruefen.sh" in r.stdout and f"Hub laeuft wieder auf {ALT}" in r.stdout


def test_erster_deploy_ohne_vorher_bleibt_rot_ohne_rueckweg(tmp_path):
    r, z = deploy(tmp_path, PROBE_ROT_PHASEN="1", VORHER="")
    assert r.returncode == 1 and _resets(z) == [NEU]
    assert "kein frueherer Stand" in r.stdout


@pytest.mark.parametrize("sha", ["a" * 39, "g" * 40, "A" * 40])
def test_ungueltige_kennung_deployt_nichts(tmp_path, monkeypatch, sha):
    """Die Pruefung der Kennung bleibt vor jedem reset (unveraendert)."""
    r, z = deploy(tmp_path, MCP_DEPLOY_SHA=sha)
    assert r.returncode != 0 and _resets(z) == [] and _installs(z) == []
