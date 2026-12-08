"""#5602 (cerne 08.12.): Findet der Mensch die Karte nicht mehr, stellt `geheimnis_anfordern(neu_zustellen=True)` zur
offenen Anfrage eine neue Karte zu. Das Werkzeug reicht den Parameter nur gesetzt an die cloud-api weiter und gibt
`bestehend` und `neu_zugestellt` zurueck. Echter _fetch_json mit httpx.MockTransport (Fixture aus #3985).
"""
from __future__ import annotations

import json

from test_geheimnis_anfordern_3985 import FUER, ZIEL, _rufen, cloud  # noqa: F401


def test_neu_zustellen_geht_mit(cloud):
    gesehen, antwort = cloud
    antwort["json"].update({"bestehend": True, "neu_zugestellt": True, "karte": "um-2"})
    out = _rufen(neu_zustellen=True)
    [r] = gesehen
    assert json.loads(r.content) == {"zweck": "Release-Anzeige", "art": "github_pat", "ziel": ZIEL, "fuer": FUER,
                                     "neu_zustellen": True}
    assert out["bestehend"] is True and out["neu_zugestellt"] is True and out["karte"] == "um-2"


def test_ohne_neu_zustellen_bleibt_der_rumpf_wie_bisher(cloud):
    gesehen, antwort = cloud
    antwort["status"] = 200
    antwort["json"].update({"bestehend": True})
    out = _rufen(neu_zustellen=False)
    [r] = gesehen
    assert "neu_zustellen" not in json.loads(r.content)
    assert out["bestehend"] is True and "neu_zugestellt" not in out


def test_beschreibung_und_schema_nennen_den_weg():
    import asyncio

    import server
    werkzeug = {t.name: t for t in asyncio.run(server.cloud_mcp.list_tools())}["geheimnis_anfordern"]
    assert "neu_zustellen" in werkzeug.description and "bestehend" in werkzeug.description
    assert "neu_zustellen" in json.dumps(werkzeug.inputSchema)
