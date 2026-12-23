"""Ruční kóty: hodnoty, zánik po změně modelu, export."""
import io
import math
from pathlib import Path
import ezdxf
import pytest
from vykres import export
from vykres.app import app
from vykres.geometry import load, orient
from vykres.sheet import Drawing

D = Path(__file__).parent / "modely"


@pytest.fixture(scope="module")
def dr():
    return Drawing(orient(load(D / "deska.stl")))


def kota(typ, p, q=None, **k):
    d = dict(id=f"vlastni:{typ}", type=typ, view="top", p=p, up="+Z", rot=0, **k)
    return d | ({"q": q} if q else {})


def hodnoty(sh):
    return {i["id"]: i["text"] for i in sh.items if i["id"].startswith("vlastni:")}


VSE = [kota("h", [10, 10], [40, 25]), kota("v", [70, 40], [40, 25]), kota("a", [10, 10], [70, 40]),
       kota("d", [10, 10], r=3.1), kota("note", [33, 20])]


def test_hodnoty_a_dxf(dr):
    sh = dr.build({"custom": VSE, "ov": {"vlastni:note": {"text": "Začistit"}}})
    assert hodnoty(sh) == {"vlastni:h": "30", "vlastni:v": "15", "vlastni:a": "67,08",
                           "vlastni:d": "Ø6,2", "vlastni:note": "Začistit"}
    assert not any("Vlastní" in w for w in sh.warnings)
    doc = ezdxf.read(io.StringIO(export.dxf(sh).decode()))
    assert not doc.audit().errors
    m = [d.get_measurement() / sh.scale for d in doc.modelspace().query("DIMENSION")]
    assert any(abs(x - math.hypot(60, 30)) < .02 for x in m)
    assert export.pdf(sh)[:4] == b"%PDF"


def test_kota_mimo_geometrii_se_nenakresli(dr):
    """Po úpravě modelu nesmí zůstat kóta, která na nic neukazuje."""
    sh = dr.build({"custom": [kota("h", [10, 10], [41.5, 25]), kota("d", [10, 10], r=9.9)]})
    assert hodnoty(sh) == {}
    assert any("nejdou nakreslit: 2" in w for w in sh.warnings)
    assert hodnoty(dr.build({"custom": [kota("h", [10, 10], [40, 25]) | {"rot": 90}]})) == {}


def test_presunuti_a_skryti(dr):
    c = [kota("a", [10, 10], [70, 40])]
    assert export.svg(dr.build({"custom": c})) != export.svg(dr.build({"custom": c, "ov": {"vlastni:a": {"dy": 9}}}))
    assert "67,08" not in export.svg(dr.build({"custom": c, "ov": {"vlastni:a": {"hide": True}}}))


def test_api_odmitne_neplatna_data():
    c = app.test_client()
    m = c.post("/api/model", data={"file": ((D / "deska.stl").open("rb"), "deska.stl")}).get_json()
    ok = c.post("/api/draw", json={"id": m["id"], "opt": {"custom": VSE}})
    assert ok.status_code == 200 and ok.get_json()["views"][0]["snaps"]
    for bad in ({"id": "x"}, kota("h", [1, 2]), kota("d", [1, "a"], r=1), kota("d", [1, 2], r="nan")):
        assert c.post("/api/draw", json={"id": m["id"], "opt": {"custom": [bad]}}).status_code == 400
