"""Kontrola proti známým rozměrům. Spuštění: python -m pytest tests"""
import io
import json
from pathlib import Path
import ezdxf
import numpy as np
import pytest
import trimesh
from vykres import export
from vykres.app import app
from vykres.geometry import load, orient
from vykres.sheet import Drawing

D = Path(__file__).parent / "modely"


@pytest.fixture(scope="module", params=["step", "stl"])
def ext(request):
    return request.param


def texts(sh, vis=True):
    return {i["text"] for i in sh.items if not (vis and i["hide"])}


def test_deska(ext):
    t = texts(Drawing(orient(load(D / f"deska.{ext}"))).build())
    assert {"80", "50", "8", "60", "30", "10", "4× R6", "drážka 8 × 24", "4× Ø3,4 skrz\nzahl. Ø6,2 hl. 3,2"} <= t


def test_priruba(ext):
    t = texts(Drawing(orient(load(D / f"priruba.{ext}"))).build())
    assert {"Ø60", "25", "6", "Ø30", "Ø16 skrz", "roztečná Ø45", "6× Ø4,4 skrz\nkuž. zahl. Ø8,8 × 82°"} <= t


def test_rozmery_nezavisi_na_orientaci():
    raw = load(D / "deska.stl")
    for up in ("+X", "-Y", "-Z"):
        t = texts(Drawing(orient(raw, up)).build(), vis=False)
        assert {"80", "50", "8"} <= t and any("4× Ø3,4 skrz" in x for x in t), up


def test_viditelnost_krychle_s_kapsou():
    a = trimesh.creation.box((40, 30, 20))
    dr = Drawing(orient(type(load(D / "deska.stl"))(a, "mesh")))
    v = dr.views["front"]
    assert len(v.vis) == 4 and len(v.hid) == 0
    assert dr.auto_section() is None


def test_dxf_a_pdf_jsou_v_meritku():
    sh = Drawing(orient(load(D / "deska.stl"))).build({"scale": 0.5, "sheet": "A4"})
    doc = ezdxf.read(io.StringIO(export.dxf(sh).decode()))
    assert not doc.audit().errors
    dims = doc.modelspace().query("DIMENSION")
    assert any(abs(d.get_measurement() * 2 - 80) < .02 for d in dims)
    r = sorted({round(c.dxf.radius * 2, 2) for c in doc.modelspace().query('CIRCLE[layer=="OBRYS"]')})
    assert r == [1.7, 3.1]
    assert export.pdf(sh)[:4] == b"%PDF"


def test_razitko_bez_nastaveni_tisku():
    sh = Drawing(orient(load(D / "deska.stl"))).build({"meta": {"tol": "±0,1 mm"}})
    t = export.svg(sh)
    assert "±0,1 mm" in t and not any(x in t for x in ("Vrstva", "výplň", "Podpěry", "Hmotnost"))


def test_tolerance_podle_materialu():
    dr = Drawing(orient(load(D / "deska.stl")))
    for mat, tol in (("PLA", "±0,2 mm"), ("Hliník", "ISO 2768-m"), ("Překližka", "±0,5 mm")):
        t = export.svg(dr.build({"meta": {"material": mat}}))
        assert mat in t and tol in t
    t = export.svg(dr.build({"meta": {"material": "Ocel", "tol": "±0,05 mm"}}))
    assert "±0,05 mm" in t and "ISO 2768" not in t


def test_skryti_a_prepis_koty():
    dr = Drawing(orient(load(D / "deska.stl")))
    i = next(i for i in dr.build().items if i["text"] == "80")["id"]
    sh = dr.build({"ov": {i: {"text": "80 ±0,1"}}})
    assert "80 ±0,1" in texts(sh)
    assert "80" not in texts(dr.build({"ov": {i: {"hide": True}}}))


def test_api():
    c = app.test_client()
    assert c.post("/api/model", data={"file": (io.BytesIO(b"x"), "a.txt")}).status_code == 400
    assert c.post("/api/model", data={"file": (io.BytesIO(b"nic"), "a.stl")}).status_code == 400
    m = c.post("/api/model", data={"file": ((D / "deska.stl").open("rb"), "deska.stl")}).get_json()
    r = c.post("/api/draw", json={"id": m["id"], "opt": {"meta": {"title": "<b>&"}}}).get_json()
    assert "<b>" not in r["svg"] and r["svg"].startswith("<svg")
    assert c.post("/api/draw", json={"id": m["id"], "opt": {"scale": 50}}).status_code == 400
    assert c.get("/", headers={"Host": "zly.example"}).status_code == 400
    assert c.post("/api/export/pdf", json={"id": m["id"]}).data[:4] == b"%PDF"


def test_kotuje_navrhove_rozmery():
    """L profil s jazýčkem: tloušťky a šířky se měří mezi protilehlými plochami."""
    from vykres.geometry import Raw
    b = lambda x0, x1, z0, z1, y0=0, y1=30: trimesh.creation.box(bounds=[(x0, y0, z0), (x1, y1, z1)])
    m = trimesh.boolean.union([b(3, 9, 3, 40), b(3, 50, 3, 9), b(12, 32, 0, 3.01, 10, 16)])
    sh = Drawing(orient(Raw(m, "mesh"))).build()
    json.dumps([sh.items, sh.info, sh.warnings])          # musí projít do webového rozhraní
    t = texts(sh)
    assert {"47", "40", "30", "6", "20", "9", "3"} <= t
