"""Verze pro prohlížeč (bez Embree, s písmem Barlow) musí dát stejný výkres jako místní."""
from pathlib import Path
import numpy as np
import pytest
from vykres import rays
from vykres.geometry import load, orient
from vykres.sheet import Drawing

D = Path(__file__).parent / "modely"


@pytest.mark.parametrize("dil", ["deska", "priruba"])
def test_shoda_s_embree(dil, monkeypatch):
    pytest.importorskip("embreex")
    m = orient(load(D / f"{dil}.stl"))
    a = Drawing(m).build()
    monkeypatch.setattr(rays, "EMBREE", None)
    b = Drawing(m).build()
    assert [i["text"] for i in a.items] == [i["text"] for i in b.items]
    assert a.info == b.info and len(a.prims) == len(b.prims)


def test_prvni_zasah(monkeypatch):
    monkeypatch.setattr(rays, "EMBREE", None)
    m = orient(load(D / "deska.stl")).mesh
    r = rays.Rays(m)
    P = np.array([[5, 25, -1], [40, 25, -1], [5, 25, 4], [5, 25, 9], [200, 0, 0]], float)
    assert (r.first(P, np.array([0, 0, 1.0])) >= 0).tolist() == [True, False, True, False, False]
    assert r.distance(P[0], [0, 0, 1]) == pytest.approx(1)
    Q = np.vstack([m.bounds[0] + np.random.default_rng(1).random((300, 3)) * m.extents])
    assert [r.inside(q) for q in Q] == m.contains(Q).tolist()
