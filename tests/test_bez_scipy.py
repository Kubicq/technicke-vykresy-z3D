"""Webová verze nemá SciPy, rtree ani Embree. Výkres bez nich musí vyjít stejně."""
import json
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
from vykres.geometry import _components

ROOT = Path(__file__).parent.parent
KOD = """
import sys, json
for m in sys.argv[2].split(","):
    sys.modules[m] = None
from vykres import api
r = []
for p in ("deska.stl", "priruba.stl"):
    d = api.draw({"id": api.add(sys.argv[1] + "/" + p, "x")["id"], "opt": {}})
    r.append([[i["text"] for i in d["items"]], d["sheet"], d["scale"], d["warnings"]])
print(json.dumps(r))
"""


def test_stejny_vykres_bez_knihoven():
    run = lambda bez: subprocess.Popen(
        [sys.executable, "-c", KOD, str(ROOT / "tests/modely"), bez], cwd=ROOT, stdout=subprocess.PIPE,
        env={**os.environ, "VYKRES_PISMO": "barlow"})
    a, b = run("nic"), run("scipy,rtree,embreex,manifold3d,OCP,build123d")
    a, b = json.loads(a.communicate()[0]), json.loads(b.communicate()[0])
    assert a == b and len(a[0][0]) > 8


def test_souvisle_casti():
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    rng = np.random.default_rng(2)
    for m in (0, 50, 300, 900):
        e = rng.integers(0, 500, (m, 2))
        n, lab = connected_components(coo_matrix((np.ones(m), (e[:, 0], e[:, 1])), shape=(500, 500)), directed=False)
        k, mine = _components(500, e)
        assert n == k and (lab == mine).all()
