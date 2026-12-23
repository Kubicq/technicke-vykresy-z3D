"""Promítání modelu: viditelné a skryté hrany, řezy, skutečné oblouky."""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass, field
import numpy as np
from shapely import set_precision
from shapely.geometry import LineString, MultiLineString, Polygon
from shapely.ops import polygonize, unary_union
import trimesh
from .geometry import Model
from .rays import Rays

# u = doprava na papíře, v = nahoru, w = k pozorovateli (promítání v 1. kvadrantu, ISO E)
FRAMES = {
    "front": ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
    "top": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "side": ((0, -1, 0), (0, 0, 1), (-1, 0, 0)),
}


def frame(name):
    if name == "iso":
        w = np.array([-1, -1, 1]) / np.sqrt(3)
        u = np.array([1, -1, 0]) / np.sqrt(2)
        return np.array([u, np.cross(w, u), w])
    return np.array(FRAMES[name], float)


@dataclass
class View:
    name: str
    F: np.ndarray
    vis: np.ndarray                       # (n,4) úsečky v mm modelu
    hid: np.ndarray
    arcs: list = field(default_factory=list)      # (cx,cy,r,a0,a1,visible)
    cut: list = field(default_factory=list)       # polygony řezu
    cut_lines: np.ndarray = None
    cut_arcs: list = field(default_factory=list)
    bounds: tuple = (0, 0, 0, 0)

    @property
    def w(self): return self.bounds[2] - self.bounds[0]
    @property
    def h(self): return self.bounds[3] - self.bounds[1]


class Projector:
    def __init__(self, model: Model):
        self.m = model
        self.ray = Rays(model.mesh)
        self.diag = float(np.linalg.norm(model.size))

    def _hit(self, P, w, tmax):
        """True tam, kde je bod zakrytý (paprsek k pozorovateli narazí na plochu)."""
        out = np.zeros(len(P), bool)
        if not len(P):
            return out
        tri = self.ray.first(P, w)
        h = tri >= 0
        if tmax is None:
            return h
        n = self.m.mesh.face_normals[tri[h]]
        o = self.m.mesh.triangles[tri[h], 0]
        den = n @ w
        t = ((o - P[h]) * n).sum(1) / np.where(np.abs(den) < 1e-9, 1e-9, den)
        out[h] = t < tmax[h]
        return out

    def project(self, name, cut=None) -> View:
        """cut = (osa, poloha): řez rovinou, materiál blíž k pozorovateli se odebere."""
        m, F = self.m, frame(name)
        w = F[2]
        d1, d2 = m.e_n1 @ w, m.e_n2 @ w
        sel = m.e_sharp | ((d1 > 1e-4) != (d2 > 1e-4))
        E, n1, n2 = m.e_pts[sel], m.e_n1[sel], m.e_n2[sel]
        plane = None
        if cut is not None:
            plane = float(cut[1] * w[cut[0]])            # vzdálenost roviny ve směru w
            z = E @ w
            keep = z.min(1) < plane - 1e-4
            E, n1, n2, z = E[keep].copy(), n1[keep], n2[keep], z[keep]
            for a, b in ((0, 1), (1, 0)):
                o = z[:, a] > plane
                t = ((plane - z[o, b]) / (z[o, a] - z[o, b]))[:, None]
                E[o, a] = E[o, b] + t * (E[o, a] - E[o, b])
        L2 = np.linalg.norm((E[:, 1] - E[:, 0]) @ F[:2].T, axis=1)
        k = L2 > 1e-3
        E, n1, n2, L2 = E[k], n1[k], n2[k], L2[k]
        eps = max(2e-4 * self.diag, 0.004)
        off = n1 + n2
        off = off / np.maximum(np.linalg.norm(off, axis=1), 1e-9)[:, None]
        base = E + eps * off[:, None, :] + 0.3 * eps * w     # menší než off, jinak bod padne do materiálu

        def hidden(i, t):
            P = base[i, 0] + t[:, None] * (base[i, 1] - base[i, 0])
            return self._hit(P, w, None if plane is None else plane - P @ w)

        N = np.clip(np.ceil(L2 / (self.diag / 200)), 3, 160).astype(int)
        idx = np.repeat(np.arange(len(E)), N)
        pos = np.arange(len(idx)) - np.repeat(np.cumsum(N) - N, N)
        t = (pos + 0.5) / N[idx]
        H = hidden(idx, t)
        ch = np.nonzero((idx[1:] == idx[:-1]) & (H[1:] != H[:-1]))[0]
        lo, hi, hl = t[ch].copy(), t[ch + 1].copy(), H[ch]
        for _ in range(9):
            mid = (lo + hi) / 2
            s = hidden(idx[ch], mid) == hl
            lo, hi = np.where(s, mid, lo), np.where(s, hi, mid)
        brk = defaultdict(list)
        for e, tt in zip(idx[ch], (lo + hi) / 2):
            brk[e].append(tt)
        start = np.cumsum(N) - N
        P2 = E @ F[:2].T
        vis, hid = [], []
        for e in range(len(E)):
            ts = [0.0] + brk.get(e, []) + [1.0]
            h = bool(H[start[e]])
            a, d = P2[e, 0], P2[e, 1] - P2[e, 0]
            for t0, t1 in zip(ts[:-1], ts[1:]):
                if len(ts) > 2 and (t1 - t0) * L2[e] < 1.5e-3 * self.diag:     # numerické drobky
                    h = not h
                    continue
                (hid if h else vis).append((*(a + t0 * d), *(a + t1 * d)))
                h = not h
        vis, hid = np.array(vis).reshape(-1, 4), np.array(hid).reshape(-1, 4)

        view = View(name, F, vis, hid)
        c = m.mesh.vertices @ F[:2].T
        view.bounds = (*c.min(0), *c.max(0))
        if cut is not None:
            self._section(view, cut)
        circ = self._circles(F)
        vis, va = _arcs(vis, circ)
        hid, ha = _arcs(hid, circ)
        for key, iv in va.items():
            view.arcs += [(*key, a, b, True) for a, b in iv]
        for key, iv in ha.items():
            view.arcs += [(*key, a, b, False) for a, b in _minus(iv, va.get(key, []))]
        V, Hd = _bin(vis), _bin(hid)
        view.vis = _unbin({k: _union(x) for k, x in V.items()})
        view.hid = _unbin({k: _minus(_union(x), _union(V.get(k, []))) for k, x in Hd.items()})
        return view

    def _circles(self, F):
        out = []
        for c in self.m.cyls:
            if c.kind != "hex" and abs(c.axis @ F[2]) > 0.9999:
                q = F[:2] @ c.p
                for r in {c.r, c.r2 or c.r}:
                    if r > 0.05:
                        out.append((round(q[0], 4), round(q[1], 4), round(r, 4), c.step))
        return list(dict.fromkeys(out))

    def _section(self, view, cut):
        ax, y0 = cut
        n = np.zeros(3); n[ax] = 1
        seg = trimesh.intersections.mesh_plane(self.m.mesh, n, n * y0)
        if len(seg) == 0:
            return
        s2 = np.round(seg @ view.F[:2].T, 3)
        s2 = s2[np.linalg.norm(s2[:, 0] - s2[:, 1], axis=1) > 1e-6]
        polys = []
        for p in polygonize(unary_union(MultiLineString([LineString(s) for s in s2]))):
            if p.area < 1e-3:
                continue
            q = p.representative_point()
            x = view.F[0] * q.x + view.F[1] * q.y
            x[ax] = y0
            if self.ray.inside(x):
                polys.append(p)
        view.cut = polys
        rings = []
        u = unary_union([set_precision(p, 1e-3) for p in polys]) if polys else None
        for p in getattr(u, "geoms", [u] if u is not None else []):
            for r in [p.exterior, *p.interiors]:
                xy = np.array(r.coords)
                rings.append(np.c_[xy[:-1], xy[1:]])
        L = np.vstack(rings) if rings else np.zeros((0, 4))
        L, arcs = _arcs(L, self._circles(view.F))
        view.cut_arcs = [(*k, a, b) for k, iv in arcs.items() for a, b in iv]
        view.cut_lines = _unbin({k: _union(x) for k, x in _bin(L).items()})


# ------------------------------------------------------------ 2D pomocníci

def _union(iv, tol=2e-3):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1] + tol:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [tuple(x) for x in out]


def _minus(A, B, tol=0.02):
    out = []
    for a, b in A:
        for c, d in B:
            if d <= a or c >= b:
                continue
            if c - a > tol:
                out.append((a, c))
            a = max(a, d)
            if a >= b:
                break
        if b - a > tol:
            out.append((a, b))
    return out


def _bin(L):
    """Roztřídí úsečky podle nosné přímky, aby šly překrývající se spojit."""
    D = defaultdict(list)
    for x0, y0, x1, y1 in L:
        dx, dy = x1 - x0, y1 - y0
        n = np.hypot(dx, dy)
        if n < 1e-3:
            continue
        if abs(dy) < 2e-3 or abs(dy) < 5e-4 * n:
            D["h", round((y0 + y1) / 2, 2)].append((min(x0, x1), max(x0, x1)))
        elif abs(dx) < 2e-3 or abs(dx) < 5e-4 * n:
            D["v", round((x0 + x1) / 2, 2)].append((min(y0, y1), max(y0, y1)))
        else:
            if dx < 0:
                dx, dy = -dx, -dy
            th = round(float(np.degrees(np.arctan2(dy, dx))), 1)
            c, s = np.cos(np.radians(th)), np.sin(np.radians(th))
            o = round(-s * (x0 + x1) / 2 + c * (y0 + y1) / 2, 2)
            a, b = c * x0 + s * y0, c * x1 + s * y1
            D["o", th, o].append((min(a, b), max(a, b)))
    return D


def _unbin(D):
    out = []
    for k, iv in D.items():
        for a, b in iv:
            if k[0] == "h":
                out.append((a, k[1], b, k[1]))
            elif k[0] == "v":
                out.append((k[1], a, k[1], b))
            else:
                c, s = np.cos(np.radians(k[1])), np.sin(np.radians(k[1]))
                out.append((c * a - s * k[2], s * a + c * k[2], c * b - s * k[2], s * b + c * k[2]))
    return np.array(out).reshape(-1, 4)


def _arcs(L, circles):
    """Nahradí tětivy skutečnými oblouky. Vrací zbylé úsečky a {kružnice: intervaly°}."""
    res = {}
    if not len(L):
        return L, res
    left = np.ones(len(L), bool)
    for cx, cy, r, step in circles:
        a = L[:, :2] - (cx, cy); b = L[:, 2:] - (cx, cy)
        sag = r * (1 - np.cos(step / 2))
        tol = 0.012 + 1.05 * sag
        ra, rb = np.hypot(*a.T), np.hypot(*b.T)
        ln = np.hypot(*(L[:, 2:] - L[:, :2]).T)
        ok = left & (np.abs(ra - r) < tol) & (np.abs(rb - r) < tol) & (ln < 2.1 * r * np.sin(step / 2) + 0.01)
        if not ok.any():
            continue
        iv = []
        for p, q in zip(np.degrees(np.arctan2(a[ok, 1], a[ok, 0])), np.degrees(np.arctan2(b[ok, 1], b[ok, 0]))):
            d = (q - p + 180) % 360 - 180
            s = (p if d >= 0 else q) % 360
            e = s + abs(d)
            iv += [(s, e)] if e <= 360 else [(s, 360.0), (0.0, e - 360)]
        iv = _union(iv, 0.3)
        if len(iv) == 1 and iv[0][1] - iv[0][0] > 359:
            iv = [(0.0, 360.0)]
        elif len(iv) > 1 and iv[0][0] < 0.3 and iv[-1][1] > 359.7:
            iv = iv[1:-1] + [(iv[-1][0], 360 + iv[0][1])]
        res[cx, cy, r] = iv
        left &= ~ok
    return L[left], res
