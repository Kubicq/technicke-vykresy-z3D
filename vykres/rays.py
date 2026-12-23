"""Paprsky proti trojúhelníkové síti, jen numpy (běží i v prohlížeči).

Všechny paprsky jednoho pohledu jsou rovnoběžné, takže se síť promítne do roviny kolmé
na směr a hledá se bod v trojúhelníku. Trojúhelníky leží v mřížkách podle své velikosti,
každý paprsek proto zkouší jen několik blízkých.
"""
import numpy as np

try:
    import embreex as EMBREE      # rychlejší, na webu není
except ImportError:
    EMBREE = None

SPREAD = 16           # do kolika buněk na šířku smí trojúhelník zasahovat
CHUNK = 2_000_000     # nejvíc dvojic paprsek × trojúhelník najednou


class _Grid:
    def __init__(self, T, w):
        w = w / np.linalg.norm(w)
        u = np.cross(w, np.eye(3)[np.argmin(np.abs(w))]); u /= np.linalg.norm(u)
        self.B = np.array([u, np.cross(w, u), w])
        T = T @ self.B.T
        a, b, c = T[:, 0], T[:, 1], T[:, 2]
        area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        size = np.ptp(T[:, :, :2], axis=1).max(1)
        self.ids = np.flatnonzero(np.abs(area) > 1e-9 * np.maximum(size, 1e-9) ** 2)   # ne ty viděné z boku
        self.T, self.area = T[self.ids], area[self.ids]
        self.levels = []
        if not len(self.ids):
            return
        xy = self.T[:, :, :2]
        lo, hi = xy.min(1), xy.max(1)
        self.o = lo.min(0)
        full = float((hi.max(0) - self.o).max()) or 1.0
        lev = np.clip(np.floor(np.log2(full * SPREAD / np.maximum((hi - lo).max(1), 1e-12))), 0, 11).astype(int)
        for k in np.unique(lev):
            t = np.flatnonzero(lev == k)
            n = 2 ** int(k) + 1
            cell = full / 2 ** int(k)
            eps = cell * 1e-6
            i0 = np.clip(((lo[t] - eps - self.o) // cell).astype(int), 0, n - 1)
            i1 = np.clip(((hi[t] + eps - self.o) // cell).astype(int), 0, n - 1)
            d = i1 - i0 + 1
            cnt = d[:, 0] * d[:, 1]
            rep = np.repeat(np.arange(len(t)), cnt)
            j = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            key = (i0[rep, 0] + j % d[rep, 0]) * n + i0[rep, 1] + j // d[rep, 0]
            # vynechá buňky, kterých se dlouhý šikmý trojúhelník ve skutečnosti nedotkne
            mid = self.o + (np.stack([key // n, key % n], 1) + .5) * cell
            ok, sg = np.ones(len(key), bool), np.sign(self.area[t])
            for e in range(3):
                p, d2 = xy[t, e], xy[t, (e + 1) % 3] - xy[t, e]
                nx, ny = -d2[:, 1] * sg, d2[:, 0] * sg
                c0 = nx * p[:, 0] + ny * p[:, 1] - (np.abs(nx) + np.abs(ny)) * cell * .5001
                ok &= nx[rep] * mid[:, 0] + ny[rep] * mid[:, 1] >= c0[rep]
            key, rep = key[ok], rep[ok]
            s = np.argsort(key, kind="stable")
            self.levels.append((n, cell, key[s], t[rep[s]]))

    def first(self, P):
        P = P @ self.B.T
        best, tri = np.full(len(P), np.inf), np.full(len(P), -1)
        for n, cell, key, t in self.levels:
            ij = ((P[:, :2] - self.o) // cell).astype(int)
            ok = np.flatnonzero(((ij >= 0) & (ij < n)).all(1))
            k = ij[ok, 0] * n + ij[ok, 1]
            a, b = np.searchsorted(key, k), np.searchsorted(key, k, "right")
            cnt = b - a
            keep = cnt > 0
            ok, a, cnt = ok[keep], a[keep], cnt[keep]
            cum, s = np.cumsum(cnt), 0
            while s < len(ok):
                e = max(s + 1, int(np.searchsorted(cum, (cum[s - 1] if s else 0) + CHUNK, "right")))
                c = cnt[s:e]
                r = np.repeat(ok[s:e], c)
                q = t[np.repeat(a[s:e], c) + np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c)]
                self._test(P, r, q, best, tri)
                s = e
        return tri

    def _test(self, P, r, q, best, tri):
        p, T, A = P[r, :2], self.T[q], self.area[q]
        d = T[:, :, :2] - p[:, None]
        cr = lambda i, j: (d[:, i, 0] * d[:, j, 1] - d[:, i, 1] * d[:, j, 0]) / A
        wa, wb = cr(1, 2), cr(2, 0)
        wc = 1 - wa - wb
        z = wa * T[:, 0, 2] + wb * T[:, 1, 2] + wc * T[:, 2, 2] - P[r, 2]
        m = (wa > -1e-7) & (wb > -1e-7) & (wc > -1e-7) & (z > 0)
        r, q, z = r[m], q[m], z[m]
        s = np.lexsort((z, r))
        r, q, z = r[s], q[s], z[s]
        f = np.r_[True, r[1:] != r[:-1]] if len(r) else np.zeros(0, bool)
        r, q, z = r[f], q[f], z[f]
        m = z < best[r]
        best[r[m]], tri[r[m]] = z[m], self.ids[q[m]]


class Rays:
    def __init__(self, mesh):
        self.T, self.cache = np.asarray(mesh.triangles, float), {}
        self.embree = mesh.ray if EMBREE else None

    def first(self, P, w):
        """Index prvního trojúhelníku, který paprsek P + t·w (t > 0) zasáhne, jinak -1."""
        if self.embree is not None:
            return self.embree.intersects_first(P, np.broadcast_to(w, np.shape(P)))
        k = tuple(np.round(w, 9))
        if k not in self.cache:
            if len(self.cache) > 8:
                self.cache.clear()
            self.cache[k] = _Grid(self.T, np.asarray(w, float))
        return self.cache[k].first(np.asarray(P, float))

    def inside(self, p):
        """Leží bod v materiálu? Lichý počet zásahů; směr je šikmý, aby neběžel po hranách."""
        return len(self._hits(p, np.array([.5377, .3183, .7807]))) % 2 == 1

    def distance(self, p, w):
        """Vzdálenost prvního zásahu jednoho paprsku, nebo None."""
        t = self._hits(p, w)
        return float(t.min()) if len(t) else None

    def _hits(self, p, w):
        w = np.asarray(w, float) / np.linalg.norm(w)
        a = self.T[:, 0]
        e1, e2 = self.T[:, 1] - a, self.T[:, 2] - a
        h = np.cross(w, e2)
        det = (e1 * h).sum(1)
        ok = np.abs(det) > 1e-12
        f = np.where(ok, 1 / np.where(ok, det, 1), 0)
        s = p - a
        u = f * (s * h).sum(1)
        q = np.cross(s, e1)
        v = f * (q @ w)
        t = f * (e2 * q).sum(1)
        return t[ok & (u > -1e-9) & (v > -1e-9) & (u + v < 1 + 1e-9) & (t > 0)]
