"""Načtení modelu a rozpoznání tvarů (válce, kužely, šestihrany, roviny).

STEP i STL se převedou na společný Model: trojúhelníková síť, klasifikované hrany
a seznam rozpoznaných válcových ploch. U STEP jsou válce přesné z CAD dat,
u STL se dopočítají z pravidelných pásů plošek (vrcholy leží přímo na kružnici).
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
import numpy as np
import trimesh

MESH_EXT = {".stl", ".obj", ".3mf", ".ply", ".off"}
STEP_EXT = {".step", ".stp"}
COPLANAR = np.radians(0.3)


def _components(n, e):
    """Souvislé části grafu o n vrcholech s hranami e. Vrací (počet, číslo části pro každý vrchol)."""
    lab = np.arange(n)
    while len(e):
        a, b = lab[e[:, 0]], lab[e[:, 1]]
        d = a != b
        if not d.any():
            break
        a, b, e = a[d], b[d], e[d]
        np.minimum.at(lab, np.maximum(a, b), np.minimum(a, b))
        while (lab[lab] != lab).any():
            lab = lab[lab]
    k, lab = np.unique(lab, return_inverse=True)
    return len(k), lab


@dataclass
class Cyl:
    axis: np.ndarray          # jednotkový směr osy
    p: np.ndarray             # bod na ose
    r: float
    concave: bool             # True = díra / vnitřní zaoblení
    span: float               # úhlový rozsah ve stupních
    z0: float                 # rozsah podél osy (p·axis)
    z1: float
    step: float = 0.1         # úhel jedné plošky (rad)
    kind: str = "cyl"         # cyl | cone | hex
    r2: float = 0.0           # menší poloměr kužele
    angle: float = 0.0        # vrcholový úhel kužele ve stupních
    a_mid: np.ndarray | None = None   # směr od osy ke středu oblouku
    faces: np.ndarray = field(default_factory=lambda: np.zeros(0, int))

    @property
    def full(self):
        return self.span > 345


@dataclass
class Raw:
    mesh: trimesh.Trimesh
    source: str               # step | mesh
    face_id: np.ndarray | None = None
    cyls: list | None = None


@dataclass
class Model:
    mesh: trimesh.Trimesh
    source: str
    cyls: list
    groups: np.ndarray        # koplanární skupina pro každý trojúhelník
    g_normal: np.ndarray
    g_area: np.ndarray
    e_pts: np.ndarray         # (n,2,3) hrany
    e_n1: np.ndarray
    e_n2: np.ndarray
    e_sharp: np.ndarray
    levels: dict              # osa 0/1/2 -> [(hodnota, plocha, orientace normály ±1, obrysy ploch)]

    @property
    def size(self):
        return self.mesh.extents


# ------------------------------------------------------------------ načtení

def load(path) -> Raw:
    path = Path(path)
    ext = path.suffix.lower()
    if ext in STEP_EXT:
        return _load_step(path)
    if ext not in MESH_EXT:
        raise ValueError(f"Nepodporovaný formát {ext}. Použij STEP, STL, 3MF nebo OBJ.")
    mesh = trimesh.load(str(path), force="mesh")
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError("Soubor neobsahuje žádnou plochu.")
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    mesh.update_faces(mesh.nondegenerate_faces())
    if mesh.is_watertight and mesh.volume < 0:
        mesh.invert()
    return Raw(mesh, "mesh")


def from_triangles(vertices, faces) -> Raw:
    """Síť dodaná zvenku (STEP v prohlížeči převádí occt-import-js)."""
    if not len(faces):
        raise ValueError("STEP neobsahuje žádné těleso.")
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    mesh.merge_vertices(digits_vertex=5)
    mesh.update_faces(mesh.nondegenerate_faces())
    return Raw(mesh, "mesh")


def _load_step(path) -> Raw:
    from build123d import import_step
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location

    shape = import_step(str(path))
    diag = shape.bounding_box().diagonal
    BRepMesh_IncrementalMesh(shape.wrapped, max(diag * 2e-3, 1e-3), False, 0.09, True)
    V, F, ID, cyls, off = [], [], [], [], 0
    for i, face in enumerate(shape.faces()):
        w = face.wrapped
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(w, loc)
        if tri is None:
            continue
        T = loc.Transformation()
        pts = []
        for k in range(1, tri.NbNodes() + 1):
            q = tri.Node(k).Transformed(T)
            pts.append((q.X(), q.Y(), q.Z()))
        pts = np.array(pts)
        rev = w.Orientation() == TopAbs_REVERSED
        fs = np.array([tri.Triangle(k).Get() for k in range(1, tri.NbTriangles() + 1)]) - 1
        if rev:
            fs = fs[:, ::-1]
        V.append(pts); F.append(fs + off); ID.append(np.full(len(fs), i)); off += len(pts)
        s = BRepAdaptor_Surface(w)
        t = s.GetType()
        if t not in (GeomAbs_Cylinder, GeomAbs_Cone):
            continue
        g = s.Cylinder() if t == GeomAbs_Cylinder else s.Cone()
        d, o = g.Axis().Direction(), g.Axis().Location()
        ax = np.array([d.X(), d.Y(), d.Z()]); o = np.array([o.X(), o.Y(), o.Z()])
        z = pts @ ax
        rad = pts - o; rad -= np.outer(rad @ ax, ax)
        dist = np.linalg.norm(rad, axis=1)
        tv = pts[fs]; n = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0]).sum(1) * 0
        n = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
        c = tv.mean(1) - o; c -= np.outer(c @ ax, ax)
        concave = float((n * c).sum()) < 0
        span = np.degrees(s.LastUParameter() - s.FirstUParameter())
        m = c.sum(0); m = m / np.linalg.norm(m) if np.linalg.norm(m) > 1e-9 else None
        cy = Cyl(ax, o, float(dist.max()), concave, float(span), float(z.min()), float(z.max()),
                 0.095, a_mid=m)
        if t == GeomAbs_Cone:
            cy.kind, cy.r2 = "cone", float(dist.min())
            cy.angle = abs(np.degrees(g.SemiAngle())) * 2
        else:
            cy.r = float(g.Radius())
        cyls.append(cy)
    if not F:
        raise ValueError("STEP neobsahuje žádné těleso.")
    mesh = trimesh.Trimesh(np.vstack(V), np.vstack(F), process=False)
    ids = np.concatenate(ID)
    mesh.merge_vertices(digits_vertex=5)
    ok = mesh.nondegenerate_faces()
    mesh.update_faces(ok)
    return Raw(mesh, "step", ids[ok], cyls)


# ---------------------------------------------------------------- orientace

UPS = {"+Z": (0, 0, 1), "-Z": (0, 0, -1), "+Y": (0, 1, 0), "-Y": (0, -1, 0),
       "+X": (1, 0, 0), "-X": (-1, 0, 0)}


def rotation(up="+Z", rot=0):
    z = np.array(UPS[up], float)
    x = np.array([1.0, 0, 0]) if abs(z[0]) < 0.5 else np.array([0, 1.0, 0])
    R = np.array([x, np.cross(z, x), z])
    a = np.radians(rot)
    c, s = round(np.cos(a)), round(np.sin(a))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float) @ R


def orient(raw: Raw, up="+Z", rot=None) -> Model:
    if rot is None:
        e = np.abs(rotation(up)) @ raw.mesh.extents
        rot = 90 if e[1] > e[0] * 1.02 else 0
    R = rotation(up, rot)
    mesh = raw.mesh.copy()
    v = mesh.vertices @ R.T
    shift = -v.min(0)
    mesh = trimesh.Trimesh(v + shift, mesh.faces, process=False)
    model = _analyse(mesh, raw, R, shift)
    model.rot = rot
    return model


def _canon(ax):
    k = int(np.argmax(np.abs(ax) > 0.5)) if (np.abs(ax) > 0.5).any() else 0
    return ax if ax[k] > 0 else -ax


def _analyse(mesh, raw, R, shift) -> Model:
    nf = len(mesh.faces)
    adj, ang = mesh.face_adjacency, mesh.face_adjacency_angles
    edges, convex = mesh.face_adjacency_edges, mesh.face_adjacency_convex
    fn, fa = mesh.face_normals, mesh.area_faces
    flat = ang < COPLANAR
    a = adj[flat]
    ng, groups = _components(nf, a)
    gn = np.zeros((ng, 3)); np.add.at(gn, groups, fn * fa[:, None])
    gn /= np.maximum(np.linalg.norm(gn, axis=1), 1e-12)[:, None]
    ga = np.bincount(groups, fa, ng)

    if raw.cyls is not None:
        cyls = [replace(c, axis=R @ c.axis, p=R @ c.p + shift,
                        a_mid=None if c.a_mid is None else R @ c.a_mid) for c in raw.cyls]
        for c in cyls:
            t = c.axis @ shift
            c.z0 += t; c.z1 += t
            k = _canon(c.axis)
            if k @ c.axis < 0:
                c.axis, c.z0, c.z1 = k, -c.z1, -c.z0
        # šestihrany jsou v CADu jen roviny, najdou se ze sítě
        cyls = _merge(cyls) + ([c for c in _detect(mesh, adj, edges, convex, flat, groups, gn, ga)
                                if c.kind == "hex"] if ng < 80000 else [])
        same = raw.face_id[adj[:, 0]] == raw.face_id[adj[:, 1]]
        sharp = ~same & (ang > np.radians(8))
    else:
        cyls = _detect(mesh, adj, edges, convex, flat, groups, gn, ga) if ng < 80000 else []
        fc = np.full(nf, -1)
        step = np.zeros(len(cyls) + 1)
        for i, c in enumerate(cyls):
            fc[c.faces] = i; step[i] = c.step
        ca, cb = fc[adj[:, 0]], fc[adj[:, 1]]
        both = (ca == cb) & (ca >= 0)
        anyc = (ca >= 0) | (cb >= 0)
        st = np.maximum(np.where(ca >= 0, step[ca], 0), np.where(cb >= 0, step[cb], 0))
        big = ga > 0.004 * np.prod(np.sort(mesh.extents)[1:])
        bb = big[groups[adj[:, 0]]] & big[groups[adj[:, 1]]]
        sharp = np.where(anyc, ang > np.maximum(0.8 * st, np.radians(2)),
                         (ang > np.radians(25)) | (bb & (ang > np.radians(1))))
        sharp &= ~both & ~flat
        cyls = _merge(cyls)

    pts = mesh.vertices[edges]
    n1, n2 = fn[adj[:, 0]], fn[adj[:, 1]]
    keep = ~flat
    pts, n1, n2, sharp = pts[keep], n1[keep], n2[keep], np.asarray(sharp)[keep]
    # otevřené a nemanifoldní hrany
    es = np.sort(mesh.edges_sorted, axis=1)
    uq, idx, cnt = np.unique(es, axis=0, return_index=True, return_counts=True)
    odd = cnt != 2
    if odd.any():
        n = fn[mesh.edges_face[idx[odd]]]
        pts = np.vstack([pts, mesh.vertices[uq[odd]]])
        n1, n2 = np.vstack([n1, n]), np.vstack([n2, n])
        sharp = np.concatenate([sharp, np.ones(odd.sum(), bool)])

    levels = {}
    glo, ghi = np.full((ng, 3), np.inf), np.full((ng, 3), -np.inf)
    np.minimum.at(glo, groups, mesh.triangles.min(1)); np.maximum.at(ghi, groups, mesh.triangles.max(1))
    cen = np.zeros((ng, 3)); np.add.at(cen, groups, mesh.triangles_center * fa[:, None])
    cen /= np.maximum(ga, 1e-12)[:, None]
    for k in range(3):
        m = np.abs(gn[:, k]) > 0.99999
        acc, sgn, box = defaultdict(float), defaultdict(float), defaultdict(list)
        inner = _hole_floors(mesh, groups, np.nonzero(m)[0], cyls, k)
        for g, v, ar in zip(np.nonzero(m)[0], cen[m, k], ga[m]):
            if g in inner:
                continue
            acc[round(float(v), 2)] += float(ar)
            box[round(float(v), 2)].append((glo[g], ghi[g], np.sign(gn[g, k])))
            sgn[round(float(v), 2)] += float(ar) * np.sign(gn[g, k])
        levels[k] = [(v, a, 1 if sgn[v] >= 0 else -1, box[v]) for v, a in sorted(acc.items())]
    return Model(mesh, raw.source, cyls, groups, gn, ga, pts, n1, n2, sharp, levels)


def _hole_floors(mesh, groups, gs, cyls, k):
    """Roviny, které patří k díře (dno, osazení, boky šestihranu): kótuje je už popis díry."""
    out = set()
    for c in cyls:
        if c.kind == "hex":
            out |= set(groups[c.faces].tolist())
    holes = [c for c in cyls if c.concave and (c.full or c.kind == "hex") and abs(c.axis[k]) > .99999]
    if not holes:
        return out
    o = [i for i in range(3) if i != k]
    want = np.zeros(groups.max() + 1, bool); want[gs] = True
    f = np.nonzero(want[groups])[0]
    P = mesh.triangles[f][:, :, o]
    for c in holes:
        far = np.full(len(want), 0.0)
        np.maximum.at(far, groups[f], np.linalg.norm(P - c.p[o], axis=2).max(1))
        out |= set(int(g) for g in gs if far[g] < c.r + .02)
    return out


# --------------------------------------------------- rozpoznání válců v síti

class _UF:
    def __init__(s, n): s.p = list(range(n))
    def find(s, a):
        while s.p[a] != a:
            s.p[a] = s.p[s.p[a]]; a = s.p[a]
        return a
    def join(s, a, b): s.p[s.find(a)] = s.find(b)


def _circle(P):
    A = np.c_[2 * P, np.ones(len(P))]
    x, *_ = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)
    r = np.sqrt(max(x[2] + x[0] ** 2 + x[1] ** 2, 0))
    return x[:2], r, np.abs(np.linalg.norm(P - x[:2], axis=1) - r).max()


def _basis(ax):
    u = np.cross(ax, [0, 0, 1.0] if abs(ax[2]) < 0.9 else [1.0, 0, 0]); u /= np.linalg.norm(u)
    return u, np.cross(ax, u)


def _detect(mesh, adj, edges, convex, flat, groups, gn, ga):
    V = mesh.vertices
    links = {}
    for i in np.nonzero(~flat)[0]:
        g1, g2 = groups[adj[i, 0]], groups[adj[i, 1]]
        if g1 == g2:
            continue
        key = (min(g1, g2), max(g1, g2), bool(convex[i]))
        e = V[edges[i]]
        L = np.linalg.norm(e[1] - e[0])
        if key not in links:
            t = np.arccos(np.clip(gn[g1] @ gn[g2], -1, 1))
            if t > np.radians(73):
                continue
            links[key] = [t, L, e[1] - e[0], [e]]
        else:
            l = links[key]; l[3].append(e)
            if L > l[1]:
                l[1], l[2] = L, e[1] - e[0]
    keys = list(links)
    T = np.array([links[k][0] for k in keys]); D = np.array([links[k][2] for k in keys]).reshape(-1, 3)
    if not len(D):
        return []
    D = D / np.maximum(np.linalg.norm(D, axis=1), 1e-12)[:, None]
    by = defaultdict(list)
    for i, k in enumerate(keys):
        by[k[0]].append(i); by[k[1]].append(i)
    members = defaultdict(list)
    for f, g in enumerate(groups):
        members[g].append(f)
    used, out = set(), []

    for cone in (False, True):
        uf = _UF(len(keys))
        for g, ls in by.items():
            if len(ls) > 60:
                continue
            for x in range(len(ls)):
                for y in range(x + 1, len(ls)):
                    a, b = ls[x], ls[y]
                    if keys[a][2] != keys[b][2] or abs(T[a] - T[b]) > 0.04 * max(T[a], T[b]) + 0.002:
                        continue
                    par = abs(D[a] @ D[b]) > 0.99995
                    if par != cone and not (cone and (keys[a][0] in used or keys[a][1] in used)):
                        uf.join(a, b)
        comp = defaultdict(list)
        for i in range(len(keys)):
            comp[uf.find(i)].append(i)
        for ls in comp.values():
            gs = sorted({g for i in ls for g in keys[i][:2]})
            if len(ls) < 2 or (cone and (len(ls) < 5 or used & set(gs))):
                continue
            step = float(np.median(T[ls])); closed = abs(len(ls) * step - 2 * np.pi) < 0.35 * step
            conc = not keys[ls[0]][2]
            hexa = abs(np.degrees(step) - 60) < 0.5
            if step > np.radians(31) and not (closed and (hexa or conc)):
                continue
            c = _fit(V, gn, links, keys, D, ls, gs, step, conc, cone)
            if c is None:
                continue
            fs = np.concatenate([members[g] for g in gs])
            if cone:
                fs = _whole_cone(mesh, c, fs)
                gs = sorted(set(groups[fs].tolist()))
            z = V[mesh.faces[fs]].reshape(-1, 3) @ c.axis
            c.z0, c.z1, c.faces = float(z.min()), float(z.max()), fs
            c.span = 360.0 if closed or (cone and _coverage(mesh, c, fs) > 345) else min(360.0, np.degrees(step) * (len(ls) + 1))
            if hexa:
                c.kind = "hex"
            rad = mesh.triangles_center[fs] - c.p
            rad -= np.outer(rad @ c.axis, c.axis)
            m = (rad * mesh.area_faces[fs][:, None]).sum(0)
            c.a_mid = m / max(np.linalg.norm(m), 1e-12)
            out.append(c); used |= set(gs)
    return out


def _whole_cone(mesh, c, seed):
    """Všechny trojúhelníky ležící na nalezeném kuželu (exportéry ho dělí nepravidelně)."""
    V, F = mesh.vertices, mesh.faces
    z = V @ c.axis
    q = V - c.p; q = q - np.outer(q @ c.axis, c.axis)
    d = np.linalg.norm(q, axis=1)
    s = np.unique(F[seed])
    k, b = np.polyfit(z[s], d[s], 1)
    on = np.abs(d - (k * z + b)) < .02 + .003 * c.r
    # normála musí odpovídat kuželu, jinak by prošly i roviny opřené o jeho okraj
    na = mesh.face_normals @ c.axis
    ok = on[F].all(1) & (np.abs(na - np.median(na[seed])) < .05)
    adj = mesh.face_adjacency
    a = adj[ok[adj].all(1)]
    _, lab = _components(len(F), a)
    fs = np.nonzero(ok & np.isin(lab, lab[seed]))[0]
    if not len(fs):
        return seed
    v = np.unique(F[fs])
    c.r, c.r2 = float(d[v].max()), float(d[v].min())
    return fs


def _coverage(mesh, c, fs):
    u, v = _basis(c.axis)
    q = mesh.vertices[np.unique(mesh.faces[fs])] - c.p
    a = np.sort(np.degrees(np.arctan2(q @ v, q @ u)))
    return 360 - np.diff(np.r_[a, a[0] + 360]).max() + np.degrees(c.step)


def _fit(V, gn, links, keys, D, ls, gs, step, conc, cone):
    E = np.array([e for i in ls for e in links[keys[i]][3]])     # (m,2,3)
    if not cone:
        d = D[ls] * np.sign(D[ls] @ D[ls[0]])[:, None]
        ax = _canon(d.mean(0) / np.linalg.norm(d.mean(0)))
    else:
        N = gn[gs]; _, s, vt = np.linalg.svd(N - N.mean(0))
        ax = _canon(vt[2]); q = N @ ax
        if q.std() > 0.01 or abs(q.mean()) > 0.995 or abs(q.mean()) < 0.02:
            return None
    u, v = _basis(ax)
    P = E.reshape(-1, 3) @ np.c_[u, v]
    if cone:
        z = E.reshape(-1, 3) @ ax
        # každý z konců povrchových přímek leží na jedné ze dvou kružnic
        best = []
        for zz in (z.min(), z.max()):
            m = np.abs(z - zz) < 0.02
            if m.sum() < 3:
                return None
            best.append(_circle(P[m]) if np.ptp(P[m], axis=0).max() > 1e-3 else (P[m].mean(0), 0.0, 0.0))
        (c0, r0, e0), (c1, r1, e1) = best
        if max(e0, e1) > 0.03 + 0.01 * max(r0, r1) or np.linalg.norm(c0 - c1) > 0.05:
            return None
        ang = 2 * np.degrees(np.arctan2(abs(r1 - r0), z.max() - z.min()))
        c = c0 if r0 > r1 else c1
        return Cyl(ax, c[0] * u + c[1] * v, float(max(r0, r1)), conc, 0, 0, 0, step, "cone",
                   float(min(r0, r1)), float(ang))
    Q = np.array([links[keys[i]][3][0][0] @ np.c_[u, v] for i in ls])
    if len(ls) >= 3:
        c, r, err = _circle(P)
        if err > 0.012 + 0.004 * r:
            return None
    else:
        ch = np.linalg.norm(Q[1] - Q[0]); r = ch / (2 * np.sin(step / 2))
        g = set(keys[ls[0]][:2]) & set(keys[ls[1]][:2])
        n = gn[g.pop()] @ np.c_[u, v]
        c = Q.mean(0) - n * r * np.cos(step / 2) * (-1 if conc else 1)
    if r > 5 * np.linalg.norm(V.max(0) - V.min(0)):
        return None
    return Cyl(ax, c[0] * u + c[1] * v, float(r), conc, 0, 0, 0, step)


def _merge(cyls):
    """Spojí části téže válcové plochy (rozdělené švem, drážkou apod.)."""
    out = []
    for c in sorted(cyls, key=lambda c: (c.kind, c.r)):
        c.p = c.p - (c.p @ c.axis) * c.axis
        for o in out:
            if (o.kind == c.kind and o.concave == c.concave and abs(o.r - c.r) < 0.01 + 1e-3 * c.r
                    and abs(o.axis @ c.axis) > 0.99999 and np.linalg.norm(o.p - c.p) < 0.02
                    and c.z0 < o.z1 + 0.02 and c.z1 > o.z0 - 0.02
                    and (o.kind != "cone" or abs(o.r2 - c.r2) < 0.02)):
                if min(o.z1, c.z1) - max(o.z0, c.z0) > 0.05 and not o.full:
                    m = (o.a_mid * o.span if o.a_mid is not None else 0) + \
                        (c.a_mid * c.span if c.a_mid is not None else 0)
                    if np.linalg.norm(m) > 1e-9:
                        o.a_mid = m / np.linalg.norm(m)
                    o.span = min(360.0, o.span + c.span)
                o.z0, o.z1 = min(o.z0, c.z0), max(o.z1, c.z1)
                o.faces = np.concatenate([o.faces, c.faces])
                break
        else:
            out.append(c)
    return out
