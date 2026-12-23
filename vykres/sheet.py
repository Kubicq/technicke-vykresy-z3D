"""Sestavení výkresu: výběr pohledů, kóty, odkazy, rozvržení listu, razítko.

Výstupem je Sheet se seznamem grafických prvků v milimetrech papíru (y nahoru).
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
import math
import re
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, MultiLineString
from .geometry import Model
from .rays import Rays
from .views import Projector, View, _bin, _union, _unbin
from .fonts import text_width

SHEETS = {"A4": (297, 210), "A4-V": (210, 297), "A3": (420, 297), "A2": (594, 420), "A1": (841, 594)}
SCALES = [50, 20, 10, 5, 2, 1, 1 / 2, 1 / 5, 1 / 10, 1 / 20, 1 / 50, 1 / 100]
DENSITY = {"PLA": 1.24, "PETG": 1.27, "ABS": 1.04, "ASA": 1.07, "TPU": 1.21, "PA (nylon)": 1.13, "PC": 1.20}
TITLES = {"front": "", "top": "", "side": "", "iso": ""}
TB_W, TB_H = 180, 40
AXN = "XYZ"


def fmt(v):
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return ("0" if s in ("-0", "") else s).replace(".", ",")


def scale_text(s):
    return f"{fmt(s)}:1" if s >= 1 else f"1:{fmt(1 / s)}"


@dataclass
class Dim:
    id: str
    side: str                 # above | below | left | right | free (šikmá)
    a: float
    b: float                  # rozsah v mm modelu
    ea: float
    eb: float                 # odkud vede vynášecí čára (druhá souřadnice)
    text: str
    prio: int = 0             # 0 dílčí, 9 celkový rozměr
    hide: bool = False
    off: float = 0
    row_off: float = 0
    pts: tuple = ()           # body šikmé kóty v mm modelu


@dataclass
class Leader:
    id: str
    cx: float
    cy: float
    r: float
    text: list
    arc: tuple | None = None  # úhlový střed oblouku pro R kóty
    hide: bool = False


@dataclass
class Block:
    view: View
    scale: float
    dims: list = field(default_factory=list)
    leaders: list = field(default_factory=list)
    axes: list = field(default_factory=list)       # osy v mm modelu (x0,y0,x1,y1) + přesah
    marks: list = field(default_factory=list)      # středové křížky (x,y,r)
    pcd: list = field(default_factory=list)
    ghost: list = field(default_factory=list)      # díry z odvrácené strany (čárkovaně)
    label: str = ""
    cutmark: tuple | None = None
    prims: list = field(default_factory=list)
    ext: tuple = (0, 0, 0, 0)


@dataclass
class Sheet:
    fmt: str
    size: tuple
    scale: float
    prims: list
    items: list
    warnings: list
    info: dict
    views: list = field(default_factory=list)      # poloha pohledů a záchytné body pro ruční kóty


# ---------------------------------------------------------------- skupiny děr

@dataclass
class Stack:
    axis: int
    q: np.ndarray             # průsečík osy (3D, bez složky osy)
    parts: list
    text: list
    r: float
    key: tuple
    c: object = None


def _blind(model, c):
    """Zjistí, zda válec končí dnem. Vrací (dole, nahoře)."""
    mid = c.p + c.axis * (c.z0 + c.z1) / 2
    # mimo střed, aby paprsek neminul dno kvůli souosé menší díře ani netrefil hranu
    res, ray = [], Rays(model.mesh)
    for sgn, L in ((-1, (c.z1 - c.z0) / 2), (1, (c.z1 - c.z0) / 2)):
        t = ray.distance(mid + 1e-4, sgn * c.axis)
        res.append(t is not None and t < L + max(0.05, 0.7 * c.r))
    return res


def stacks(model):
    cs = [c for c in model.cyls if c.concave and (c.full or c.kind == "hex")]
    out, skew, used = [], 0, set()
    for i, c in enumerate(cs):
        if i in used:
            continue
        k = int(np.argmax(np.abs(c.axis)))
        if abs(c.axis[k]) < 0.99999:
            skew += 1
            continue
        g = [j for j, d in enumerate(cs) if j not in used and abs(d.axis[k]) > 0.99999
             and np.linalg.norm(np.delete(d.p - c.p, k)) < 0.03]
        used |= set(g)
        parts = sorted((cs[j] for j in g), key=lambda d: (d.r, d.z0))
        cyl = [d for d in parts if d.kind == "cyl"]
        main = cyl[0] if cyl else parts[0]
        lo, hi = min(d.z0 for d in parts), max(d.z1 for d in parts)
        bl = _blind(model, main)
        text, seen = [], set()
        for d in [main] + [x for x in parts if x is not main]:
            size = (d.kind, round(d.r, 2))
            if size in seen:
                continue
            seen.add(size)
            n_same = sum((x.kind, round(x.r, 2)) == size for x in parts)
            depth = d.z1 - d.z0
            if d.kind == "hex":
                s = f"šestihran {fmt(d.r * math.sqrt(3))} hl. {fmt(depth)}"
            elif d.kind == "cone":
                s = f"kuž. zahl. Ø{fmt(2 * d.r)} × {fmt(round(d.angle, 1))}°"
            elif d is main:
                s = f"Ø{fmt(2 * d.r)} " + (f"hl. {fmt(depth)}" if any(bl) else "skrz")
            else:
                s = f"zahl. Ø{fmt(2 * d.r)} hl. {fmt(depth)}"
            text.append(s + (f" ({n_same}×)" if n_same > 1 and d is not main else ""))
        q = main.p.copy(); q[k] = 0
        out.append(Stack(k, q, parts, text, main.r, (k, tuple(text)), main))
    return out, skew


# ------------------------------------------------------------------ výkres

class Drawing:
    """Drží drahé výpočty (promítání), sestavení listu je pak rychlé."""

    def __init__(self, model: Model):
        self.m = model
        self.pr = Projector(model)
        self.views = {n: self.pr.project(n) for n in ("front", "top", "side", "iso")}
        self.stacks, self.skew = stacks(model)
        self._cuts = {}
        self.slots = self._find_slots()

    # --- řez
    def auto_section(self):
        S = self.m.size
        inner = [c for c in self.m.cyls if c.concave and c.full]
        pocket = len(self.views["front"].hid) + len(self.views["side"].hid)
        blind = {id(s.c): len(s.parts) > 1 or 'hl.' in s.text[0] for s in self.stacks}
        if not inner and pocket == 0:
            return None
        best = (0.0, None)
        F, D, T = self.views["front"], self.views["side"], self.views["top"]
        # roviny (dna dutin, vnitřní stěny), které žádný běžný pohled neukáže
        zl = [z for z, a, *_ in self.m.levels[2] if a > .02 * S[0] * S[1] and .05 < z < S[2] - .05
              and not (self._at(F, 1, z) or self._at(D, 1, z))]
        for ax in (1, 0):
            cand = {round(float(c.p[ax]), 2) for c in inner if abs(c.axis[ax]) < 0.01}
            cand.add(round(float(S[ax] / 2), 2))
            for y in sorted(cand)[:14]:
                if not 0.02 * S[ax] < y < 0.98 * S[ax]:
                    continue
                keys = {}
                for c in inner:
                    if abs(c.axis[ax]) < 0.01 and abs(c.p[ax] - y) < 0.02:
                        keys[c.kind, round(c.r, 2), int(np.argmax(np.abs(c.axis)))] = 1.3 if blind.get(id(c)) else .3
                v = self.section(ax, y)
                area = sum(p.area for p in v.cut)
                full = v.w * v.h
                # upřednostni řezy, které odhalí víc druhů děr a skutečnou dutinu
                sc = sum(keys.values()) + .8 * sum(self._at(v, 1, z) for z in zl) + .5 * (1 - area / full if full else 0) + (0.3 if ax == 1 else 0) \
                    - 0.4 * abs(y / S[ax] - 0.5) + 0.03 * min(len(v.cut), 6)
                if not v.cut:
                    continue
                if sc > best[0]:
                    best = (sc, (ax, y))
        return best[1] if best[0] > 0.95 else None

    @staticmethod
    def _at(v, i, z):
        L = v.vis if v.cut_lines is None else np.vstack([v.vis, v.cut_lines])
        return bool(((np.abs(L[:, i] - z) < .02) & (np.abs(L[:, i + 2] - z) < .02)).any())

    def section(self, ax, y):
        key = (ax, round(y, 3))
        if key not in self._cuts:
            # drobný posun, aby rovina neležela přesně v ploše modelu
            self._cuts[key] = self.pr.project("front" if ax == 1 else "side", (ax, y + 1.7e-3))
        return self._cuts[key]

    # --- výběr pohledů
    def plain(self, name):
        v = self.views[name]
        x0, y0, x1, y1 = v.bounds
        if name == "side" and self._round() and not any(s.axis == 0 for s in self.stacks):
            return True
        if any(a[5] for a in v.arcs):
            return False
        for a, b, c, d in v.vis:
            on = (abs(a - c) < .01 and min(abs(a - x0), abs(a - x1)) < .02) or \
                 (abs(b - d) < .01 and min(abs(b - y0), abs(b - y1)) < .02)
            if not on:
                return False
        k = {"side": 0, "top": 2, "front": 1}[name]
        return not any(s.axis == k for s in self.stacks)

    def build(self, opt=None) -> Sheet:
        opt = dict(opt or {})
        self.H = 0.0
        sec = opt.get("section", "auto")
        if sec == "auto":
            cut = self._auto = getattr(self, "_auto", None) or self.auto_section()
        elif sec in ("x", "y"):
            ax = "xy".index(sec)
            pos = opt.get("sectionPos")
            cut = (ax, float(self.m.size[ax]) * (0.5 if pos is None else min(max(float(pos), .01), .99)))
        else:
            cut = None
        names = ["front"] + [n for n in ("top", "side") if opt.get(n, "auto") is True
                             or (opt.get(n, "auto") == "auto" and not self.plain(n))]
        if len(names) == 1 and opt.get("top", "auto") == "auto":
            names.append("top")
        if cut:                                  # značka řezu musí mít kde být
            need = "top" if "top" in names or cut[0] == 1 else "front"
            if need not in names:
                names.append(need)
        if opt.get("iso", True):
            names.append("iso")
        hidden = opt.get("hidden", "auto")
        show_h = hidden is True or (hidden == "auto" and not cut)
        want = opt.get("sheet", "auto")
        want_s = opt.get("scale", "auto")
        order = [want] if want in SHEETS else ["A4", "A4-V", "A3", "A2", "A1"]
        big = float(max(self.m.size))
        best = None
        for f in order:
            for s in ([float(want_s)] if want_s not in ("auto", None, "") else SCALES):
                if s * big > 1.1 * max(SHEETS[f]):
                    continue
                lay = self._layout(f, s, names, cut, show_h, opt)
                if lay:
                    good = s * big
                    if best is None or good > best[0] * 1.6:
                        best = (good, lay)
                    break
            if best and (best[0] >= 65 or (best[0] >= 45 and best[1][1] >= 1)):
                break
        if best is None:
            raise ValueError("Výkres se na zvolený formát v tomto měřítku nevejde. "
                             "Zvol větší list, menší měřítko nebo automatiku.")
        return self._compose(*best[1], names, cut, opt)

    # --- obsah jednoho pohledu
    def _block(self, name, s, names, cut, show_h, opt, H):
        issec = name == "section"
        v = self.section(*cut) if issec else self.views[name]
        b = Block(v, s)
        b.show_h = show_h and not issec and name != "iso"
        if name == "iso":
            b.ext = (0, 0, 0, 0)
            return b
        ov = opt.get("ov", {})
        proj = "front" if v.F[2][1] else "top" if v.F[2][2] else "side"
        k = int(np.argmax(np.abs(v.F[2])))
        ku, kv = int(np.argmax(np.abs(v.F[0]))), int(np.argmax(np.abs(v.F[1])))
        su = v.F[0][ku]
        x0, y0, x1, y1 = v.bounds
        sideh = "below" if name in ("top", "section") else "above"
        eh = y0 if sideh == "below" else y1

        for c in self.m.cyls:                             # osy
            q = v.F[:2] @ c.p
            if abs(c.axis @ v.F[2]) > 0.9999:
                if (c.full or c.span >= 170 or c.kind == "hex") and (b.show_h or self._seen(v, q, c) or
                        (c.concave and c.full and not issec)):
                    b.marks.append((q[0], q[1], c.r))
            elif abs(c.axis @ v.F[2]) < 1e-3 and c.full:
                d = v.F[:2] @ c.axis
                q0 = q - d * (q @ d)
                nn = np.array([-d[1], d[0]])
                L = [v.vis] + ([v.cut_lines] if v.cut_lines is not None else []) + ([v.hid] if b.show_h else [])
                L = np.vstack(L)
                da, db_ = np.abs((L[:, :2] - q0) @ nn), np.abs((L[:, 2:] - q0) @ nn)
                zz = (L[:, :2] + L[:, 2:]) @ d / 2
                if not ((np.abs(da - c.r) < .03) & (np.abs(db_ - c.r) < .03) & (zz > c.z0) & (zz < c.z1)).any():
                    continue
                b.axes.append((*(q0 + d * c.z0), *(q0 + d * c.z1)))
        if issec:
            b.label = "A–A"
        own = "section" if issec else proj

        # celkové rozměry
        if not issec:
            W, Hh = v.w, v.h
            def overall(ax, side, a, b_, ea, eb):
                dia = any(c.full and not c.concave and c.kind == "cyl" and abs(2 * c.r - (b_ - a)) < 0.03
                          and abs(c.axis[ax]) < 0.01 and abs(c.p[ax] - self.m.size[ax] / 2) < 0.02
                          for c in self.m.cyls)
                b.dims.append(Dim(f"celk:{AXN[ax]}", side, a, b_, ea, eb, ("Ø" if dia else "") + fmt(b_ - a), 9))
                return dia
            if name == "front":
                self._diaW = overall(0, "above", x0, x1, y1, y1)
                overall(2, "left", y0, y1, x0, x0)
            elif name == "side":
                if not (self._diaW and self._round()):
                    overall(1, "above", x0, x1, y1, y1)
            elif name == "top" and "side" not in names:
                if not (self._diaW and self._round()):
                    overall(1, "left", y0, y1, x0, x0)

            self._holes(b, k, sideh, eh)
        self._radii(b, k, issec, cut)
        self._levels(b, name, names, cut, ku, kv, su, sideh)

        self._custom(b, name, opt)
        for d in b.dims + b.leaders:
            o = ov.get(d.id, {})
            if "hide" in o:
                d.hide = bool(o["hide"])
            if o.get("text"):
                if isinstance(d, Dim):
                    d.text = str(o["text"])[:80]
                else:
                    d.text = str(o["text"])[:200].split("\n")
            d.dx, d.dy = float(o.get("dx", 0)), float(o.get("dy", 0))
        self._place(b, H, cut if name == ("top" if "top" in names else "front") and cut else None)
        return b

    def snaps(self, b):
        """Body, na které se smí zavěsit ruční kóta: konce hran, středy a krajní body kružnic."""
        v = b.view
        L = [v.vis] + ([v.cut_lines] if v.cut_lines is not None else []) + ([v.hid] if b.show_h else [])
        L = np.vstack(L)
        P = [L[:, :2], L[:, 2:]]
        arcs = [a[:5] for a in v.arcs if a[5] or b.show_h or
                any(abs(a[0] - g[0]) < .01 and abs(a[1] - g[1]) < .01 and abs(a[2] - g[2]) < .01 for g in b.ghost)]
        arcs += list(v.cut_arcs)
        ex = [(x, y) for x, y, _ in b.marks]
        ex += [tuple(v.F[:2] @ s["mid"]) for s in self.slots if abs(v.F[2][s["axis"]]) > .5]
        for cx, cy, r, a0, a1 in arcs:
            ex.append((cx, cy))
            an = [t for t in range(0, 721, 90) if a0 - .1 <= t <= a1 + .1]
            ex += [(cx + r * math.cos(math.radians(t)), cy + r * math.sin(math.radians(t)))
                   for t in an + ([a0, a1] if a1 - a0 < 359 else [])]
        if ex:
            P.append(np.array(ex, float))
        circ = {}
        for cx, cy, r, a0, a1 in arcs:
            circ.setdefault((round(cx, 3), round(cy, 3), round(r, 3)), []).append((a0, a1))
        return np.unique(np.round(np.vstack(P), 3), axis=0), circ

    def _custom(self, b, name, opt):
        todo = [c for c in opt.get("custom") or [] if c.get("view") == name
                and c.get("up", "+Z") == opt.get("up", "+Z") and c.get("rot", self.m.rot) == self.m.rot]
        if not todo:
            return
        S, circ = self.snaps(b)
        x0, y0, x1, y1 = b.view.bounds

        def snap(p):
            d = np.linalg.norm(S - p, axis=1)
            i = int(np.argmin(d))
            return tuple(float(t) for t in S[i]) if d[i] < .02 else None

        for c in todo:
            t, id_, p = c["type"], c["id"], c["p"]
            if t == "note":
                b.leaders.append(Leader(id_, p[0], p[1], 0, [c.get("text") or "Poznámka"]))
            elif t == "d":
                k = next((k for k in circ if math.dist(k[:2], p) < .02 and abs(k[2] - c["r"]) < .02), None)
                if k is None:
                    continue                        # kružnice v upraveném modelu už není
                iv = circ[k]
                full = sum(e - s for s, e in iv) > 190
                s, e = max(iv, key=lambda q: q[1] - q[0])
                b.leaders.append(Leader(id_, *k, [f"Ø{fmt(2 * k[2])}" if full else f"R{fmt(k[2])}"],
                                        arc=None if s == 0 and e == 360 else (math.radians((s + e) / 2),)))
            else:
                p, q = snap(p), snap(c["q"])
                if p is None or q is None:
                    continue
                if t == "a":
                    L = math.dist(p, q)
                    if L < .02:
                        continue
                    b.dims.append(Dim(id_, "free", 0, L, 0, 0, fmt(L), 3, pts=(p, q)))
                else:
                    i = 0 if t == "h" else 1
                    p, q = sorted((p, q), key=lambda z: z[i])
                    if q[i] - p[i] < .02:
                        continue
                    m = (p[1 - i] + q[1 - i]) / 2
                    if t == "h":
                        side = "above" if m > (y0 + y1) / 2 else "below"
                    else:
                        side = "right" if m > (x0 + x1) / 2 else "left"
                    b.dims.append(Dim(id_, side, p[i], q[i], p[1 - i], q[1 - i], fmt(q[i] - p[i]), 3))
            self._custom_ok.add(id_)

    def _round(self):
        S = self.m.size
        return any(c.full and not c.concave and abs(c.axis[2]) > .999 and abs(2 * c.r - S[0]) < .03
                   and abs(S[0] - S[1]) < .03 for c in self.m.cyls)

    def _holes(self, b, k, sideh, eh):
        v = b.view
        x0, y0, x1, y1 = v.bounds
        groups = defaultdict(list)
        for s in self.stacks:
            if s.axis == k:
                groups[s.key + (self._seen(v, v.F[:2] @ s.q, s.c),)].append(s)
        for key, g in groups.items():
            px, py = {}, {}
            seen = key[2] or b.show_h
            pts = [tuple(v.F[:2] @ s.q) for s in g]
            rmax = max(p.r for p in g[0].parts)
            i = max(range(len(pts)), key=lambda i: (round(pts[i][0], 1), pts[i][1]))
            t = list(key[1])
            if len(g) > 1:
                t[0] = f"{len(g)}× {t[0]}"
            if not key[2]:
                b.ghost += [(*q, p.r) for q, s in zip(pts, g) for p in s.parts]
                t[0] += " (z druhé strany)"
            b.leaders.append(Leader(f"{v.name}:d:{key[1][0]}:{fmt(pts[i][0])}", *pts[i], g[0].r, t))
            pc = self._pitch(pts)
            if pc:
                b.pcd.append(pc)
                b.leaders.append(Leader(f"{v.name}:pc:{fmt(pc[2])}", *pc, [f"roztečná Ø{fmt(2 * pc[2])}"],
                                        arc=(math.pi / 5,)))
                pts = [pc[:2]]
            for x, y in pts:
                if self._round() and k == 2 and math.hypot(x - (x0 + x1) / 2, y - (y0 + y1) / 2) < .03:
                    continue
                X, Y = round(x, 2), round(y, 2)
                px[X] = min(px.get(X, 1e9), Y) if sideh == "below" else max(px.get(X, -1e9), Y)
                py[Y] = min(py.get(Y, 1e9), X)
            self._chain(b, "x", sideh, sorted(px), px, x0, eh)
            self._chain(b, "y", "left", sorted(py), py, y0, x0)
        for sl in self.slots:
            if sl["axis"] == k:
                x, y = v.F[:2] @ sl["mid"]
                self._chain(b, "x", sideh, [x], {x: y}, x0, eh)
                self._chain(b, "y", "left", [y], {y: x}, y0, x0)

    def _seen(self, v, q, c):
        """Je kružnice válce v pohledu aspoň zčásti vidět?"""
        rs = {round(c.r, 4), round(c.r2 or c.r, 4)}
        if any(a[5] and abs(a[0] - q[0]) < .01 and abs(a[1] - q[1]) < .01
               and min(abs(a[2] - r) for r in rs) < .01 for a in v.arcs):
            return True
        if any(abs(a[0] - q[0]) < .01 and abs(a[1] - q[1]) < .01
               and min(abs(a[2] - r) for r in rs) < .01 for a in v.cut_arcs):
            return True
        return c.kind == "hex"

    def _find_slots(self):
        out, used = [], set()
        half = [c for c in self.m.cyls if c.kind == "cyl" and 165 < c.span < 195 and np.abs(c.axis).max() > .99999]
        for i, c in enumerate(half):
            for d in half[i + 1:]:
                if id(c) in used or id(d) in used or abs(c.r - d.r) > .01 or c.concave != d.concave \
                        or abs(c.axis @ d.axis) < .9999:
                    continue
                e = d.p - c.p; L = np.linalg.norm(e)
                if L > .05 and c.a_mid @ d.a_mid < -.99 and abs(abs(e @ c.a_mid) / L - 1) < .001 and e @ c.a_mid < 0:
                    used |= {id(c), id(d)}
                    out.append(dict(axis=int(np.argmax(np.abs(c.axis))), c=c, d=d, w=2 * c.r, L=L + 2 * c.r,
                                    mid=(c.p + d.p) / 2, dir=e / L, concave=c.concave))
        return out

    def _pitch(self, pts):
        if len(pts) < 3:
            return None
        P = np.array(pts); c = P.mean(0)
        r = np.linalg.norm(P - c, axis=1)
        if np.ptp(r) > 0.03 or r.mean() < 1:
            return None
        a = np.sort(np.arctan2(*(P - c)[:, ::-1].T))
        d = np.diff(np.r_[a, a[0] + 2 * np.pi])
        if np.ptp(d) > 0.01:
            return None
        if len(P) == 4 and abs((np.degrees(a[0]) % 90) - 45) < .1:
            return None                            # čtverec raději kótovat roztečemi
        return (float(c[0]), float(c[1]), float(r.mean()))

    def _chain(self, b, ax, side, vals, ext, start, e0):
        if not vals:
            return
        pts = [start] + vals
        i, n = 0, 0
        while i < len(pts) - 1:
            step = pts[i + 1] - pts[i]
            j = i + 1
            while j < len(pts) - 1 and abs(pts[j + 1] - pts[j] - step) < 0.03 and i > 0:
                j += 1
            if step > 0.05 and not any(d.side == side and abs(d.a - pts[i]) < .02 and abs(d.b - pts[j]) < .02 for d in b.dims):
                m = j - i
                t = fmt(step) if m == 1 else f"{m}× {fmt(step)} (={fmt(pts[j] - pts[i])})"
                a, c = (i, j) if m > 1 else (i, i + 1)
                b.dims.append(Dim(f"{b.view.name}:p{ax}:{fmt(pts[a])}-{fmt(pts[c])}", side, pts[a], pts[c],
                                  e0 if a == 0 else ext[pts[a]], ext[pts[c]], t, 1, hide=n >= 8))
                n += 1
            i = j

    def _radii(self, b, k, issec, cut):
        v = b.view
        part = [c for c in self.m.cyls if c.kind == "cyl" and abs(c.axis[k]) > .99999]
        groups, slots = defaultdict(list), defaultdict(list)
        used = {id(sl[e]) for sl in self.slots for e in "cd"}
        if not issec:
            for sl in self.slots:
                if sl["axis"] == k:
                    slots[sl["concave"], round(sl["w"], 2), round(sl["L"], 2)].append(sl)
        for (conc, w, L), g in slots.items():
            c = max((sl[e] for sl in g for e in "cd"), key=lambda c: tuple(np.round(v.F[:2] @ c.p, 1)))
            q, m = v.F[:2] @ c.p, v.F[:2] @ c.a_mid
            b.leaders.append(Leader(f"{v.name}:s:{fmt(w)}x{fmt(L)}", *q, w / 2,
                                    [(f"{len(g)}× " if len(g) > 1 else "") + ("drážka " if conc else "") +
                                     f"{fmt(w)} × {fmt(L)}"], arc=(math.atan2(m[1], m[0]),)))
        outer = max(v.w, v.h)
        for c in part:
            if id(c) in used or id(c) in self._rdone or (c.full and c.concave):
                continue
            seen = self._seen(v, v.F[:2] @ c.p, c)
            if issec and not seen:
                continue
            if not issec and not seen and cut and (cut[0] == k):
                continue                                   # ukáže ho až řez, pokud vůbec
            self._rdone.add(id(c))
            if c.full:
                if not (self._round() and abs(2 * c.r - outer) < .03):
                    groups["Ø", round(2 * c.r, 2), c.concave, seen].append(c)
            elif c.span > 190:
                groups["Ø", round(2 * c.r, 2), c.concave, seen].append(c)
            else:
                groups["R", round(c.r, 2), c.concave, seen].append(c)
        for (t, val, conc, seen), g in groups.items():
            uniq = {}
            for c in g:
                q = v.F[:2] @ c.p
                m = v.F[:2] @ c.a_mid if c.a_mid is not None else (1, 0)
                uniq[round(q[0], 1), round(q[1], 1), round(m[0], 1), round(m[1], 1)] = (q, m)
            ls = list(uniq.values())
            q, m = max(ls, key=lambda x: (round(x[0][0], 1), x[0][1]))
            b.leaders.append(Leader(f"{b.view.name}{'A' if issec else ''}:{t}{fmt(val)}:{int(conc)}:{int(seen)}", *q,
                                    val if t == "R" else val / 2,
                                    [(f"{len(ls)}× " if len(ls) > 1 else "") + f"{t}{fmt(val)}"],
                                    arc=None if t == "Ø" and g[0].full else (math.atan2(m[1], m[0]),),
                                    hide=not (seen or b.show_h) or (t == "R" and val * b.scale < .25)))

    def _levels(self, b, name, names, cut, ku, kv, su, sideh):
        """Kóty výšek stupňů, stěn a kapes z rovinných ploch."""
        v = b.view
        x0, y0, x1, y1 = v.bounds
        L = v.vis if v.cut_lines is None else np.vstack([v.vis, v.cut_lines])
        pref = {0: ["front", "top", "section"], 1: ["side", "top", "section"], 2: ["front", "side", "section"]}
        done = self._done
        for ax, vertical in ((ku, False), (kv, True)):
            if name not in pref[ax]:
                continue
            S = float(self.m.size[ax])
            lv = [t for t in self.m.levels[ax] if .05 < t[0] < S - .05]
            amax = max((t[1] for t in lv), default=1)
            sign = {t[0]: t[2] for t in lv}
            lo, hi = (y0, y1) if vertical else (x0, x1)
            base = x0 if vertical else (y0 if sideh == "below" else y1)

            def anchor(z):
                """Konec viditelné hrany v dané úrovni nejblíž ke kótě, None = není vidět."""
                c = z if vertical else su * z
                i, j = ((1, 3), (0, 2)) if vertical else ((0, 2), (1, 3))
                m = (np.abs(L[:, i[0]] - c) < .02) & (np.abs(L[:, i[1]] - c) < .02)
                if not m.any():
                    return None
                t = L[m][:, j]
                return t.min() if vertical or sideh == "below" else t.max()

            boxes = {t[0]: t[3] for t in lv}
            rest = [i for i in range(3) if i != ax]

            def facing(p, q):
                """Stojí plochy proti sobě? (opačné normály a překryv v průmětu)"""
                return any(s0 != s1 and all(min(h0[i], h1[i]) - max(l0[i], l1[i]) > .05 for i in rest)
                           for l0, h0, s0 in boxes[p] for l1, h1, s1 in boxes[q])

            cnt = 0
            for z, a, *_ in sorted(lv, key=lambda t: -t[1]):
                if (ax, z) in done or anchor(z) is None:
                    continue
                mir = next((t for t in sign if abs(t - (S - z)) < .02 and abs(t - z) > .05), None)
                done.add((ax, z))
                if mir is not None:
                    done.add((ax, mir))
                    z = min(z, mir)
                    if anchor(z) is None:
                        z = S - z if anchor(mir) is None else mir
                e = anchor(z)
                if e is None:
                    continue
                # protilehlá stěna: šířka drážky, žebra, okna nebo tloušťka stěny
                part = max((t for t in sign if t < z - .05 and facing(t, z)), default=None)
                c = z if vertical else su * z
                up = min((t for t in sign if t > z + .05 and facing(t, z)), default=None)
                if mir is not None and up is not None and abs(up - (S - z)) < .02 \
                        and anchor(up) is not None and (S - 2 * z) < .8 * S and part is None:
                    o = up
                elif part is not None and anchor(part) is not None:
                    o = part
                else:
                    o = None
                if o is not None:
                    c2 = o if vertical else su * o
                    p, q, ep, eq = (c, c2, e, anchor(o)) if c < c2 else (c2, c, anchor(o), e)
                elif c - lo <= hi - c or vertical:
                    p, q, ep, eq = lo, c, base, e
                else:
                    p, q, ep, eq = c, hi, e, base
                side = "left" if vertical else sideh
                if any(abs(d.a - p) < .02 and abs(d.b - q) < .02 and d.side == side for d in b.dims):
                    continue
                cnt += 1
                b.dims.append(Dim(f"{AXN[ax]}:{fmt(p)}-{fmt(q)}", side, p, q, ep, eq, fmt(q - p), 2,
                                  hide=bool(cnt > 6 or a < .004 * amax or (q - p) * b.scale < .3)))

    # --- rozmístění kót kolem pohledu
    def _place(self, b, H, cut):
        v, s = b.view, b.scale
        x0, y0, x1, y1 = v.bounds
        X = lambda x: (x - x0) * s
        Y = lambda y: (y - y0) * s
        w, h = v.w * s, v.h * s
        ext = [0.0, 0.0, w, h]
        P = b.prims
        gap, first, pitch = .8, H * 2.6 + 1, H * 1.0 + 3.8
        if cut:                                     # značka roviny řezu A–A
            horiz = (cut[0] == 1 and v.F[2][2] != 0)
            cw = 6
            if horiz:
                y = Y(cut[1]); pts = [(-cw, y), (w + cw, y)]; d = (0, 1)
            else:
                x = X(v.F[0][cut[0]] * cut[1]) if v.F[2][2] == 0 else X(cut[1])
                pts = [(x, -cw), (x, h + cw)]; d = (1, 0)
            (ax_, ay), (bx, by) = pts
            P.append(("line", ax_, ay, bx, by, "OSY", "rez"))
            ux, uy = (1, 0) if horiz else (0, 1)
            for (px, py), sg in ((pts[0], 1), (pts[1], -1)):
                P.append(("line", px, py, px + sg * ux * 5, py + sg * uy * 5, "REZ", "rez"))
                sx, sy = px + sg * ux * 1.5, py + sg * uy * 1.5
                P.append(("line", sx - d[0] * 7, sy - d[1] * 7, sx - d[0] * .5, sy - d[1] * .5, "KOTY", "rez"))
                _arrow(P, sx, sy, d[0], d[1], 3, "rez")
                tx, ty = (sx - sg * (H * 1.1), sy - 6) if horiz else (sx - 6, sy - sg * H * .1 + (-H if sg > 0 else 0))
                P.append(("text", tx, ty, H * 1.4, "A", "m", 0, "rez", "TEXT"))
            if horiz:
                ext[0] = min(ext[0], -cw - H * 2.2); ext[2] = max(ext[2], w + cw + H)
            else:
                ext[1] = min(ext[1], -cw - H * 1.5); ext[3] = max(ext[3], h + cw + H * 1.5)
        off0 = {"above": max(first, ext[3] - h + 4), "below": max(first, 4 - ext[1]),
                "left": max(first, 4 - ext[0]), "right": max(first, 4 + ext[2] - w)}
        for side in ("above", "below", "left", "right"):
            ds = [d for d in b.dims if d.side == side and not d.hide]
            rows = []
            vert = side in ("left", "right")
            C = Y if vert else X
            for d in sorted(ds, key=lambda d: (d.prio == 9, round(d.b - d.a, 2), d.a)):
                a, c = C(d.a), C(d.b)
                tw = text_width(d.text, H)
                inside = c - a >= tw + 2 * H * .9 + .6
                fit = c - a >= tw + .6
                edge = h if vert else w
                d.left = not inside and not fit and c + tw + 6 > edge and a - tw - 6 > 0
                span = (a, c) if inside else (a - 5, c + 5) if fit else \
                    (a - tw - 6.5, c + 5) if d.left else (a - 5, c + tw + 6.5)
                r = len(rows) if d.prio == 9 else next(
                    (i for i, row in enumerate(rows)
                     if all(span[1] <= q0 + .05 or span[0] >= q1 - .05 for q0, q1 in row)), len(rows))
                # řetězec se smí dotýkat koncovými body, ale ne texty
                if r == len(rows):
                    rows.append([])
                rows[r].append(span)
                d.mode = "in" if inside else "fit" if fit else "out"
                o = off0[side] + r * pitch + d.dy * (1 if side == "above" else 0) \
                    - d.dy * (1 if side == "below" else 0) - d.dx * (1 if side == "left" else 0) + d.dx * (1 if side == "right" else 0)
                o = max(o, 2.0)
                line = {"above": h + o, "below": -o, "left": -o, "right": w + o}[side]
                d.paper = (a, c, line, vert)
                d.e = (X(d.ea), X(d.eb)) if vert else (Y(d.ea), Y(d.eb))
                _dim(P, d, H, gap, tw)
                if vert:
                    ext[0] = min(ext[0], line - H - 1.4); ext[2] = max(ext[2], line + 2); ext[1] = min(ext[1], span[0]); ext[3] = max(ext[3], span[1])
                else:
                    ext[0] = min(ext[0], span[0]); ext[2] = max(ext[2], span[1])
                    if side == "above":
                        ext[3] = max(ext[3], line + H + 1.4)
                    else:
                        ext[1] = min(ext[1], line - 2)
        for d in b.dims:                             # šikmé kóty
            if d.side != "free" or d.hide:
                continue
            (ax_, ay), (bx, by) = [(X(x), Y(y)) for x, y in d.pts]
            for x, y in _free_dim(P, d, (ax_, ay), (bx, by), (w / 2, h / 2), H, gap):
                ext[0] = min(ext[0], x); ext[1] = min(ext[1], y); ext[2] = max(ext[2], x); ext[3] = max(ext[3], y)
        ls = [l for l in b.leaders if not l.hide]
        if ls:
            lx = max(ext[2], w) + 6
            lh = H * 1.65
            for l in ls:
                l.py = Y(l.cy)
                l.hh = lh * len(l.text)
                if l.arc and len(l.arc) == 1:
                    l.py += l.r * s * math.sin(l.arc[0])
                l.ty = l.py + (5 if l.py >= h / 2 - .5 else -5)
            ls.sort(key=lambda l: (l.ty, X(l.cx)))
            for _ in range(60):                  # rozestoupení textů
                moved = False
                for p, q in zip(ls, ls[1:]):
                    need = (p.ty + H + 1.6) - (q.ty - lh * (len(q.text) - 1) - .8)
                    if need > .01:
                        p.ty -= need / 2; q.ty += need / 2; moved = True
                if not moved:
                    break
            for l in ls:
                tw = max(text_width(t, H) for t in l.text)
                tx, ty = lx + l.dx, l.ty + l.dy
                cx, cy, r = X(l.cx), Y(l.cy), l.r * s
                right = tx + tw / 2 >= cx
                jx, jy = (tx - 1, ty) if right else (tx + tw + 1, ty)
                if l.arc:
                    a = l.arc[0]
                    ex, ey = cx + r * math.cos(a), cy + r * math.sin(a)
                    n = math.hypot(ex - jx, ey - jy) or 1
                    dx, dy = (ex - jx) / n, (ey - jy) / n
                else:
                    n = math.hypot(cx - jx, cy - jy) or 1
                    dx, dy = (cx - jx) / n, (cy - jy) / n
                    ex, ey = cx - dx * r, cy - dy * r
                _arrow(P, ex, ey, dx, dy, H * .9, l.id)
                P.append(("line", ex, ey, jx, jy, "KOTY", l.id))
                P.append(("line", jx, jy, tx + tw if right else tx, jy, "KOTY", l.id))
                for i, t in enumerate(l.text):
                    yy = ty + .9 if i == 0 else ty - H * 1.35 - (i - 1) * lh
                    P.append(("text", tx, yy, H, t, "l", 0, l.id, "TEXT"))
                ext[0] = min(ext[0], tx); ext[2] = max(ext[2], tx + tw)
                ext[1] = min(ext[1], ty - lh * (len(l.text) - 1) - 1); ext[3] = max(ext[3], ty + H + 1.5)
        if b.label:
            P.append(("text", w / 2, ext[3] + 4, H * 1.4, b.label, "m", 0, "", "TEXT"))
            ext[3] += 4 + H * 1.6
        b.ext = (-ext[0], -ext[1], ext[2] - w, ext[3] - h)      # přesahy L, D, P, N

    # --- rozvržení na list
    def _layout(self, f, s, names, cut, show_h, opt):
        W, Hh = SHEETS[f]
        H = float(opt.get("textH") or (2.5 if f.startswith("A4") else 3.5))
        self._done, self._rdone, self._custom_ok = set(), set(), set()
        for sl in self.slots:                    # boky drážek kótuje už popis drážky
            n = np.cross(np.eye(3)[sl["axis"]], sl["dir"]); i = int(np.argmax(np.abs(n)))
            if abs(n[i]) > .9999:
                self._done |= {(i, z) for z, *_ in self.m.levels[i] if abs(abs(z - sl["mid"][i]) - sl["w"] / 2) < .02}
        bl = {}
        for n in [x for x in names if x != "iso"] + (["section"] if cut else []):
            bl[n] = self._block(n, s, names, cut, show_h, opt, H)
        fx0, fy0, fx1, fy1 = 20, 10, W - 10, Hh - 10
        aw, ah = fx1 - fx0 - 8, fy1 - fy0 - 8
        tx0, ty1 = fx1 - TB_W, fy0 + TB_H
        iso = self.views["iso"]
        S_ = "section"
        variants = [
            [["front", "side", S_], ["top"]],
            [["front", "side"], ["top", S_]],
            [["front", "side"], ["top"], [S_]],
            [["front", S_], ["top", "side"]] if "side" not in bl else None,
        ]
        best = None
        for var in filter(None, variants):
            rows = [[c if c in bl else None for c in r] for r in var]
            nc = max(map(len, rows))
            rows = [r + [None] * (nc - len(r)) for r in rows]
            cols = [j for j in range(nc) if any(r[j] for r in rows)]
            rows = [[r[j] for j in cols] for r in rows if any(r)]
            for hal in ((.5, .12) if "iso" in names else (.5,)):
                r = self._try(rows, len(cols), bl, aw, ah, fx0 + 4, fy0 + 4, tx0, ty1, hal)
                if not r:
                    continue
                pos, si, q = r, s, 1.0
                if "iso" in names:
                    spot = self._iso_spot(r, bl, iso, s, (fx0 + 3, fy0 + 3, fx1 - 3, fy1 - 3), (tx0, ty1), H)
                    if not spot:
                        continue
                    pos = dict(r, iso=spot[:2]); si = spot[2]; q = min(1, si / s)
                score = q + (.1 if hal == .5 else 0)
                if best is None or score > best[0] + 1e-6:
                    best = (score, pos, si)
        if not best:
            return None
        return f, s, bl, best[1], best[2], H

    def _iso_spot(self, pos, bl, iso, s, fr, tb, H):
        """Největší měřítko izometrie, které se vejde do volného místa, a nejvolnější poloha."""
        R = [(tb[0] - 3, 0, 1e4, tb[1] + 3)]
        for n, (x, y) in pos.items():
            b = bl[n]; L, D, r, T = b.ext
            R.append((x - L - 5, y - D - 5, x + b.view.w * s + r + 5, y + b.view.h * s + T + 5))
        R = np.array(R)
        for q in (1, .5, .4, .2, .1):
            si = max((x for x in SCALES if x <= s * q * 1.01), default=None)
            if si is None:
                return None
            w, h = iso.w * si, iso.h * si + (0 if si == s else H + 3)
            if max(w, h) < 18 or w > fr[2] - fr[0] or h > fr[3] - fr[1]:
                continue
            X, Y = np.meshgrid(np.linspace(fr[0], fr[2] - w, 60), np.linspace(fr[1], fr[3] - h, 50))
            X, Y = X.ravel(), Y.ravel()
            dx = np.maximum(R[:, 0] - (X[:, None] + w), X[:, None] - R[:, 2])
            dy = np.maximum(R[:, 1] - (Y[:, None] + h), Y[:, None] - R[:, 3])
            clear = np.maximum(dx, dy).min(1)
            wall = np.minimum.reduce([X - fr[0], fr[2] - X - w, Y - fr[1], fr[3] - Y - h])
            c = np.where(clear >= 0, np.minimum(np.minimum(clear, wall), 25) + .02 * X, -1)
            i = int(np.argmax(c))
            if c[i] >= 0:
                return float(X[i]), float(Y[i]), si
        return None

    def _try(self, rows, nc, bl, aw, ah, ox, oy, tx0, ty1, hal):
        def m(n):
            b = bl[n]
            return *b.ext, b.view.w * b.scale, b.view.h * b.scale
        nr = len(rows)
        cl, cr, rb, rt = [0] * nc, [0] * nc, [0] * nr, [0] * nr
        for i, r in enumerate(rows):
            for j, n in enumerate(r):
                if n:
                    L, D, R, T, w, h = m(n)
                    cl[j] = max(cl[j], L); cr[j] = max(cr[j], w + R)
                    rb[i] = max(rb[i], D); rt[i] = max(rt[i], h + T)
        for bottom in (oy, ty1 + 3):
            hh = ah - (bottom - oy)
            sx, sy = aw - sum(cl) - sum(cr), hh - sum(rb) - sum(rt)
            if sx < 5 * (nc - 1) or sy < 5 * (nr - 1):
                continue
            gx = max(5, min(sx / (nc + 1), 20 if hal == .5 else 8))
            gy = max(5, min(sy / (nr + 1), 16))
            left = ox + max(0, sx - gx * (nc - 1)) * hal
            top = bottom + hh - max(0, sy - gy * (nr - 1)) / 2
            pos, ok, y = {}, True, top
            for i, r in enumerate(rows):
                x = left
                for j, n in enumerate(r):
                    if n:
                        L, D, R, T, w, h = m(n)
                        px, py = x + cl[j], y - rt[i]
                        pos[n] = (px, py)
                        ok &= not (px + w + R > tx0 - 2 and py - D < ty1 + 2)
                    x += cl[j] + cr[j] + gx
                y -= rt[i] + rb[i] + gy
            if ok:
                return pos
        return None

    # --- výsledný seznam prvků
    def _compose(self, f, s, bl, pos, si, H, names, cut, opt):
        W, Hh = SHEETS[f]
        P, items, vinfo = [], [], []
        for n, (ox, oy) in pos.items():
            if n == "iso":
                v, sc, sh = self.views["iso"], si, False
            else:
                v, sc, sh = bl[n].view, s, bl[n].show_h
            x0, y0 = v.bounds[:2]
            T = lambda x, y: (ox + (x - x0) * sc, oy + (y - y0) * sc)
            for poly in v.cut:
                g = affinity.affine_transform(poly, [sc, 0, 0, sc, ox - x0 * sc, oy - y0 * sc])
                P.append(("hatch", g, 2.2 if H < 3 else 3, "SRAFY"))
            lay = "ISO" if n == "iso" else "OBRYS"
            for L, l in ((v.vis, lay), (v.cut_lines if v.cut_lines is not None else [], "OBRYS")) + \
                    (((v.hid, "SKRYTE"),) if sh else ()):
                for a, b_, c, d in L:
                    P.append(("line", *T(a, b_), *T(c, d), l, ""))
            for cx, cy, r, a, b_, vis in v.arcs:
                if vis or sh:
                    P.append(("arc", *T(cx, cy), r * sc, a, b_, lay if vis else "SKRYTE", ""))
            for cx, cy, r, a, b_ in v.cut_arcs:
                P.append(("arc", *T(cx, cy), r * sc, a, b_, "OBRYS", ""))
            if n == "iso":
                if si != s:
                    P.append(("text", ox + v.w * sc / 2, oy + v.h * sc + 2.5, H, f"({scale_text(si)})", "m", 0, "", "TEXT"))
                continue
            b = bl[n]
            cen = []
            for x, y, r in b.marks:
                X, Y = T(x, y); e = r * sc + min(2.5, .8 + r * sc * .5)
                cen += [(X - e, Y, X + e, Y), (X, Y - e, X, Y + e)]
            for a, b_, c, d in b.axes:
                X0, Y0 = T(a, b_); X1, Y1 = T(c, d)
                q = math.hypot(X1 - X0, Y1 - Y0) or 1
                dx, dy = (X1 - X0) / q * 2.2, (Y1 - Y0) / q * 2.2
                cen.append((X0 - dx, Y0 - dy, X1 + dx, Y1 + dy))
            for L in _unbin({k: _union(x) for k, x in _bin(cen).items()}):
                P.append(("line", *L, "OSY" if math.dist(L[:2], L[2:]) > 14 else "STRED", ""))
            if not sh:
                for cx, cy, r in b.ghost:
                    for a in v.arcs:
                        if not a[5] and abs(a[0] - cx) < .01 and abs(a[1] - cy) < .01 and abs(a[2] - r) < .01:
                            P.append(("arc", *T(cx, cy), r * sc, a[3], a[4], "SKRYTE", ""))
            for cx, cy, r in b.pcd:
                P.append(("arc", *T(cx, cy), r * sc, 0, 360, "OSY", ""))
            for p in b.prims:
                P.append(_shift(p, ox, oy))
            for d in b.dims:
                items.append(dict(id=d.id, view=n, text=d.text, hide=bool(d.hide), kind="dim"))
            S, circ = self.snaps(b)
            vinfo.append(dict(name=n, x=ox, y=oy, x0=float(x0), y0=float(y0), scale=s, w=float(v.w), h=float(v.h),
                              snaps=S.tolist(), circles=[[*map(float, k), bool(sum(e - a for a, e in iv) > 345)] for k, iv in circ.items()]))
            for d in b.leaders:
                items.append(dict(id=d.id, view=n, text="\n".join(d.text), hide=bool(d.hide), kind="leader"))
        info = self._title(P, f, s, opt)
        warn = []
        if self.skew:
            warn.append(f"Šikmé díry ({self.skew}) nejsou okótované, doplň je ručně.")
        if not self.m.mesh.is_watertight:
            warn.append("Síť není uzavřená: hmotnost je jen orientační a řez může být neúplný.")
        nh = sum(1 for i in items if i["hide"] and i["id"] not in opt.get("ov", {}))
        if nh:
            warn.append(f"{nh} méně důležitých kót je skrytých, zapneš je v seznamu kót.")
        lost = sum(1 for c in opt.get("custom") or [] if c["id"] not in self._custom_ok)
        if lost:
            warn.append(f"Vlastní kóty, které teď nejdou nakreslit: {lost}. Pohled nebo tvar, ke kterému patří, na výkresu není.")
        info["cut"] = None if not cut else ["x", "y"][cut[0]] + f" = {fmt(cut[1])}"
        info["cutAxis"] = None if not cut else "xy"[cut[0]]
        info["cutPos"] = None if not cut else cut[1] / float(self.m.size[cut[0]])
        return Sheet(f, (W, Hh), s, P, items, warn, info, vinfo)

    def _title(self, P, f, s, opt):
        W, Hh = SHEETS[f]
        m = opt.get("meta", {})
        L = lambda a, b, c, d, l="RAMECEK": P.append(("line", a, b, c, d, l, ""))
        def box(a, b, c, d, l="RAMECEK"):
            L(a, b, c, b, l); L(c, b, c, d, l); L(c, d, a, d, l); L(a, d, a, b, l)
        T = lambda x, y, h, t, an="l", r=0: P.append(("text", x, y, h, t, an, r, "", "TEXT"))
        def fit(x, y, h, t, wmax, an="l"):
            t = str(t); tw = text_width(t, h)
            T(x, y, h * min(1, wmax / tw) if tw else h, t, an)
        x0, y0, x1, y1 = 20, 10, W - 10, Hh - 10
        box(x0, y0, x1, y1)
        cx, cy = (W) / 2, Hh / 2
        for a in ((cx, y1 - 4, cx, Hh - 3), (cx, 3, cx, y0), (x1 - 4, cy, W - 3, cy), (3 + 10, cy, x0 + 4, cy)):
            L(*a)
        if not f.startswith("A4"):
            box(15, 5, W - 5, Hh - 5, "KOTY")
            nx, ny = max(2, round(W / 50 / 2) * 2), max(2, round(Hh / 50 / 2) * 2)
            for i in range(nx):
                a = x0 + (x1 - x0) * i / nx; mid = x0 + (x1 - x0) * (i + .5) / nx
                for yy in (5, y1):
                    if i:
                        L(a, yy, a, yy + 5, "KOTY")
                    T(mid, yy + 1.4, 2.2, str(i + 1), "m")
            for i in range(ny):
                a = y1 - (y1 - y0) * i / ny; mid = y1 - (y1 - y0) * (i + .5) / ny
                for xx in (15, x1):
                    if i:
                        L(xx, a, xx + 5, a, "KOTY")
                    T(xx + 2.5, mid - 1.1, 2.2, "ABCDEFGHJK"[i], "m")
        # razítko 180 × 40
        X, Y = x1 - TB_W, y0
        box(X, Y, x1, Y + TB_H)
        thin = "KOTY"
        for r in (10, 20, 30):
            L(X, Y + r, X + 118, Y + r, thin)
        L(X + 118, Y, X + 118, Y + TB_H)
        for r in (12, 24):
            L(X + 118, Y + r, x1, Y + r, thin)
        mat = m.get("material") or "PLA"
        dens = DENSITY.get(mat, 1.24)
        mesh = self.m.mesh
        vol = abs(float(mesh.volume)) / 1000
        try:
            walls, infill = int(m.get("walls") or 3), float(m.get("infill") or 20)
        except (TypeError, ValueError):
            walls, infill = 3, 20.0
        shell = min(vol, float(mesh.area) * walls * .45 / 1000)
        mass = dens * (shell + (vol - shell) * infill / 100)
        def cell(cx_, cy_, w, lab, val, h=2.5):
            T(cx_ + 1.2, cy_ + 7.2, 1.6, lab)
            fit(cx_ + 1.2, cy_ + 2, h, val, w - 2.4)
        cells = [
            [(40, "Materiál", mat), (38, "Hmotnost (odhad)", f"{fmt(round(mass, 1))} g"), (40, "Obecná tolerance", m.get("tol") or "±0,2 mm")],
            [(40, "Vrstva", m.get("layer") or "0,2 mm"), (38, "Stěny / výplň", f"{walls} / {fmt(infill)} %"),
             (40, "Podpěry", m.get("supports") or "–")],
            [(40, "Kreslil", m.get("author") or ""), (38, "Datum", m.get("date") or date.today().strftime("%d.%m.%Y")),
             (40, "Rozměry", "mm")],
            [(40, "Formát", f.replace("-V", "")), (38, "List", "1 / 1"), (40, "Revize", m.get("rev") or "A")],
        ]
        for i, row in enumerate(cells):
            a, yb = X, Y + 30 - 10 * i
            for j, (w, lab, val) in enumerate(row):
                cell(a, yb, w, lab, val); a += w
                if j < 2:
                    L(a, yb, a, yb + 10, thin)
        R = X + 118
        T(R + 1.2, Y + 37.2, 1.6, "Název")
        fit(R + 1.2, Y + 28.5, 4.5, m.get("title") or "Díl", 59.5)
        T(R + 1.2, Y + 21.2, 1.6, "Číslo výkresu")
        fit(R + 1.2, Y + 14.5, 3.5, m.get("number") or "–", 59.5)
        L(R + 31, Y, R + 31, Y + 12, thin)
        T(R + 1.2, Y + 9.2, 1.6, "Měřítko")
        T(R + 1.2, Y + 2.5, 4, scale_text(s))
        # značka promítání v 1. kvadrantu
        q, r = R + 40, Y + 6
        for a in ((q - 5, r - 1.75, q - 5, r + 1.75), (q + 2, r - 3.5, q + 2, r + 3.5),
                  (q - 5, r + 1.75, q + 2, r + 3.5), (q - 5, r - 1.75, q + 2, r - 3.5)):
            P.append(("line", *a, "ISO", ""))
        P.append(("arc", q + 11, r, 3.5, 0, 360, "ISO", "")); P.append(("arc", q + 11, r, 1.75, 0, 360, "ISO", ""))
        L(q - 6.5, r, q + 3.5, r, "OSY"); L(q + 6.2, r, q + 15.8, r, "OSY"); L(q + 11, r - 4.8, q + 11, r + 4.8, "OSY")
        return dict(volume=round(vol, 2), mass=round(mass, 1), size=[round(float(a), 2) for a in self.m.size])


def _shift(p, ox, oy):
    k = p[0]
    if k == "line":
        return (k, p[1] + ox, p[2] + oy, p[3] + ox, p[4] + oy, *p[5:])
    if k in ("text", "arc"):
        return (k, p[1] + ox, p[2] + oy, *p[3:])
    if k == "fill":
        return (k, [(x + ox, y + oy) for x, y in p[1]], *p[2:])
    if k == "dim":
        return (k, [(x + ox, y + oy) for x, y in p[1]], *p[2:])
    return p


def _arrow(P, x, y, dx, dy, L, id_):
    b = L * .17
    P.append(("fill", [(x, y), (x - dx * L - dy * b, y - dy * L + dx * b), (x - dx * L + dy * b, y - dy * L - dx * b)],
              "KOTY", id_))


def _dim(P, d, H, gap, tw):
    """Lineární kóta. Prvek 'dim' na začátku slouží DXF exportu jako skutečná kóta."""
    a, c, ln, vert = d.paper
    q = (lambda t, n: (n, t)) if vert else (lambda t, n: (t, n))
    P.append(("dim", [q(a, d.e[0]), q(c, d.e[1]), q(a, ln)], 90 if vert else 0, d.text, d.id))
    for t, e in ((a, d.e[0]), (c, d.e[1])):
        sg = 1 if ln > e else -1
        P.append(("line", *q(t, e + sg * gap), *q(t, ln + sg * 1.5), "KOTY", d.id))
    A = H * .9
    u = (0, 1) if vert else (1, 0)
    if d.mode == "in":
        P.append(("line", *q(a, ln), *q(c, ln), "KOTY", d.id))
        _arrow(P, *q(a, ln), -u[0], -u[1], A, d.id); _arrow(P, *q(c, ln), u[0], u[1], A, d.id)
        t = (a + c) / 2
    else:
        out = d.mode == "out"
        P.append(("line", *q(a - (tw + 5.5 if out and d.left else 5), ln),
                  *q(c + (tw + 5.5 if out and not d.left else 5), ln), "KOTY", d.id))
        _arrow(P, *q(a, ln), u[0], u[1], A, d.id); _arrow(P, *q(c, ln), -u[0], -u[1], A, d.id)
        t = (a + c) / 2 if not out else a - 4.5 - tw / 2 if d.left else c + 4.5 + tw / 2
    x, y = q(t, ln - .9 if vert else ln + .9)
    P.append(("text", x, y, H, d.text, "m", 90 if vert else 0, d.id, "TEXT"))


def _free_dim(P, d, a, c, mid, H, gap):
    """Šikmá kóta: měří přímou vzdálenost dvou bodů. Vrací body pro obrys pohledu."""
    L = math.dist(a, c)
    u = ((c[0] - a[0]) / L, (c[1] - a[1]) / L)
    n = (-u[1], u[0])
    if (a[0] + c[0] - 2 * mid[0]) * n[0] + (a[1] + c[1] - 2 * mid[1]) * n[1] < 0:
        n = (-n[0], -n[1])                            # ven z obrysu
    o = H * 2.6 + 1 + d.dx * n[0] + d.dy * n[1]
    sg = 1 if o >= 0 else -1
    at = lambda p, t, k=0.0: (p[0] + n[0] * t + u[0] * k, p[1] + n[1] * t + u[1] * k)
    A, C = at(a, o), at(c, o)
    ang = math.degrees(math.atan2(u[1], u[0]))
    P.append(("dim", [a, c, A], ang, d.text, d.id))
    for p in (a, c):
        P.append(("line", *at(p, sg * gap), *at(p, o + sg * 1.5), "KOTY", d.id))
    tw, S = text_width(d.text, H), H * .9
    inside = L >= tw + 2 * S + .6
    k = 0 if inside else 5
    P.append(("line", *at(a, o, -k), *at(c, o, k), "KOTY", d.id))
    f = 1 if inside else -1
    _arrow(P, *A, -f * u[0], -f * u[1], S, d.id); _arrow(P, *C, f * u[0], f * u[1], S, d.id)
    rot = (ang + 90) % 180 - 90                       # text čitelný zdola nebo zprava
    if rot <= -89.9:
        rot = 90
    r = math.radians(rot)
    m = ((A[0] + C[0]) / 2 - math.sin(r) * .9, (A[1] + C[1]) / 2 + math.cos(r) * .9)
    P.append(("text", *m, H, d.text, "m", rot, d.id, "TEXT"))
    top = (m[0] - math.sin(r) * (H + 1), m[1] + math.cos(r) * (H + 1))
    half = (math.cos(r) * tw / 2, math.sin(r) * tw / 2)
    return [at(a, o + sg * 1.5, -k), at(c, o + sg * 1.5, k)] + \
        [(q[0] + e * half[0], q[1] + e * half[1]) for q in (m, top) for e in (-1, 1)]
