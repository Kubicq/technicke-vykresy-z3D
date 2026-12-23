"""Výstupy: SVG náhled, vektorové PDF a DXF ve vrstvách se skutečnými kótami."""
from __future__ import annotations
from html import escape
import io
import math
import numpy as np
from shapely.geometry import LineString
from .fonts import CAP, FAMILY, FILE, text_width
from .sheet import Sheet

# vrstva: (tloušťka mm, čárkování mm, barva ACI)
LAYERS = {
    "OBRYS": (.5, None, 7), "ISO": (.35, None, 7), "SKRYTE": (.25, (2.6, 1.2), 8),
    "OSY": (.18, (7, 1.2, .8, 1.2), 1), "STRED": (.18, None, 1), "KOTY": (.18, None, 5), "SRAFY": (.13, None, 9),
    "RAMECEK": (.5, None, 7), "REZ": (.7, None, 7), "TEXT": (.18, None, 7),
}


def hatch_lines(poly, sp):
    x0, y0, x1, y1 = poly.bounds
    d = sp * math.sqrt(2)
    out = []
    for i in range(math.floor((y0 - x1) / d), math.ceil((y1 - x0) / d) + 1):
        c = i * d                                    # společný počátek = navazující šrafy
        g = poly.intersection(LineString([(x0 - 1, x0 - 1 + c), (x1 + 1, x1 + 1 + c)]))
        for s in getattr(g, "geoms", [g]):
            if s.geom_type == "LineString" and s.length > .15:
                (a, b), (e, f) = s.coords[0], s.coords[-1]
                out.append((a, b, e, f))
    return out


def mask(p):
    """Bílý podklad pod textem kóty, aby ho nepřeškrtly pomocné čáry."""
    _, x, y, h, t, an, rot, *_ = p
    w = text_width(t, h)
    a = -w / 2 if an == "m" else 0
    return a - .3, -.45, w + .6, h + .8


def svg(sh: Sheet) -> str:
    W, H = sh.size
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="{FAMILY}, Arial, sans-serif">'
         f'<rect width="{W}" height="{H}" fill="#fff"/>']
    n = lambda v: f"{v:.3f}".rstrip("0").rstrip(".")
    groups, order, texts = {}, [], []
    def put(i, s):
        if i not in groups:
            groups[i] = []; order.append(i)
        groups[i].append(s)
    def st(l):
        w, da, _ = LAYERS[l]
        return f'stroke="#111" stroke-width="{w}" fill="none"' + (f' stroke-dasharray="{" ".join(map(str, da))}"' if da else "") + \
            ' stroke-linecap="' + ("butt" if da else "round") + '"'
    paths = {}
    for p in sh.prims:
        k = p[0]
        if k == "line":
            paths.setdefault((p[6], p[5]), []).append(f"M{n(p[1])} {n(H - p[2])}L{n(p[3])} {n(H - p[4])}")
        elif k == "arc":
            _, cx, cy, r, a, b, l, i = p
            if b - a >= 359.9:
                d = f"M{n(cx + r)} {n(H - cy)}a{n(r)} {n(r)} 0 1 0 {n(-2 * r)} 0a{n(r)} {n(r)} 0 1 0 {n(2 * r)} 0"
            else:
                q = [(cx + r * math.cos(math.radians(t)), H - cy - r * math.sin(math.radians(t))) for t in (a, b)]
                d = f"M{n(q[0][0])} {n(q[0][1])}A{n(r)} {n(r)} 0 {int(b - a > 180)} 0 {n(q[1][0])} {n(q[1][1])}"
            paths.setdefault((i, l), []).append(d)
        elif k == "hatch":
            for a, b, c, d in hatch_lines(p[1], p[2]):
                paths.setdefault(("", p[3]), []).append(f"M{n(a)} {n(H - b)}L{n(c)} {n(H - d)}")
        elif k == "fill":
            put(p[3], '<path d="M' + "L".join(f"{n(x)} {n(H - y)}" for x, y in p[1]) + 'Z" fill="#111"/>')
        elif k == "text":
            _, x, y, h, t, an, rot, i, _l = p
            tr = f' transform="rotate({-rot} {n(x)} {n(H - y)})"' if rot else ""
            bg = ""
            if i:
                a, b, w, g = mask(p)
                bg = f'<rect x="{n(x + a)}" y="{n(H - y - b - g)}" width="{n(w)}" height="{n(g)}" fill="#fff"{tr}/>'
            texts.append((i, bg + f'<text x="{n(x)}" y="{n(H - y)}" font-size="{n(h / CAP)}" fill="#111"'
                   f' text-anchor="{"middle" if an == "m" else "start"}"{tr}>{escape(t)}</text>'))
    for (i, l), d in paths.items():
        put(i, f'<path d="{"".join(d)}" {st(l)}/>')
    for i in order:
        body = "".join(groups[i])
        o.append(f'<g class="it" data-id="{escape(i, True)}">{body}</g>' if i and i != "rez" else body)
    o += [f'<g class="it" data-id="{escape(i, True)}">{t}</g>' if i and i != "rez" else t for i, t in texts]
    return "".join(o) + "</svg>"


def pdf(sh: Sheet, title="Výkres") -> bytes:
    from reportlab.pdfgen import canvas
    mm = 72 / 25.4
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(sh.size[0] * mm, sh.size[1] * mm))
    c.setTitle(title)
    c.scale(mm, mm)
    def pen(l):
        w, da, _ = LAYERS[l]
        c.setLineWidth(w); c.setDash(*([list(da), 0] if da else [[], 0])); c.setLineCap(0 if da else 1)
    c.setLineJoin(1)
    for p in sorted(sh.prims, key=lambda p: p[0] == "text"):
        k = p[0]
        if k == "line":
            pen(p[5]); c.line(*p[1:5])
        elif k == "arc":
            _, x, y, r, a, b, l, _i = p
            pen(l)
            if b - a >= 359.9:
                c.circle(x, y, r)
            else:
                c.arc(x - r, y - r, x + r, y + r, a, b - a)
        elif k == "hatch":
            pen(p[3])
            for q in hatch_lines(p[1], p[2]):
                c.line(*q)
        elif k == "fill":
            q = c.beginPath(); q.moveTo(*p[1][0])
            for t in p[1][1:]:
                q.lineTo(*t)
            q.close(); c.drawPath(q, stroke=0, fill=1)
        elif k == "text":
            _, x, y, h, t, an, rot, *_ = p
            c.saveState(); c.translate(x, y); c.rotate(rot)
            if p[7]:
                c.setFillGray(1); c.rect(*mask(p), stroke=0, fill=1); c.setFillGray(0)
            c.setFont("Vykres", h / CAP)
            (c.drawCentredString if an == "m" else c.drawString)(0, 0, t)
            c.restoreState()
    c.save()
    return buf.getvalue()


def dxf(sh: Sheet) -> bytes:
    import ezdxf
    from ezdxf.enums import TextEntityAlignment as TA
    doc = ezdxf.new("R2010", setup=True)
    doc.units = 4
    doc.header["$LTSCALE"] = 1
    doc.styles.add("VYKRES", font="bahnschrift.ttf")    # CAD bere písmo z počítače, kde se soubor otevře
    for l, (w, da, col) in LAYERS.items():
        lt = "Continuous"
        if da:
            lt = "V_" + l
            pat = [sum(da)] + [v if i % 2 == 0 else -v for i, v in enumerate(da)]
            doc.linetypes.add(lt, pattern=pat)
        doc.layers.add(l, color=col, linetype=lt, lineweight=min((13, 18, 25, 35, 50, 70), key=lambda q: abs(q - w * 100)))
    H = next((p[3] for p in sh.prims if p[0] == "text" and p[7]), 2.5)
    ds = doc.dimstyles.duplicate_entry("Standard", "VYKRES")
    for k, v in dict(dimtxt=H, dimasz=H * .9, dimexo=.8, dimexe=1.5, dimgap=.9, dimtad=1, dimlfac=1 / sh.scale,
                     dimdec=2, dimzin=8, dimdsep=ord(","), dimtxsty="VYKRES", dimscale=1, dimtih=0, dimtoh=0,
                     dimblk="", dimtix=0, dimtfill=1).items():
        ds.set_dxf_attrib(k, v)
    ms = doc.modelspace()
    native = {p[4] for p in sh.prims if p[0] == "dim"}
    for p in sh.prims:
        k = p[0]
        if k == "dim":
            _, (a, b, base), ang, text, _i = p
            t = math.radians(ang)
            meas = abs((b[0] - a[0]) * math.cos(t) + (b[1] - a[1]) * math.sin(t)) / sh.scale
            plain = f"{meas:.2f}".rstrip("0").rstrip(".").replace(".", ",")
            t = "<>" if text == plain else text.replace("Ø", "%%c").replace("±", "%%p")
            ms.add_linear_dim(base=base, p1=a, p2=b, angle=ang, text=t, dimstyle="VYKRES",
                              dxfattribs={"layer": "KOTY"}).render()
        elif k == "line" and p[6] not in native:
            ms.add_line(p[1:3], p[3:5], dxfattribs={"layer": p[5]})
        elif k == "arc":
            _, x, y, r, a, b, l, _i = p
            if b - a >= 359.9:
                ms.add_circle((x, y), r, dxfattribs={"layer": l})
            else:
                ms.add_arc((x, y), r, a % 360, b % 360, dxfattribs={"layer": l})
        elif k == "hatch":
            h = ms.add_hatch(dxfattribs={"layer": p[3]})
            h.set_pattern_fill("ANSI31", scale=p[2] / 3.175)
            h.paths.add_polyline_path(list(p[1].exterior.coords)[:-1], is_closed=True, flags=1)
            for r in p[1].interiors:
                h.paths.add_polyline_path(list(r.coords)[:-1], is_closed=True, flags=16)
        elif k == "fill" and p[3] not in native:
            q = list(p[1]); ms.add_solid([q[0], q[1], q[2], q[2]], dxfattribs={"layer": p[2]})
        elif k == "text" and p[7] not in native:
            _, x, y, h, t, an, rot, _i, l = p
            ms.add_text(t.replace("Ø", "%%c").replace("±", "%%p"), height=h, rotation=rot,
                        dxfattribs={"layer": l, "style": "VYKRES"}).set_placement(
                (x, y), align=TA.CENTER if an == "m" else TA.LEFT)
    doc.set_modelspace_vport(height=sh.size[1] * 1.1, center=(sh.size[0] / 2, sh.size[1] / 2))
    s = io.StringIO(); doc.write(s)
    return s.getvalue().encode("utf-8")
