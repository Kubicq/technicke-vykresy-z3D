"""Rozhraní mezi webovou stránkou a výpočtem. Používá ho místní server i verze v prohlížeči."""
from __future__ import annotations
from collections import OrderedDict
from pathlib import Path
import logging
import math
import threading
import uuid
from . import export
from .geometry import MESH_EXT, STEP_EXT, UPS, load, orient
from .sheet import DENSITY, SCALES, SHEETS, Drawing, scale_text

MODELS: OrderedDict[str, dict] = OrderedDict()
LOCK = threading.Lock()


class Bad(Exception):
    """Chyba, kterou má vidět uživatel."""


def config():
    return dict(sheets=[s for s in SHEETS], scales=[dict(v=s, t=scale_text(s)) for s in SCALES],
                materials=list(DENSITY), ups=list(UPS))


def check_name(filename):
    ext = Path(filename).suffix.lower()
    if ext not in MESH_EXT | STEP_EXT:
        raise Bad(f"Formát {ext or '(bez přípony)'} neumím. Použij STEP, STL, 3MF nebo OBJ.")
    return ext


def add(path, name, loader=load):
    try:
        raw = loader(path)
    except Exception as e:
        logging.getLogger("vykres").exception("načtení modelu")
        raise Bad(f"Soubor se nepodařilo načíst: {e}")
    key = uuid.uuid4().hex
    with LOCK:
        MODELS[key] = dict(raw=raw, draw={}, name=name)
        while len(MODELS) > 6:
            MODELS.popitem(last=False)
    return dict(id=key, name=name, source=raw.source, faces=len(raw.mesh.faces))


def _custom(raw):
    """Ověří ruční kóty z prohlížeče a převede je na čisté hodnoty."""
    out = []
    for c in (raw if isinstance(raw, list) else [])[:200]:
        try:
            t = c["type"]
            if t not in ("h", "v", "a", "d", "note") or not str(c["id"]).startswith("vlastni:"):
                raise ValueError
            pt = lambda k: [float(c[k][0]), float(c[k][1])]
            e = dict(id=str(c["id"])[:60], type=t, view=str(c["view"]), p=pt("p"), up=c["up"], rot=c["rot"])
            if t in "hva":
                e["q"] = pt("q")
            if t == "d":
                e["r"] = float(c["r"])
            if not all(math.isfinite(x) for x in e["p"] + e.get("q", []) + [e.get("r", 0)]):
                raise ValueError
            out.append(e)
        except (KeyError, TypeError, ValueError, IndexError):
            raise Bad("Vlastní kóta má neplatná data.")
    return out


def _sheet(d):
    m = MODELS.get(d.get("id"))
    if not m:
        raise Bad("Model už není v paměti, nahraj ho prosím znovu.")
    o = d.get("opt") or {}
    up = o.get("up") if o.get("up") in UPS else "+Z"
    o["up"], o["custom"] = up, _custom(o.get("custom"))
    rot = o.get("rot") if o.get("rot") in (0, 90, 180, 270) else None
    with LOCK:
        if (up, rot) not in m["draw"]:
            if len(m["draw"]) > 3:
                m["draw"].clear()
            m["draw"][up, rot] = Drawing(orient(m["raw"], up, rot))
        dr = m["draw"][up, rot]
        try:
            return dr.build(o), m, dr
        except ValueError as e:
            raise Bad(str(e))


def draw(d):
    sh, _, dr = _sheet(d)
    return dict(svg=export.svg(sh), items=sh.items, warnings=sh.warnings, info=sh.info, views=sh.views,
                sheet=sh.fmt, scale=scale_text(sh.scale), rot=dr.m.rot)


def export_file(kind, d):
    """Vrací (data, typ, název souboru)."""
    if kind not in ("pdf", "dxf", "svg"):
        raise Bad("Neznámý formát.")
    sh, m, _ = _sheet(d)
    title = (d.get("opt") or {}).get("meta", {}).get("title") or m["name"]
    data, mime = {"pdf": lambda: (export.pdf(sh, title), "application/pdf"),
                  "dxf": lambda: (export.dxf(sh), "application/dxf"),
                  "svg": lambda: (export.svg(sh).encode(), "image/svg+xml")}[kind]()
    return data, mime, f"{m['name']}.{kind}"
