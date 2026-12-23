"""Příkazová řádka: python -m vykres model.stl [-o slozka] [--sheet A4] ..."""
import argparse
from pathlib import Path
from . import export
from .geometry import load, orient
from .sheet import Drawing


def main():
    a = argparse.ArgumentParser(prog="vykres", description="Technický výkres z 3D modelu")
    a.add_argument("model", nargs="+")
    a.add_argument("-o", "--out", default="out")
    a.add_argument("--sheet", default="auto")
    a.add_argument("--scale", default="auto")
    a.add_argument("--up", default="+Z")
    a.add_argument("--rot", type=int, default=None)
    a.add_argument("--section", default="auto", choices=["auto", "none", "x", "y"])
    a.add_argument("--material", default="PLA")
    n = a.parse_args()
    out = Path(n.out); out.mkdir(parents=True, exist_ok=True)
    for f in map(Path, n.model):
        sh = Drawing(orient(load(f), n.up, n.rot)).build(dict(
            sheet=n.sheet, scale=n.scale, section=n.section, meta=dict(title=f.stem.replace("_", " "), material=n.material)))
        (out / f"{f.stem}.pdf").write_bytes(export.pdf(sh, f.stem))
        (out / f"{f.stem}.dxf").write_bytes(export.dxf(sh))
        print(f"{f.name}: {sh.fmt}, {sh.scale:g}:1, {len(sh.items)} kót", *sh.warnings, sep="\n  ")


if __name__ == "__main__":
    main()
