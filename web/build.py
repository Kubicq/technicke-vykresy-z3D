"""Sestaví statickou webovou verzi do složky dist: python web/build.py"""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dist"
PACKAGES = ["numpy", "shapely", "lxml", "pillow", "fonttools", "pyparsing",
            "typing-extensions", "charset-normalizer"]                 # součást Pyodide
WHEELS = ["trimesh==5.2.6", "reportlab==5.2.0", "ezdxf==1.4.5", "networkx==3.6.1"]

shutil.rmtree(OUT, ignore_errors=True)
(OUT / "wheels").mkdir(parents=True)
subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--no-deps", "--only-binary=:all:", "--platform", "any",
                "--python-version", "3.14", "-d", str(OUT / "wheels"), *WHEELS], check=True)
(OUT / "balicky.json").write_text(json.dumps(dict(
    packages=PACKAGES, wheels=sorted(p.name for p in (OUT / "wheels").iterdir()))))
with zipfile.ZipFile(OUT / "vykres.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in [*(ROOT / "vykres").glob("*.py"), *(ROOT / "vykres/pismo").iterdir()]:
        if p.name not in ("app.py", "__main__.py"):
            z.write(p, p.relative_to(ROOT).as_posix())
for f in ("backend.js", "worker.js"):
    shutil.copy(ROOT / "web" / f, OUT)
for f in ("Barlow-Regular.ttf", "Barlow-OFL.txt"):
    shutil.copy(ROOT / "vykres/pismo" / f, OUT)

html = (ROOT / "vykres/static/index.html").read_text(encoding="utf-8")
for a, b in [
    ("<!--web-->", '<style>@font-face{font-family:Barlow;src:url(Barlow-Regular.ttf)}</style>'),
    ("font:14px/1.4 Bahnschrift,", "font:14px/1.4 Barlow,"),
    ("<script>\nconst $=", '<script src="backend.js"></script>\n<script>\nconst $='),
]:
    assert html.count(a) == 1, a
    html = html.replace(a, b)
(OUT / "index.html").write_text(html, encoding="utf-8")
print("Hotovo:", OUT, f"{sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) / 1e6:.1f} MB")
