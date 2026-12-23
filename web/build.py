"""Sestaví statickou webovou verzi do složky dist: python web/build.py"""
from pathlib import Path
import hashlib
import json
import os
import re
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
# Verze v adresách: po nasazení si prohlížeč nesmí vzít část souborů ze staré mezipaměti.
src = [ROOT / "web/backend.js", ROOT / "web/worker.js", ROOT / "web/build.py", *sorted((ROOT / "vykres").glob("*.py"))]
ver = hashlib.sha256(b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in src)).hexdigest()[:10]
for f in ("backend.js", "worker.js"):
    t = (ROOT / "web" / f).read_text(encoding="utf-8")
    assert "?v=VERZE" in t
    (OUT / f).write_text(t.replace("?v=VERZE", "?v=" + ver), encoding="utf-8")
for f in ("Barlow-Regular.ttf", "Barlow-OFL.txt"):
    shutil.copy(ROOT / "vykres/pismo" / f, OUT)

html = (ROOT / "vykres/static/index.html").read_text(encoding="utf-8")
for a, b in [
    ("<!--web-->", '<style>@font-face{font-family:Barlow;src:url(Barlow-Regular.ttf)}</style>'),
    ("font:14px/1.4 Bahnschrift,", "font:14px/1.4 Barlow,"),
    ("<script>\nconst $=", f'<script src="backend.js?v={ver}"></script>\n<script>\nconst $='),
]:
    assert html.count(a) == 1, a
    html = html.replace(a, b)
# Počítadlo návštěv: jen obrázek s adresou stránky a odkud návštěvník přišel, žádný cizí skript ani cookies.
gc = os.environ.get("GOATCOUNTER", "").strip()
if gc:
    assert re.fullmatch(r"[a-z0-9-]+", gc), "GOATCOUNTER má být jen název účtu, např. vykresy"
    html = html.replace("</body>", f"""<script>
new Image().src = 'https://{gc}.goatcounter.com/count?' + new URLSearchParams({{p: '/vykresy', t: document.title, r: document.referrer, rnd: Math.random().toString(36).slice(2)}});
</script></body>""")
(OUT / "index.html").write_text(html, encoding="utf-8")
print("Hotovo:", OUT, f"{sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) / 1e6:.1f} MB")
