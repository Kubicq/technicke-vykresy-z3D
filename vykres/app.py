"""Místní webová aplikace: python -m vykres.app"""
from __future__ import annotations
from pathlib import Path
from urllib.parse import quote
import sys
import tempfile
import threading
import webbrowser
from flask import Flask, Response, jsonify, request, send_from_directory
from . import api

PORT = 8765
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024
app.config["TRUSTED_HOSTS"] = ["127.0.0.1", "localhost"]
app.json.sort_keys = False       # materiály v zadaném pořadí


@app.errorhandler(api.Bad)
def _bad(e):
    return jsonify(error=str(e)), 400


@app.get("/")
def index():
    return send_from_directory(Path(__file__).parent / "static", "index.html")


@app.get("/api/config")
def config():
    return jsonify(api.config())


@app.post("/api/model")
def upload():
    f = request.files.get("file")
    if not f or not f.filename:
        raise api.Bad("Nebyl vybrán žádný soubor.")
    ext = api.check_name(f.filename)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / ("model" + ext)
        f.save(p)
        return jsonify(api.add(p, Path(f.filename).stem))


@app.post("/api/draw")
def draw():
    return jsonify(api.draw(request.get_json()))


@app.post("/api/export/<kind>")
def exp(kind):
    data, mime, name = api.export_file(kind, request.get_json())
    return Response(data, mimetype=mime, headers={
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}"})


def main():
    if "--no-browser" not in sys.argv:
        threading.Timer(1, lambda: webbrowser.open(f"http://127.0.0.1:{PORT}")).start()
    print(f"Výkresy běží na http://127.0.0.1:{PORT}  (ukončíš zavřením okna nebo Ctrl+C)")
    app.run("127.0.0.1", PORT, threaded=True)


if __name__ == "__main__":
    main()
