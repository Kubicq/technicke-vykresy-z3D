// Spustí Python (Pyodide) a stejný výpočet, jaký používá místní verze.
import { loadPyodide } from 'https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs';
const OCCT = 'https://cdn.jsdelivr.net/npm/occt-import-js@0.0.23/dist/';
const say = progress => postMessage({ progress });
let py, occt;

const ready = (async () => {
  postMessage({ boot: 'Aplikace se ještě stahuje (poprvé asi 20 MB). Soubor už ale můžeš vybrat.' });
  py = await loadPyodide();
  const { packages, wheels } = await (await fetch('balicky.json?v=VERZE')).json();
  await py.loadPackage([...packages, ...wheels.map(w => new URL('wheels/' + w, self.location).href)]);
  py.unpackArchive(await (await fetch('vykres.zip?v=VERZE')).arrayBuffer(), 'zip');
  py.runPython(`
import json
from pathlib import Path
import numpy as np
from vykres import api
from vykres.geometry import from_triangles

def _call(url, body, name, step):
    try:
        if url == "/api/config":
            out = api.config()
        elif url == "/api/model":
            ext, stem = api.check_name(name), Path(name).stem
            if step is not None:
                v, f = (np.asarray(x.to_py()) for x in step)
                out = api.add(None, stem, lambda _: from_triangles(v.reshape(-1, 3).astype(float), f.reshape(-1, 3).astype(int)))
            else:
                out = api.add("/tmp/model" + ext, stem)
        elif url == "/api/draw":
            out = api.draw(json.loads(body))
        else:
            data, mime, _ = api.export_file(url.rsplit("/", 1)[-1], json.loads(body))
            return 200, mime, data
        return 200, "application/json", json.dumps(out).encode()
    except api.Bad as e:
        return 400, "application/json", json.dumps({"error": str(e)}).encode()
`);
})();

async function step(buf) {
  if (!occt) {
    say('Načítám podporu formátu STEP…');
    const r = await fetch(OCCT + 'occt-import-js.js');
    if (!r.ok) throw Error('Podporu formátu STEP se nepodařilo stáhnout.');
    occt = await new Function(await r.text() + ';return occtimportjs')()({ locateFile: f => OCCT + f });
  }
  const r = occt.ReadStepFile(new Uint8Array(buf), { linearUnit: 'millimeter', linearDeflectionType: 'bounding_box_ratio', linearDeflection: 0.002, angularDeflection: 0.09 });
  if (!r.success) throw Error('Soubor STEP se nepodařilo načíst.');
  const v = [], f = [];
  for (const m of r.meshes) {
    const o = v.length / 3;
    for (const x of m.attributes.position.array) v.push(x);
    for (const i of m.index.array) f.push(i + o);
  }
  return [new Float64Array(v), new Int32Array(f)];
}

async function run(d) {
  let tri;
  if (d.file) {
    const ext = (d.name.match(/\.[^.]+$/) || [''])[0].toLowerCase();
    if (ext == '.step' || ext == '.stp') tri = await step(d.file);
    else py.FS.writeFile('/tmp/model' + ext, new Uint8Array(d.file));
  }
  const r = py.globals.get('_call')(d.url, d.json, d.name, tri);
  const [status, type, data] = [r.get(0), r.get(1), r.get(2)], body = data.toJs();
  data.destroy(); r.destroy();
  return { status, type, body };
}

let queue = ready.catch(e => { console.error(e); postMessage({ fatal: 'Výpočet se nepodařilo stáhnout. Zkontroluj připojení a obnov stránku.' }); });
onmessage = ({ data: d }) => {
  queue = queue.then(async () => {
    let r;
    try { r = await run(d); if (d.url == '/api/config') postMessage({ boot: '' }); }
    catch (e) {
      console.error(e);
      const t = /memory/i.test(e.message) ? 'Model je na prohlížeč moc velký.' : e.type ? 'Při výpočtu nastala chyba.' : e.message;
      r = { status: 500, type: 'application/json', body: new TextEncoder().encode(JSON.stringify({ error: t })) };
    }
    postMessage({ n: d.n, ...r }, [r.body.buffer]);
  });
};
