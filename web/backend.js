// Webová verze: místo volání místního serveru počítá ve workeru přímo v prohlížeči.
(() => {
  const w = new Worker('worker.js?v=VERZE', { type: 'module' }), wait = new Map();
  let n = 0, dead = null;
  const fail = t => { dead = Error(t); document.querySelector('#boot').textContent = ''; for (const p of wait.values()) p.no(dead); wait.clear(); };
  w.onmessage = ({ data: d }) => {
    if (d.boot != null) return void (document.querySelector('#boot').textContent = d.boot);
    if (d.progress) return msg(d.progress);
    if (d.fatal) return fail(d.fatal);
    const p = wait.get(d.n); wait.delete(d.n); p?.ok(new Response(d.body, { status: d.status, headers: { 'Content-Type': d.type } }));
  };
  w.onerror = () => fail('Výpočet se nepodařilo spustit. Zkus stránku obnovit nebo použít novější prohlížeč.');
  window.backend = async (url, o = {}) => {
    if (dead) throw dead;
    const m = { n: ++n, url }, tr = [];
    if (o.body instanceof FormData) { const f = o.body.get('file'); m.name = f.name; m.file = await f.arrayBuffer(); tr.push(m.file); }
    else if (o.body) m.json = o.body;
    return new Promise((ok, no) => { wait.set(m.n, { ok, no }); w.postMessage(m, tr); });
  };
})();
