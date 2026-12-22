// Transformer parameter 계산기 — Llama식 dense 모델의 parameter를 부위별로 센다
W.register("block-params", (host) => {
  W.head(host, "Parameter 해부 — 어디에 몰려 있나", "Llama식 dense 구조 · 공식 그대로");
  const C = W.colors();
  const PRE = {
    "Llama 3.1 8B": { d: 4096, L: 32, h: 32, kv: 8, dh: 128, ff: 14336, V: 128256, tie: false },
    "Llama 3.1 70B": { d: 8192, L: 80, h: 64, kv: 8, dh: 128, ff: 28672, V: 128256, tie: false },
    "Llama 3.1 405B": { d: 16384, L: 126, h: 128, kv: 8, dh: 128, ff: 53248, V: 128256, tie: false },
    "Mistral 7B": { d: 4096, L: 32, h: 32, kv: 8, dh: 128, ff: 14336, V: 32000, tie: false },
  };
  let name = "Llama 3.1 8B", p = { ...PRE[name] };
  const ctl = W.controls(host);
  const inputs = {};
  W.select(ctl, { label: "프리셋", value: name, options: Object.keys(PRE).map((v) => ({ v, t: v })), on: (v) => { name = v; p = { ...PRE[v] }; sync(); draw(); } });
  const setD = (v) => { p.d = v; p.h = v / p.dh; p.kv = Math.min(8, p.h); p.ff = Math.round(v * ratio / 256) * 256; };
  const sl = (k, o) => { inputs[k] = W.slider(ctl, { ...o, value: p[k], on: (v) => { if (k === "d") setD(v); else p[k] = v; name = "직접 설정"; draw(); } }); };
  let ratio = 3.5;
  sl("d", { label: "hidden size", min: 1024, max: 16384, step: 1024 });
  sl("L", { label: "layer 수", min: 4, max: 128, step: 1 });
  inputs.r = W.slider(ctl, { label: "FFN 배율", min: 1, max: 8, step: 0.25, value: 3.5, fmt: (v) => "×" + v, on: (v) => { ratio = v; p.ff = Math.round(p.d * v / 256) * 256; name = "직접 설정"; draw(); } });
  function sync() { ratio = p.ff / p.d; inputs.d.set(p.d); inputs.L.set(p.L); inputs.r.set(ratio); }
  const out = host.appendChild(W.h("div", { class: "w-out" }));
  const stage = host.appendChild(W.h("div"));
  const fmt = (n) => n >= 1e9 ? (n / 1e9).toFixed(n < 1e10 ? 2 : 1) + "B" : (n / 1e6).toFixed(n < 1e7 ? 1 : 0) + "M";
  function draw() {
    const att = 2 * p.d * p.h * p.dh + 2 * p.d * p.kv * p.dh, ffn = 3 * p.d * p.ff, emb = p.V * p.d;
    const parts = [["FFN", ffn * p.L, C.model], ["Attention", att * p.L, C.attn], ["Embedding", emb, C.mem], ["LM head", p.tie ? 0 : emb, C.paper]];
    const tot = parts.reduce((s, a) => s + a[1], 0) + (2 * p.L + 1) * p.d;
    out.innerHTML = "";
    [[fmt(tot), `총 parameter · ${name}`], [W.fmtBytes(tot * 2), "BF16 weight 크기"], [(100 * ffn * p.L / tot).toFixed(1) + "%", "FFN 비중"], [fmt(att + ffn), "block 하나"]].forEach(([b, s]) => out.append(W.h("div", {}, W.h("b", {}, b), W.h("span", {}, s))));
    stage.innerHTML = "";
    const svg = W.svg(stage, 720, 236, "부위별 parameter 비율");
    let x = 10;
    parts.forEach(([n, v, c]) => { const w = 700 * v / tot; W.s("rect", { x, y: 10, width: Math.max(0, w - 2), height: 46, rx: 5, fill: c, opacity: 0.88 }, svg); if (w > 74) W.s("text", { x: x + w / 2, y: 38, "text-anchor": "middle", "font-size": 13, "font-weight": 700, fill: C.theme, text: `${n} ${(100 * v / tot).toFixed(0)}%` }, svg); x += w; });
    const rows = [["Q, O projection", 2 * p.d * p.h * p.dh, C.attn, `2 × ${p.d} × ${p.h * p.dh}`], ["K, V projection", 2 * p.d * p.kv * p.dh, C.attn, `2 × ${p.d} × ${p.kv * p.dh}`], ["FFN gate · up · down", ffn, C.model, `3 × ${p.d} × ${p.ff}`], ["RMSNorm ×2", 2 * p.d, C.sec, `2 × ${p.d}`]];
    W.s("text", { x: 10, y: 86, "font-size": 12.5, "font-weight": 700, fill: C.pri, text: "Block 하나를 펼치면" }, svg);
    const mx = Math.max(...rows.map((r) => r[1]));
    rows.forEach(([n, v, c, f], r) => {
      const y = 100 + r * 33;
      W.s("text", { x: 10, y: y + 15, "font-size": 12, fill: C.pri, text: n }, svg);
      const w = Math.max(2, 250 * v / mx); W.s("rect", { x: 170, y, width: w, height: 21, rx: 4, fill: c, opacity: 0.85 }, svg);
      W.s("text", { x: 178 + w, y: y + 15, "font-size": 11.5, fill: C.sec, text: `${v < 1e6 ? v.toLocaleString() : fmt(v)}  =  ${f}` }, svg);
    });
  }
  draw();
  W.note(host, "bias가 없고 SwiGLU를 쓰는 Llama식 구조로 계산합니다. MoE 모델은 FFN 부분이 expert 수만큼 늘어나므로 비중이 훨씬 커집니다.");
});
