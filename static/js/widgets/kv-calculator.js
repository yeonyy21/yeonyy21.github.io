// KV cache 계산기 — 실제 config 프리셋 + MHA/GQA/MQA/MLA 비교 곡선
W.register("kv-calculator", (host, opts) => {
  W.head(host, "KV cache 메모리 계산기", "공식 그대로 · config 프리셋");
  const C = W.colors();
  const models = W.models().filter((m) => m.layers && !m.kv_skip);
  const kvL = (mm) => mm.kv_layers || mm.layers; // hybrid 모델은 KV가 쌓이는 layer만 센다
  const want = new URLSearchParams(location.search).get("model") || opts.preset || "llama-3.1-70b";
  let m = models.find((x) => x.id === want) || models[0];
  let seq = 131072, batch = 1, bytes = 2;
  const ctl = W.controls(host);
  const sel = W.select(ctl, { label: "모델", value: m.id, options: models.map((x) => ({ v: x.id, t: x.name })), on: (v) => { m = models.find((x) => x.id === v); draw(); } });
  W.slider(ctl, { label: "sequence 길이", min: 10, max: 20, value: 17, fmt: (v) => fmtTokens(2 ** v), on: (v) => { seq = 2 ** v; draw(); } });
  W.slider(ctl, { label: "batch(동시 요청)", min: 1, max: 64, value: 1, on: (v) => { batch = v; draw(); } });
  W.select(ctl, { label: "KV 정밀도", value: "2", options: [{ v: "2", t: "BF16 (2B)" }, { v: "1", t: "FP8 (1B)" }, { v: "0.5", t: "INT4 (0.5B)" }], on: (v) => { bytes = +v; draw(); } });
  const out = host.appendChild(W.h("div", { class: "w-out" }));
  const hyb = host.appendChild(W.h("p", { class: "w-note" }));
  const stage = host.appendChild(W.h("div"));
  W.note(host, "<b>KV 바이트/token = 2(K,V) × layer × KVhead × head_dim × 정밀도</b>. MLA는 K/V 대신 latent vector(kv_lora_rank + RoPE 차원)만 cache합니다. 곡선은 같은 모델에서 attention 방식만 바꿨을 때를 가정한 비교입니다. 회색 선은 H100 80GB입니다. weight도 같은 GPU 메모리를 쓰기 때문에, 긴 context serving은 사실상 <b>KV cache와의 싸움</b>이고 그래서 <b>요청 간 cache 공유</b>가 생겨납니다. 공유된 cache가 바로 timing side channel의 원인입니다.");

  const perTok = (mm, mode) => {
    const L = mm.layers, dh = mm.head_dim;
    if (mode === "MLA") return (mm.kv_lora || 512) + (mm.rope_dim || 64);
    const kv = mode === "MHA" ? mm.heads : mode === "MQA" ? 1 : mm.kv_lora ? mm.heads : mm.kv_heads;
    return (mode === "GQA" && mm.kv_factor ? mm.kv_factor : 2) * kv * dh;
  };
  function draw() {
    const mode = m.kv_lora ? "MLA" : "GQA";
    const bt = perTok(m, mode) * kvL(m) * bytes;
    const total = bt * seq * batch;
    const wbytes = m.params_total * 1e9 * 2;
    out.innerHTML = "";
    hyb.innerHTML = m.kv_layers ? `⚠ <b>${m.name}</b>은 hybrid 구조라 ${m.layers} layer 중 <b>${m.kv_layers} layer만</b> KV cache를 쌓습니다(나머지는 linear attention state 또는 sliding window). 아래 값은 그 ${m.kv_layers} layer 기준입니다.` : "";
    if (m.kv_factor === 1) hyb.innerHTML += ` 이 모델의 global attention은 K와 V를 하나로 합칩니다(<code>attention_k_eq_v</code>). 그래서 <b>한 벌만 저장한다고 가정</b>해 계산했습니다. 실제 구현이 K와 V를 따로 저장하면 2배가 됩니다.`;
    [[W.fmtBytes(bt), "token당 KV"], [W.fmtBytes(total), `총 KV (${fmtTokens(seq)} × ${batch})`], [W.fmtBytes(wbytes), "weight (BF16)"], [((total + wbytes) / 80e9).toFixed(2) + " 장", "필요한 H100 80GB"]].forEach(([b, s], i) =>
      out.append(W.h("div", {}, W.h("b", { style: i === 1 && total > 80e9 ? `color:${C.attack}` : "" }, b), W.h("span", {}, s))));
    stage.innerHTML = "";
    const svg = W.svg(stage, 720, 270, "attention 방식별 KV cache 증가 곡선");
    const L = 60, R = 120, T = 14, Bm = 36, Wd = 720 - L - R, H = 270 - T - Bm;
    const xs = (s) => L + (Math.log2(s) - 10) / 10 * Wd;
    const ymax = Math.log10(Math.max(1e12, perTok(m, "MHA") * kvL(m) * bytes * 2 ** 20 * batch * 1.2));
    const ys = (b) => T + H - (Math.log10(Math.max(b, 1e6)) - 6) / (ymax - 6) * H;
    for (let e = 6; e <= ymax; e++) { W.s("line", { x1: L, x2: L + Wd, y1: ys(10 ** e), y2: ys(10 ** e), stroke: C.border }, svg); W.s("text", { x: L - 6, y: ys(10 ** e) + 4, "text-anchor": "end", "font-size": 10, fill: C.sec, text: W.fmtBytes(10 ** e).replace(".00", "") }, svg); }
    for (let p = 10; p <= 20; p += 2) W.s("text", { x: xs(2 ** p), y: T + H + 16, "text-anchor": "middle", "font-size": 10, fill: C.sec, text: fmtTokens(2 ** p) }, svg);
    W.s("line", { x1: L, x2: L + Wd, y1: ys(80e9), y2: ys(80e9), stroke: C.sec, "stroke-width": 2, "stroke-dasharray": "6 4" }, svg);
    W.s("text", { x: L + 4, y: ys(80e9) - 5, "font-size": 10.5, fill: C.sec, text: "H100 80GB" }, svg);
    const lines = [["MHA", C.attack], ["GQA", C.mem], ["MQA", C.defense], ["MLA", C.attn]];
    lines.forEach(([mode2, col], k) => {
      const b = perTok(m, mode2) * kvL(m) * bytes * batch;
      let d = ""; for (let p = 10; p <= 20; p += 0.25) d += (d ? "L" : "M") + xs(2 ** p) + " " + ys(b * 2 ** p);
      const cur = (mode2 === mode);
      W.s("path", { d, fill: "none", stroke: col, "stroke-width": cur ? 3.5 : 1.8, opacity: cur ? 1 : 0.7, style: cur ? `filter: drop-shadow(0 0 6px ${col})` : "" }, svg);
      W.s("text", { x: L + Wd + 8, y: ys(b * 2 ** 20) + 4, "font-size": 11, "font-weight": cur ? 700 : 400, fill: col, text: `${mode2}${cur ? " ◀ 이 모델" : ""}` }, svg);
    });
    W.s("circle", { cx: xs(seq), cy: ys(total), r: 6, fill: C.pri }, svg);
    if (sel.value !== m.id) sel.value = m.id;
  }
  draw();
});
