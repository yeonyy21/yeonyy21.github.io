// linear attention의 기억력 — additive / delta / gated delta 비교 (작은 연상 메모리 실험)
W.register("linear-attention", (host) => {
  W.head(host, "화이트보드 기억력 시험", "실제 수식으로 계산 · 무작위 key/value");
  const C = W.colors(), D = 16, SEEDS = 10, TOPIC = 40, NK = 8;
  let T = 160, alpha = 0.96, beta = 0.8, mode = "gated";
  const ME = { add: { t: "그냥 더하기 (linear attention)", c: C.attack }, delta: { t: "delta rule (DeltaNet)", c: C.model }, gated: { t: "delta + gate (Gated DeltaNet)", c: C.defense } };
  const ctl = W.controls(host);
  W.slider(ctl, { label: "읽은 token 수", min: 10, max: 240, step: 5, value: T, on: (v) => { T = v; draw(); } });
  W.slider(ctl, { label: "gate α", min: 0.8, max: 1, step: 0.01, value: alpha, fmt: (v) => v.toFixed(2), on: (v) => { alpha = v; run(); draw(); } });
  W.slider(ctl, { label: "수정 강도 β", min: 0.1, max: 1, step: 0.05, value: beta, fmt: (v) => v.toFixed(2), on: (v) => { beta = v; run(); draw(); } });
  W.select(ctl, { label: "state 보기", value: mode, options: Object.entries(ME).map(([v, o]) => ({ v, t: o.t })), on: (v) => { mode = v; draw(); } });
  const out = host.appendChild(W.h("div", { class: "w-out" }));
  const stage = host.appendChild(W.h("div"));
  let R = null, SN = null;
  const read = (S, k) => { const o = new Float64Array(D); for (let i = 0; i < D; i++) for (let j = 0; j < D; j++) o[j] += S[i * D + j] * k[i]; return o; };
  const norm = (v) => Math.sqrt(v.reduce((s, x) => s + x * x, 0));
  const cos = (a, b) => { let s = 0; for (let i = 0; i < D; i++) s += a[i] * b[i]; return s / (norm(a) * norm(b) + 1e-9); };
  function run() {
    const MAX = 240, ks = Object.keys(ME); R = {}; SN = {};
    ks.forEach((m) => { R[m] = { rec: new Float64Array(MAX), old: new Float64Array(MAX) }; SN[m] = []; });
    for (let sd = 0; sd < SEEDS; sd++) {
      const r = W.rng(100 + sd), vec = () => Array.from({ length: D }, () => W.gauss(r)), unit = () => { const v = vec(), n = norm(v); return v.map((x) => x / n); };
      const S = { add: new Float64Array(D * D), delta: new Float64Array(D * D), gated: new Float64Array(D * D) };
      let keys = Array.from({ length: NK }, unit), last = {}, old = [];
      for (let t = 0; t < MAX; t++) {
        if (t && t % TOPIC === 0) { old = Object.keys(last).map((i) => [keys[i], last[i]]); keys = Array.from({ length: NK }, unit); last = {}; }
        const i = Math.floor(r() * NK), k = keys[i], v = vec(); last[i] = v;
        ks.forEach((m) => {
          const s = S[m]; if (m === "gated") for (let x = 0; x < s.length; x++) s[x] *= alpha;
          const o = m === "add" ? null : read(s, k), b = m === "add" ? 1 : beta;
          for (let a = 0; a < D; a++) for (let c = 0; c < D; c++) s[a * D + c] += b * k[a] * (v[c] - (o ? o[c] : 0));
          const L = Object.keys(last); R[m].rec[t] += L.reduce((q, x) => q + cos(read(s, keys[x]), last[x]), 0) / L.length / SEEDS;
          if (old.length) R[m].old[t] += old.reduce((q, [kk, vv]) => q + norm(read(s, kk)) / norm(vv), 0) / old.length / SEEDS;
          if (sd === 0 && (t + 1) % 5 === 0) SN[m][t] = Float64Array.from(s);
        });
      }
    }
  }
  function draw() {
    const t = T - 1;
    out.innerHTML = "";
    Object.entries(ME).forEach(([m, o]) => out.append(W.h("div", {}, W.h("b", { style: `color:${o.c}` }, Math.round(100 * R[m].rec[t]) + "%"), W.h("span", {}, "기억 정확도 · " + o.t.split(" (")[0]))));
    out.append(W.h("div", {}, W.h("b", {}, `${(2 * D * T).toLocaleString()} vs ${D * D}`), W.h("span", {}, "KV cache vs state 크기 (원소 수)")));
    stage.innerHTML = "";
    const svg = W.svg(stage, 720, 330, "기억 정확도와 지난 주제의 잔상");
    const L = 44, WW = 400, xs = (i) => L + i / 239 * WW;
    const plot = (y0, h, title, key, ymax, fmt) => {
      const ys = (v) => y0 + h - Math.max(0, Math.min(ymax, v)) / ymax * h;
      W.s("text", { x: L, y: y0 - 9, "font-size": 12.5, "font-weight": 700, fill: C.pri, text: title }, svg);
      [0, 0.5, 1].forEach((f) => { W.s("line", { x1: L, x2: L + WW, y1: ys(f * ymax), y2: ys(f * ymax), stroke: C.border }, svg); W.s("text", { x: L - 6, y: ys(f * ymax) + 4, "text-anchor": "end", "font-size": 10, fill: C.sec, text: fmt(f * ymax) }, svg); });
      for (let s = TOPIC; s < 240; s += TOPIC) W.s("line", { x1: xs(s), x2: xs(s), y1: y0, y2: y0 + h, stroke: C.sec, "stroke-dasharray": "3 4", opacity: 0.7 }, svg);
      Object.entries(ME).forEach(([m, o]) => { let d = ""; for (let i = key === "old" ? TOPIC : 0; i < 240; i++) d += (d ? "L" : "M") + xs(i).toFixed(1) + " " + ys(R[m][key][i]).toFixed(1); W.s("path", { d, fill: "none", stroke: o.c, "stroke-width": m === mode ? 3 : 1.8, opacity: m === mode ? 1 : 0.75 }, svg); });
      W.s("line", { x1: xs(t), x2: xs(t), y1: y0, y2: y0 + h, stroke: C.pri, "stroke-width": 1.5 }, svg);
    };
    plot(28, 110, "① 지금 주제를 얼마나 정확히 기억하나 (높을수록 좋음)", "rec", 1, (v) => Math.round(v * 100) + "%");
    plot(182, 100, "② 지난 주제가 얼마나 남아 있나 (낮을수록 깨끗)", "old", 2, (v) => v.toFixed(1));
    W.s("text", { x: L, y: 304, "font-size": 11, fill: C.sec, text: "읽은 token 수 → · 세로 점선 = 주제가 바뀌는 순간" }, svg);
    const S = SN[mode][t] || SN[mode][Math.max(4, Math.round(T / 5) * 5 - 1)], cs = 13, X = 490, Y = 48, mx = 3;
    W.s("text", { x: X, y: 19, "font-size": 12.5, "font-weight": 700, fill: ME[mode].c, text: "state S (16 × 16, 크기 고정)" }, svg);
    W.s("text", { x: X, y: 37, "font-size": 11, fill: C.sec, text: `norm = ${norm(Array.from(S)).toFixed(1)}` }, svg);
    S.forEach((v, q) => W.s("rect", { x: X + (q % D) * cs, y: Y + Math.floor(q / D) * cs, width: cs - 1, height: cs - 1, rx: 2, fill: v >= 0 ? C.attn : C.paper, opacity: 0.06 + Math.min(1, Math.abs(v) / mx) * 0.9 }, svg));
    Object.values(ME).forEach((o, q) => { W.s("rect", { x: X, y: 270 + q * 18, width: 12, height: 4, rx: 2, fill: o.c }, svg); W.s("text", { x: X + 18, y: 276 + q * 18, "font-size": 10.5, fill: C.sec, text: o.t }, svg); });
  }
  run(); draw();
  W.note(host, "token마다 key 8개 중 하나의 값을 새로 쓰고, 40 token마다 key를 전부 바꿉니다(주제 전환). 10번 반복한 평균입니다. <b>그냥 더하기</b>는 갈수록 옛 값에 파묻힙니다. <b>delta rule</b>은 정확하지만 ②에서 보듯 지난 주제를 계속 안고 있습니다. <b>gate α</b>를 낮추면 잔상은 빨리 사라지지만, 너무 낮추면 지금 주제까지 잊습니다.");
});
