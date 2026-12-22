// sparse attention 패턴 비교 — 방식마다 어떤 칸을 계산하는지 + 1M context 비용
W.register("sparse-attention", (host, opts) => {
  W.head(host, "누구를 볼까 — attention 패턴 비교", "정의 그대로의 mask · 중요도는 toy");
  const C = W.colors(), N = 32, STAR = 5;
  let mode = opts.mode || "topk", w = 6, k = 6, row = N - 1;
  const M = {
    full: { t: "Full attention", c: (n) => n, d: "앞의 모든 token을 봅니다. 가장 정확하고 가장 비쌉니다." },
    win: { t: "Sliding window", c: () => 1024, d: "최근 w개만 봅니다. 오래된 ★은 보이지 않습니다. (비용은 Gemma 4의 w = 1024 기준)" },
    sink: { t: "Window + 첫 token (StreamingLLM)", c: () => 1028, d: "최근 w개에 맨 앞 몇 개를 더합니다. 모델이 무너지지 않게 할 뿐, 중간 정보를 되찾지는 못합니다." },
    topk: { t: "Top-k token (DSA)", c: () => 2048, d: "indexer가 token마다 점수를 매겨 상위 k개를 고릅니다. (비용은 DeepSeek-V3.2의 k = 2048 기준)" },
    block: { t: "Top-k block (QSA)", c: () => 2048, d: "4개씩 묶은 block을 고르고, 고른 block의 원래 token을 모두 봅니다. (Qwen4: 512 block = 2048 token)" },
    csa: { t: "압축 + top-k + window (CSA)", c: () => 1024 + 128, d: "4개를 압축한 entry 중 상위 k개와 최근 원본을 봅니다. 한 색의 긴 칸 하나가 entry 1개입니다. (DeepSeek-V4: 1024 entry + window 128)" },
    hca: { t: "강한 압축 + window (HCA)", c: (n) => Math.ceil(n / 128) + 128, d: "크게 압축한 entry를 고르지 않고 전부 봅니다. 그림은 8개씩, 실제 DeepSeek-V4는 128개씩 묶습니다." },
  };
  const r = W.rng(11), base = Array.from({ length: N }, () => r() * 0.55);
  // 중요도: 가까울수록 조금 높고, ★은 항상 높다
  const imp = (i, j) => (j === STAR ? 1.6 : 0) + base[(j * 7 + i * 3) % N] + 0.5 * Math.exp(-(i - j) / 3);
  const top = (arr, m) => arr.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, m).map((a) => a[1]);
  const ctl = W.controls(host);
  W.select(ctl, { label: "방식", value: mode, options: Object.entries(M).map(([v, o]) => ({ v, t: o.t })), on: (v) => { mode = v; draw(); } });
  W.slider(ctl, { label: "window w", min: 2, max: 16, value: w, on: (v) => { w = v; draw(); } });
  W.slider(ctl, { label: "top-k", min: 1, max: 12, value: k, on: (v) => { k = v; draw(); } });
  W.slider(ctl, { label: "query 위치", min: 1, max: N, value: N, on: (v) => { row = v - 1; draw(); } });
  const out = host.appendChild(W.h("div", { class: "w-out" }));
  const stage = host.appendChild(W.h("div"));
  const desc = host.appendChild(W.h("p", { class: "w-note" }));
  // 반환: 칸 배열. {j0, j1, kind} — kind: raw(원본) | cmp(압축 entry)
  function sel(i) {
    const js = Array.from({ length: i + 1 }, (_, j) => j), raw = (a) => a.map((j) => ({ j0: j, j1: j, kind: "raw" }));
    if (mode === "full") return raw(js);
    if (mode === "win") return raw(js.filter((j) => i - j < w));
    if (mode === "sink") return raw(js.filter((j) => i - j < w || j < 2));
    if (mode === "topk") return raw(top(js.map((j) => imp(i, j)), k));
    const g = mode === "hca" ? 8 : 4, nb = Math.floor((i + 1) / g), sc = Array.from({ length: nb }, (_, b) => Math.max(...js.slice(b * g, b * g + g).map((j) => imp(i, j))));
    if (mode === "block") { const m = Math.max(1, Math.round(k / 3)); return raw([...new Set([...top(sc, m).flatMap((b) => [0, 1, 2, 3].map((x) => b * g + x)), ...js.slice(nb * g)])]); }
    const bl = mode === "hca" ? sc.map((_, b) => b) : top(sc, Math.max(1, Math.round(k / 3)));
    return [...bl.map((b) => ({ j0: b * g, j1: b * g + g - 1, kind: "cmp" })), ...raw(js.filter((j) => i - j < Math.min(w, 4)))];
  }
  function draw() {
    const m = M[mode], n1 = 2 ** 20, cost = m.c(n1), cur = sel(row), sees = cur.find((c) => c.j0 <= STAR && STAR <= c.j1), canSee = row >= STAR;
    out.innerHTML = "";
    [[canSee ? (sees ? (sees.kind === "cmp" ? "압축본으로 봄" : "✓ 봄") : "✗ 못 봄") : "아직 안 나옴", "중요한 token ★", canSee && !sees ? C.attack : C.defense], [String(cur.length), `query ${row + 1}이 계산하는 칸`, C.attn], [cost.toLocaleString(), "1M context에서 볼 칸 (실제 설정)", C.model], [mode === "full" ? "1배" : Math.round(n1 / cost).toLocaleString() + "배", "본 attention 절약", C.model]].forEach(([b, s, c]) => out.append(W.h("div", {}, W.h("b", { style: `color:${c}` }, b), W.h("span", {}, s))));
    desc.textContent = m.d;
    stage.innerHTML = "";
    const cs = 11.5, X = 46, Y = 30, svg = W.svg(stage, 720, Y + N * cs + 34, `${m.t} mask`);
    for (let i = 0; i < N; i++) {
      for (let j = 0; j <= i; j++) W.s("rect", { x: X + j * cs, y: Y + i * cs, width: cs - 1.5, height: cs - 1.5, rx: 2, fill: C.tert, opacity: 0.55 }, svg);
      sel(i).forEach((c) => W.s("rect", { x: X + c.j0 * cs, y: Y + i * cs, width: (c.j1 - c.j0 + 1) * cs - 1.5, height: cs - 1.5, rx: 2, fill: c.kind === "cmp" ? C.paper : c.j0 === STAR ? C.model : C.attn, opacity: i === row ? 1 : 0.5 }, svg));
    }
    W.s("rect", { x: X - 2, y: Y + row * cs - 2, width: (row + 1) * cs + 2.5, height: cs + 2.5, rx: 3, fill: "none", stroke: C.pri, "stroke-width": 1.6 }, svg);
    W.s("text", { x: X + STAR * cs + 5, y: Y - 6, "text-anchor": "middle", "font-size": 13, fill: C.model, text: "★" }, svg);
    W.s("text", { x: X + N * cs, y: Y - 8, "text-anchor": "end", "font-size": 11, fill: C.sec, text: "key (과거 token) →" }, svg);
    W.s("text", { x: 14, y: Y + 60, "font-size": 11, fill: C.sec, transform: `rotate(90 14 ${Y + 60})`, text: "query (현재 token) →" }, svg);
    const lx = 450; let ly = 56;
    W.s("text", { x: lx, y: ly - 18, "font-size": 13, "font-weight": 700, fill: C.pri, text: "1M context에서 보는 양 (log)" }, svg);
    Object.entries(M).forEach(([id, o]) => {
      const v = o.c(n1), on = id === mode, bw = 190 * Math.log10(v) / Math.log10(n1);
      W.s("text", { x: lx, y: ly + 10, "font-size": 11.5, "font-weight": on ? 700 : 400, fill: on ? C.pri : C.sec, text: o.t.replace(/ \(StreamingLLM\)| \+ top-k \+ window| \+ window/g, "") }, svg);
      W.s("rect", { x: lx, y: ly + 16, width: bw, height: 10, rx: 4, fill: on ? C.attn : C.tert, stroke: C.border }, svg);
      W.s("text", { x: lx + bw + 6, y: ly + 25, "font-size": 10.5, fill: C.sec, text: v.toLocaleString() }, svg);
      ly += 42;
    });
    [[C.attn, "원본 token"], [C.paper, "압축된 entry"], [C.model, "중요한 token ★"]].forEach(([c, t], q) => { W.s("rect", { x: X + q * 118, y: Y + N * cs + 12, width: 11, height: 11, rx: 2, fill: c }, svg); W.s("text", { x: X + 16 + q * 118, y: Y + N * cs + 22, "font-size": 11, fill: C.sec, text: t }, svg); });
  }
  draw();
  W.note(host, "오른쪽 막대는 <b>본 attention</b>이 보는 칸만 센 것입니다. top-k 방식은 indexer가 모든 token(또는 block)을 가볍게 훑는 비용이 따로 듭니다.");
});
