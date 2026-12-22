// optimizer 비교 — 같은 출발점에서 SGD / Momentum / Adam 궤적
W.register("optimizer", (host) => {
  W.head(host, "Optimizer 경주 — 같은 산, 다른 걸음", "2차원 toy · 실제 loss 아님");
  const C = W.colors();
  const LAND = {
    valley: { t: "좁은 골짜기", f: (x, y) => 0.5 * x * x + 10 * y * y, g: (x, y) => [x, 20 * y], s: [-3.6, 1.5], lr: 0.08, min: [0, 0], b: [-4, 4, -2, 2] },
    rosen: { t: "휘어진 골짜기 (Rosenbrock)", f: (x, y) => (1 - x) ** 2 + 10 * (y - x * x) ** 2, g: (x, y) => [-2 * (1 - x) - 40 * x * (y - x * x), 20 * (y - x * x)], s: [-1.4, 1.6], lr: 0.012, min: [1, 1], b: [-2, 2, -0.8, 2.6] },
    saddle: { t: "saddle point", f: (x, y) => 0.5 * x * x - 0.5 * y * y + 0.06 * y ** 4 + 1.05, g: (x, y) => [x, -y + 0.24 * y ** 3], s: [-3.4, 0.03], lr: 0.08, min: [0, 2.04], b: [-4, 4, -3, 3] },
  };
  let land = "valley", lrMul = 1, beta = 0.9, steps = 60, shown = 60, raf = 0;
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const ctl = W.controls(host);
  W.select(ctl, { label: "지형", value: land, options: Object.entries(LAND).map(([v, o]) => ({ v, t: o.t })), on: (v) => { land = v; play(); } });
  W.slider(ctl, { label: "learning rate", min: 0.1, max: 2, step: 0.05, value: 1, fmt: (v) => "×" + v.toFixed(2), on: (v) => { lrMul = v; full(); } });
  W.slider(ctl, { label: "momentum β", min: 0, max: 0.98, step: 0.02, value: 0.9, fmt: (v) => v.toFixed(2), on: (v) => { beta = v; full(); } });
  W.slider(ctl, { label: "step 수", min: 5, max: 200, step: 5, value: 60, on: (v) => { steps = v; full(); } });
  W.button(ctl, "▶ 다시 달리기", () => play());
  const stage = host.appendChild(W.h("div"));
  const out = host.appendChild(W.h("div", { class: "w-out" }));
  W.note(host, "색이 진할수록 loss가 낮습니다. <b>좁은 골짜기</b>에서 learning rate를 올리면 SGD가 벽을 오가다 튕겨 나갑니다. <b>saddle point</b>는 한 방향으로는 바닥, 다른 방향으로는 꼭대기인 지점이라 gradient가 거의 0이 됩니다. Adam은 방향마다 보폭을 맞추기 때문에 여기서 빨리 빠져나옵니다.");

  function run(kind) {
    const L = LAND[land], lr = L.lr * lrMul; let [x, y] = L.s, mx = 0, my = 0, vx = 0, vy = 0; const p = [[x, y]];
    for (let t = 1; t <= steps; t++) {
      const [gx, gy] = L.g(x, y);
      if (kind === "sgd") { x -= lr * gx; y -= lr * gy; }
      else if (kind === "mom") { mx = beta * mx + (1 - beta) * gx; my = beta * my + (1 - beta) * gy; x -= lr * mx; y -= lr * my; }
      else { mx = beta * mx + (1 - beta) * gx; my = beta * my + (1 - beta) * gy; vx = 0.99 * vx + 0.01 * gx * gx; vy = 0.99 * vy + 0.01 * gy * gy; const c1 = 1 - beta ** t || 1, c2 = 1 - 0.99 ** t; const a = lr * 1.6; x -= a * (mx / c1) / (Math.sqrt(vx / c2) + 1e-8); y -= a * (my / c1) / (Math.sqrt(vy / c2) + 1e-8); }
      if (!isFinite(x) || !isFinite(y) || Math.abs(x) > 1e4 || Math.abs(y) > 1e4) { p.push([x > 0 ? 99 : -99, y > 0 ? 99 : -99]); p.div = true; break; }
      p.push([x, y]);
    }
    return p;
  }
  function draw() {
    const L = LAND[land], [x0, x1, y0, y1] = L.b, w = 720, h = 330;
    stage.innerHTML = "";
    const svg = W.svg(stage, w, h, "loss 지형 위의 optimizer 궤적");
    const id = "opt-clip"; const cp = W.s("clipPath", { id }, svg); W.s("rect", { x: 0, y: 0, width: w, height: h, rx: 10 }, cp);
    const root = W.s("g", { "clip-path": `url(#${id})` }, svg);
    const nx = 60, ny = 28, vals = []; let mn = Infinity;
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { const v = L.f(x0 + (i + 0.5) / nx * (x1 - x0), y1 - (j + 0.5) / ny * (y1 - y0)); vals.push(v); mn = Math.min(mn, v); }
    const lg = vals.map((v) => Math.log(1 + (v - mn) * 2)), mx = Math.max(...lg);
    lg.forEach((v, k) => { const lvl = Math.floor((1 - v / mx) * 12) / 12; W.s("rect", { x: (k % nx) * w / nx, y: Math.floor(k / nx) * h / ny, width: w / nx + 0.6, height: h / ny + 0.6, fill: C.attn, opacity: 0.03 + lvl * 0.42 }, root); });
    const px = (x) => (x - x0) / (x1 - x0) * w, py = (y) => (y1 - y) / (y1 - y0) * h, cl = (v) => Math.max(-900, Math.min(1600, v));
    W.s("text", { x: px(L.min[0]), y: py(L.min[1]) + 6, "text-anchor": "middle", "font-size": 18, fill: C.pri, text: "★" }, root);
    out.innerHTML = "";
    [["sgd", "SGD", C.attack], ["mom", "Momentum", C.model], ["adam", "Adam", C.defense]].forEach(([k, n, col], r) => {
      const p = run(k), q = p.slice(0, shown + 1);
      W.s("path", { d: q.map(([x, y], i) => (i ? "L" : "M") + cl(px(x)).toFixed(1) + " " + cl(py(y)).toFixed(1)).join(""), fill: "none", stroke: col, "stroke-width": 2.4, "stroke-linejoin": "round", opacity: 0.95 }, root);
      const e = q[q.length - 1]; W.s("circle", { cx: cl(px(e[0])), cy: cl(py(e[1])), r: 5.5, fill: col, stroke: C.theme, "stroke-width": 1.5 }, root);
      W.s("circle", { cx: 610, cy: 18 + r * 19, r: 5, fill: col }, svg); W.s("text", { x: 621, y: 22 + r * 19, "font-size": 12.5, "font-weight": 600, fill: C.pri, text: n }, svg);
      const f = p.div ? "발산" : L.f(e[0], e[1]).toPrecision(3);
      out.append(W.h("div", {}, W.h("b", { style: `color:${p.div ? C.attack : col}` }, f), W.h("span", {}, `${n} · ${Math.min(shown, p.length - 1)} step 후 loss`)));
    });
    W.s("circle", { cx: px(L.s[0]), cy: py(L.s[1]), r: 6, fill: "none", stroke: C.pri, "stroke-width": 2 }, root);
    W.s("text", { x: px(L.s[0]) + 10, y: py(L.s[1]) - 9, "font-size": 11, fill: C.pri, text: "출발" }, root);
  }
  function full() { cancelAnimationFrame(raf); shown = steps; draw(); }
  function play() {
    cancelAnimationFrame(raf); if (reduce) return full();
    shown = 0; let last = 0;
    const tick = (t) => { if (t - last > 28) { last = t; shown = Math.min(steps, shown + Math.max(1, Math.round(steps / 70))); draw(); } if (shown < steps) raf = requestAnimationFrame(tick); };
    raf = requestAnimationFrame(tick);
  }
  full();
});
