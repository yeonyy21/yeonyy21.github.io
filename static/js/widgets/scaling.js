// Chinchilla scaling law — 계산량을 고정하고 N과 D를 나누는 최적점 찾기 (논문 식 10의 공개 상수)
W.register("scaling", (host) => {
  W.head(host, "계산 예산을 어떻게 나눌까", "Chinchilla 식 (10) · 공개된 상수 그대로");
  const C = W.colors(), L = (N, D) => 1.69 + 406.4 / N ** 0.34 + 410.7 / D ** 0.28;
  let e = 23.7, lnN = 10.85;
  const ctl = W.controls(host);
  W.slider(ctl, { label: "학습 계산량 (FLOPs)", min: 21, max: 26, step: 0.1, value: e, fmt: (v) => "10^" + v.toFixed(1), on: (v) => { e = v; draw(); } });
  const sN = W.slider(ctl, { label: "모델 크기 N", min: 8, max: 12.5, step: 0.05, value: lnN, fmt: (v) => big(10 ** v), on: (v) => { lnN = v; draw(); } });
  W.button(ctl, "최적점으로", () => { lnN = Math.log10(best().N); sN.set(lnN); draw(); });
  const out = host.appendChild(W.h("div", { class: "w-out" })), stage = host.appendChild(W.h("div"));
  function big(n) { return n >= 1e12 ? (n / 1e12).toFixed(1) + "T" : n >= 1e9 ? (n / 1e9).toFixed(n < 1e10 ? 1 : 0) + "B" : (n / 1e6).toFixed(0) + "M"; }
  const PTS = [["GPT-3", 175e9, 300e9], ["Gopher", 280e9, 300e9], ["Chinchilla", 70e9, 1.4e12], ["Llama 3.1 8B", 8e9, 15e12], ["Llama 3.1 405B", 405e9, 15.6e12]];
  function best() { let b = { l: 9 }; const F = 10 ** e; for (let x = 7; x <= 13.5; x += 0.01) { const N = 10 ** x, D = F / 6 / N, l = L(N, D); if (l < b.l) b = { l, N, D }; } return b; }
  function draw() {
    const F = 10 ** e, N = 10 ** lnN, D = F / 6 / N, b = best(), l = L(N, D);
    out.innerHTML = "";
    [[big(D), "이 예산으로 학습할 수 있는 token D", C.attn], [l.toFixed(3), "예측 loss", C.pri], [`+${(l - b.l).toFixed(3)}`, "최적점보다 손해", l - b.l > 0.02 ? C.attack : C.defense], [`${Math.round(D / N).toLocaleString()}개`, "parameter 하나당 token", C.model]].forEach(([v, s, c]) => out.append(W.h("div", {}, W.h("b", { style: `color:${c}` }, v), W.h("span", {}, s))));
    stage.innerHTML = "";
    const svg = W.svg(stage, 720, 340, "계산량 고정 시 모델 크기와 loss"), X0 = 52, WW = 640, Y0 = 26, H = 262, lo = 1.75, hi = 2.75;
    const xs = (v) => X0 + (v - 8) / 4.5 * WW, ys = (v) => Y0 + H - (Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo) * H;
    for (let v = 1.8; v <= 2.71; v += 0.2) { W.s("line", { x1: X0, x2: X0 + WW, y1: ys(v), y2: ys(v), stroke: C.border }, svg); W.s("text", { x: X0 - 6, y: ys(v) + 4, "text-anchor": "end", "font-size": 10.5, fill: C.sec, text: v.toFixed(1) }, svg); }
    for (let v = 8; v <= 12.5; v++) W.s("text", { x: xs(v), y: Y0 + H + 17, "text-anchor": "middle", "font-size": 10.5, fill: C.sec, text: big(10 ** v) }, svg);
    W.s("text", { x: X0 + WW, y: Y0 + H + 36, "text-anchor": "end", "font-size": 11.5, fill: C.sec, text: "모델 크기 N (log) →" }, svg);
    W.s("text", { x: 14, y: 14, "font-size": 11.5, fill: C.sec, text: "예측 loss" }, svg);
    const curve = (f, col, w, dash) => { let d = ""; for (let x = 8; x <= 12.5; x += 0.03) { const v = f(10 ** x); if (v > hi) { if (d) d += ""; continue; } d += (d ? "L" : "M") + xs(x).toFixed(1) + " " + ys(v).toFixed(1); } W.s("path", { d, fill: "none", stroke: col, "stroke-width": w, "stroke-dasharray": dash || "none" }, svg); };
    [21, 22, 23, 24, 25, 26].forEach((q) => { const G = 10 ** q; curve((n) => L(n, G / 6 / n), C.sec, 1, "2 5"); });
    curve((n) => 1.69 + 406.4 / n ** 0.34, C.paper, 1.6, "7 5"); W.s("text", { x: xs(8.62), y: ys(1.69 + 406.4 / 10 ** (8.62 * 0.34)) + 40, "font-size": 11, fill: C.paper, "text-anchor": "end", text: "데이터가 무한할 때" }, svg);
    curve((n) => L(n, F / 6 / n), C.attn, 3.4);
    W.s("text", { x: xs(Math.log10(b.N)), y: ys(b.l) + 21, "text-anchor": "middle", "font-size": 15, fill: C.defense, text: "★" }, svg);
    W.s("text", { x: xs(Math.log10(b.N)), y: ys(b.l) + 36, "text-anchor": "middle", "font-size": 11, fill: C.defense, text: `최적 ${big(b.N)}` }, svg);
    PTS.forEach(([n, a, d]) => { const x = xs(Math.log10(a)), y = ys(L(a, d)); W.s("circle", { cx: x, cy: y, r: 4.5, fill: C.model }, svg); W.s("text", { x: x + (n === "GPT-3" ? -7 : 7), y: n === "Chinchilla" ? y + 17 : y - 7, "text-anchor": n === "GPT-3" ? "end" : "start", "font-size": 11, fill: C.model, text: n }, svg); });
    W.s("circle", { cx: xs(lnN), cy: ys(l), r: 7, fill: C.attn, stroke: C.pri, "stroke-width": 2 }, svg);
  }
  draw();
  W.note(host, "굵은 선은 계산량을 고정했을 때의 loss입니다. 왼쪽 끝은 <b>모델이 너무 작아서</b>, 오른쪽 끝은 <b>데이터가 너무 적어서</b> 나빠집니다. 노란 점은 실제 모델의 (N, D)를 같은 식에 넣은 <b>예측값</b>이며 실제 loss가 아닙니다. 얇은 점선은 10^21부터 10^26까지의 예산입니다.");
});
