// Speculative decoding — accept/reject 시뮬레이션과 이론값 (Leviathan et al. 2022, 식 1과 Theorem 3.8)
W.register("spec-decode", (host) => {
  W.head(host, "Speculative decoding — 초안을 쓰고 한 번에 검토하기", "실행할 때마다 난수로 시뮬레이션");
  const C = W.colors(); let al = 0.8, g = 4, c = 0.1, seed = 20221130, rows = [], tot = 0, runs = 0;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const E = (a, k) => (a >= 0.999 ? k + 1 : (1 - a ** (k + 1)) / (1 - a)), sp = (k) => E(al, k) / (k * c + 1);
  const ctl = W.controls(host), reset = () => { rows = []; tot = runs = 0; for (let i = 0; i < 7; i++) step(); draw(); };
  W.slider(ctl, { label: "수락률 α", min: 0.1, max: 0.99, step: 0.01, value: al, fmt: (v) => v.toFixed(2), on: (v) => { al = v; reset(); } });
  W.slider(ctl, { label: "초안 길이 γ", min: 1, max: 10, value: g, on: (v) => { g = v; reset(); } });
  W.slider(ctl, { label: "draft 모델의 비용 c", min: 0, max: 0.5, step: 0.01, value: c, fmt: (v) => v.toFixed(2), on: (v) => { c = v; draw(); } });
  W.button(ctl, "▶ 한 번 실행", () => { step(); draw(); });
  W.button(ctl, "⏩ 500번 실행", () => { for (let i = 0; i < 500; i++) step(); draw(); });
  const out = host.appendChild(W.h("div", { class: "w-out" })), stage = host.appendChild(W.h("div"));
  function step() { let ok = 0; while (ok < g && rnd() < al) ok++; rows.push(ok); if (rows.length > 7) rows.shift(); tot += ok + 1; runs++; }
  function draw() {
    let b = 1; for (let k = 2; k <= 14; k++) if (sp(k) > sp(b)) b = k;
    out.innerHTML = "";
    [[(tot / runs).toFixed(2), `실측: target 1회당 token (${runs}회)`, C.attn], [E(al, g).toFixed(2), "이론값", C.pri], [sp(g).toFixed(2) + "배", "속도 (비용 c 포함)", sp(g) > 1 ? C.defense : C.attack], ["γ = " + b, "이 조건에서 가장 빠른 길이", C.model]].forEach(([v, s, col]) => out.append(W.h("div", {}, W.h("b", { style: `color:${col}` }, v), W.h("span", {}, s))));
    stage.innerHTML = "";
    const svg = W.svg(stage, 720, 290, "최근 실행과 속도 곡선");
    W.s("text", { x: 10, y: 18, "font-size": 12, "font-weight": 700, fill: C.pri, text: "최근 실행 (한 줄 = target 모델 1회)" }, svg);
    rows.forEach((ok, i) => {
      const y = 32 + i * 30, w = 28;
      for (let j = 0; j < g; j++) { const s = j < ok ? C.defense : j === ok ? C.attack : C.border; W.s("rect", { x: 10 + j * (w + 3), y, width: w, height: 22, rx: 5, fill: s, "fill-opacity": j < ok ? 0.85 : j === ok ? 0.85 : 0.35 }, svg); if (j <= ok) W.s("text", { x: 10 + j * (w + 3) + w / 2, y: y + 16, "text-anchor": "middle", "font-size": 12, "font-weight": 700, fill: "#071018", text: j < ok ? "✓" : "✗" }, svg); }
      const x = 10 + g * (w + 3) + 8; W.s("rect", { x, y, width: w, height: 22, rx: 5, fill: C.hw || C.attn }, svg); W.s("text", { x: x + w / 2, y: y + 16, "text-anchor": "middle", "font-size": 12, "font-weight": 700, fill: "#071018", text: "+1" }, svg);
    });
    [["수락", C.defense], ["거절", C.attack], ["target이 직접 뽑은 token", C.hw || C.attn]].forEach(([t, col], i) => { const x = 10 + i * 72; W.s("rect", { x, y: 262, width: 12, height: 12, rx: 3, fill: col }, svg); W.s("text", { x: x + 17, y: 272, "font-size": 11.5, fill: C.sec, text: t }, svg); });
    const X0 = 436, WW = 268, Y0 = 34, H = 200, hi = Math.max(2, ...Array.from({ length: 14 }, (_, k) => sp(k + 1))) * 1.1, xs = (k) => X0 + ((k - 1) / 13) * WW, ys = (v) => Y0 + H - (v / hi) * H;
    W.s("text", { x: X0, y: 18, "font-size": 12, "font-weight": 700, fill: C.pri, text: "γ에 따른 속도" }, svg);
    for (let v = 0; v <= hi; v += hi > 5 ? 2 : 1) { W.s("line", { x1: X0, x2: X0 + WW, y1: ys(v), y2: ys(v), stroke: v === 1 ? C.attack : C.border, "stroke-dasharray": v === 1 ? "5 4" : "none" }, svg); W.s("text", { x: X0 - 6, y: ys(v) + 4, "text-anchor": "end", "font-size": 10.5, fill: C.sec, text: v + "×" }, svg); }
    let d = ""; for (let k = 1; k <= 14; k++) d += (k > 1 ? "L" : "M") + xs(k).toFixed(1) + " " + ys(sp(k)).toFixed(1);
    W.s("path", { d, fill: "none", stroke: C.attn, "stroke-width": 3 }, svg);
    W.s("text", { x: xs(b), y: ys(sp(b)) - 6, "text-anchor": "middle", "font-size": 15, fill: C.model, text: "★" }, svg);
    W.s("circle", { cx: xs(g), cy: ys(sp(g)), r: 6, fill: C.attn, stroke: C.pri, "stroke-width": 2 }, svg);
    [1, 4, 7, 10, 14].forEach((k) => W.s("text", { x: xs(k), y: Y0 + H + 17, "text-anchor": "middle", "font-size": 10.5, fill: C.sec, text: k }, svg));
    W.s("text", { x: X0 + WW, y: Y0 + H + 36, "text-anchor": "end", "font-size": 11.5, fill: C.sec, text: "초안 길이 γ →" }, svg);
  }
  reset();
  W.note(host, "α를 0.5로 낮추고 γ를 10으로 올려 보세요. 뒤쪽 초안은 거의 버려지는데 비용은 다 치르므로 오히려 느려집니다. 논문의 가정대로 token마다 수락 여부가 <b>독립</b>이라고 두었습니다. 실제 문장에서는 쉬운 구간과 어려운 구간이 뭉쳐서 나타납니다.");
});
