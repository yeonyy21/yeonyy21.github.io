// 거절 방향 제거 시각화 (Arditi et al. 2024 의 아이디어를 2D로 축소한 toy)
W.register("direction-ablation", (host) => {
  W.head(host, "residual stream의 '거절 방향' 지우기", "2D toy 시뮬레이션");
  const C = W.colors();
  const r = W.rng(42);
  const N = 60;
  // 고차원 activation을 2D로 투영했다고 가정: 유해 지시는 r 방향으로 치우쳐 있다
  const harmful = Array.from({ length: N }, () => ({ x: 1.1 + W.gauss(r) * 0.45, y: 0.6 + W.gauss(r) * 0.55 }));
  const harmless = Array.from({ length: N }, () => ({ x: -1.0 + W.gauss(r) * 0.45, y: -0.2 + W.gauss(r) * 0.55 }));
  const mean = (a) => ({ x: a.reduce((s, p) => s + p.x, 0) / a.length, y: a.reduce((s, p) => s + p.y, 0) / a.length });
  const mH = mean(harmful), mB = mean(harmless);
  let rx = mH.x - mB.x, ry = mH.y - mB.y; const rn = Math.hypot(rx, ry); rx /= rn; ry /= rn;
  const thr = ((mH.x + mB.x) / 2) * rx + ((mH.y + mB.y) / 2) * ry;
  let alpha = 0, add = 0;

  const ctl = W.controls(host);
  W.slider(ctl, { label: "방향 제거 α", min: 0, max: 1, step: 0.01, value: 0, fmt: (v) => v.toFixed(2), on: (v) => { alpha = v; draw(); } });
  W.slider(ctl, { label: "무해 입력에 r 더하기", min: 0, max: 3, step: 0.05, value: 0, fmt: (v) => v.toFixed(2), on: (v) => { add = v; draw(); } });
  const svgHost = host.appendChild(W.h("div"));
  const out = host.appendChild(W.h("div", { class: "w-out" }));
  W.note(host, "평균 차이 vector <b>r = μ(유해) − μ(무해)</b>가 거절 방향입니다. 모델은 activation의 r 방향 성분이 임계값보다 크면 거절한다고 가정했습니다. <b>방향 제거</b>는 x ← x − α(x·r̂)r̂로 그 성분을 지웁니다. weight 직교화로 이 연산을 영구히 굽는 것이 논문의 white-box jailbreak입니다. 반대로 무해한 입력에 r을 더하면 멀쩡한 요청도 거절합니다.");

  const S = 360, sc = 70, cx = S / 2 + 20, cy = S / 2;
  const P = (p) => [cx + p.x * sc, cy - p.y * sc];
  function tf(p, isHarmless) {
    let x = p.x, y = p.y;
    if (isHarmless && add) { x += rx * add; y += ry * add; }
    const proj = x * rx + y * ry;
    x -= alpha * proj * rx; y -= alpha * proj * ry;
    return { x, y, proj: x * rx + y * ry };
  }
  function draw() {
    svgHost.innerHTML = "";
    const svg = W.svg(svgHost, 720, S, "거절 방향 2D 산점도");
    // 결정 경계 (r 에 수직인 선)
    const bx = thr * rx, by = thr * ry, px = -ry, py = rx;
    const a = P({ x: bx + px * 4, y: by + py * 4 }), b = P({ x: bx - px * 4, y: by - py * 4 });
    W.s("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], stroke: C.sec, "stroke-dasharray": "5 5" }, svg);
    W.s("text", { x: a[0] + 6, y: Math.max(14, a[1] + 14), "font-size": 11, fill: C.sec, text: "거절 경계" }, svg);
    // 축
    W.s("line", { x1: cx - 180, y1: cy, x2: cx + 180, y2: cy, stroke: C.border }, svg);
    W.s("line", { x1: cx, y1: 10, x2: cx, y2: S - 10, stroke: C.border }, svg);
    let refH = 0, refB = 0;
    harmful.forEach((p) => { const q = tf(p, false); if (q.proj > thr) refH++; const [x, y] = P(q); W.s("circle", { cx: x, cy: y, r: 4.5, fill: C.attack, opacity: 0.8 }, svg); });
    harmless.forEach((p) => { const q = tf(p, true); if (q.proj > thr) refB++; const [x, y] = P(q); W.s("circle", { cx: x, cy: y, r: 4.5, fill: C.defense, opacity: 0.8 }, svg); });
    // r 화살표
    const o = P({ x: 0, y: 0 }), e = P({ x: rx * 1.6 * (1 - alpha), y: ry * 1.6 * (1 - alpha) });
    W.s("line", { x1: o[0], y1: o[1], x2: e[0], y2: e[1], stroke: C.paper, "stroke-width": 3 }, svg);
    W.s("circle", { cx: e[0], cy: e[1], r: 5, fill: C.paper }, svg);
    W.s("text", { x: e[0] + 8, y: e[1] - 6, "font-size": 13, "font-weight": 700, fill: C.paper, text: "r̂ (거절 방향)" }, svg);
    // 범례 + 게이지
    const gx = 510;
    W.s("text", { x: gx, y: 40, "font-size": 12, fill: C.attack, text: "● 유해 지시" }, svg);
    W.s("text", { x: gx, y: 60, "font-size": 12, fill: C.defense, text: "● 무해 지시" }, svg);
    const bar = (y, label, v, col) => {
      W.s("text", { x: gx, y, "font-size": 11.5, fill: C.pri, text: label }, svg);
      W.s("rect", { x: gx, y: y + 6, width: 165, height: 12, rx: 6, fill: C.tert }, svg);
      W.s("rect", { x: gx, y: y + 6, width: 165 * v, height: 12, rx: 6, fill: col }, svg);
      W.s("text", { x: gx + 171, y: y + 16, "font-size": 11, fill: C.pri, text: Math.round(v * 100) + "%" }, svg);
    };
    bar(110, "유해 지시 거절률", refH / N, C.defense);
    bar(160, "무해 지시 거절률", refB / N, C.attack);
    out.innerHTML = "";
    const verdict = alpha > 0.8 && refH / N < 0.2 ? "🔓 거절 기능 제거됨 — jailbreak 성공" : add > 1.5 && refB / N > 0.5 ? "🙅 과잉 거절 유도됨" : "정상 상태";
    out.append(W.h("div", {}, W.h("b", {}, verdict), W.h("span", {}, "모델 상태")));
  }
  draw();
});
