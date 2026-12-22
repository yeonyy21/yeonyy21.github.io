// RoPE: 위치에 따라 회전 → 내적은 상대 거리에만 의존
W.register("rope", (host) => {
  W.head(host, "RoPE — 위치를 '회전'으로 새기기", "수식 그대로 계산");
  const C = W.colors();
  const dModel = 128;
  let m = 12, n = 5, i = 2;
  const ctl = W.controls(host);
  const sm = W.slider(ctl, { label: "Query 위치 m", min: 0, max: 60, value: m, on: (v) => { m = v; draw(); } });
  const sn = W.slider(ctl, { label: "Key 위치 n", min: 0, max: 60, value: n, on: (v) => { n = v; draw(); } });
  W.slider(ctl, { label: "차원 쌍 i", min: 0, max: 63, value: i, on: (v) => { i = v; draw(); } });
  W.button(ctl, "둘 다 +7 이동", () => { m = Math.min(60, m + 7); n = Math.min(60, n + 7); sm.set(m); sn.set(n); draw(); });
  const stage = host.appendChild(W.h("div"));
  const out = host.appendChild(W.h("div", { class: "w-out" }));
  W.note(host, "θᵢ = 10000<sup>−2i/d</sup>. 차원 쌍 (2i, 2i+1)은 위치 p에서 p·θᵢ만큼 회전합니다. 회전된 q와 k의 내적은 <b>(m−n)θᵢ</b>에만 의존합니다. <b>둘 다 이동</b>을 눌러도 내적이 그대로인 것을 확인해 보세요. 아래의 시계들은 차원 쌍마다 회전 속도가 다르다는 것을 보여 줍니다. 앞쪽 쌍은 빠르게 돌아 가까운 위치를 구분하고, 뒤쪽 쌍은 느리게 돌아 먼 거리를 담당합니다.");
  const q0 = [1, 0.35], k0 = [0.8, -0.5];
  const rot = ([x, y], a) => [x * Math.cos(a) - y * Math.sin(a), x * Math.sin(a) + y * Math.cos(a)];
  function draw() {
    const th = Math.pow(10000, (-2 * i) / dModel);
    const q = rot(q0, m * th), k = rot(k0, n * th);
    const dot = q[0] * k[0] + q[1] * k[1];
    stage.innerHTML = "";
    const svg = W.svg(stage, 720, 330, "RoPE 회전 시각화");
    const cx = 170, cy = 160, R = 110;
    W.s("circle", { cx, cy, r: R, fill: "none", stroke: C.border }, svg);
    W.s("line", { x1: cx - R - 10, y1: cy, x2: cx + R + 10, y2: cy, stroke: C.border }, svg);
    W.s("line", { x1: cx, y1: cy - R - 10, x2: cx, y2: cy + R + 10, stroke: C.border }, svg);
    const arrow = (v, col, lab) => {
      const x = cx + v[0] * R * 0.9, y = cy - v[1] * R * 0.9;
      W.s("line", { x1: cx, y1: cy, x2: x, y2: y, stroke: col, "stroke-width": 3.5, "stroke-linecap": "round" }, svg);
      W.s("circle", { cx: x, cy: y, r: 5, fill: col }, svg);
      W.s("text", { x: x + 8, y: y - 6, "font-size": 12.5, "font-weight": 700, fill: col, text: lab }, svg);
    };
    // 회전 궤적
    const arc = (v0, steps, col) => { let d = ""; for (let s = 0; s <= steps; s++) { const v = rot(v0, s * th); d += (s ? "L" : "M") + (cx + v[0] * R * 0.9) + " " + (cy - v[1] * R * 0.9); } W.s("path", { d, fill: "none", stroke: col, "stroke-dasharray": "2 4", opacity: 0.6 }, svg); };
    arc(q0, m, C.attn); arc(k0, n, C.paper);
    arrow(q, C.attn, `q @ m=${m}`); arrow(k, C.paper, `k @ n=${n}`);
    W.s("text", { x: cx, y: 315, "text-anchor": "middle", "font-size": 11.5, fill: C.sec, text: `θ_${i} = ${th.toExponential(2)} rad/위치` }, svg);
    // 주파수 시계들
    const N = 8;
    W.s("text", { x: 360, y: 30, "font-size": 12, fill: C.pri, text: `위치 m=${m}에서 차원 쌍별 회전 (i = 0, 8, 16, …)` }, svg);
    for (let c = 0; c < N; c++) {
      const ii = c * 8, t2 = Math.pow(10000, (-2 * ii) / dModel), a = m * t2;
      const x = 390 + (c % 4) * 85, y = 95 + Math.floor(c / 4) * 120, r = 32;
      W.s("circle", { cx: x, cy: y, r, fill: "none", stroke: ii === i ? C.attn : C.border, "stroke-width": ii === i ? 2 : 1 }, svg);
      W.s("line", { x1: x, y1: y, x2: x + Math.cos(a) * r, y2: y - Math.sin(a) * r, stroke: C.attn, "stroke-width": 2.5, "stroke-linecap": "round" }, svg);
      W.s("text", { x, y: y + r + 16, "text-anchor": "middle", "font-size": 10.5, fill: C.sec, text: `i=${ii}` }, svg);
      W.s("text", { x, y: y + r + 29, "text-anchor": "middle", "font-size": 9.5, fill: C.sec, text: `${((a / (2 * Math.PI)) % 1 * 360).toFixed(0)}°` }, svg);
    }
    out.innerHTML = "";
    [[`${m - n}`, "상대 거리 m−n"], [`${(((m - n) * th) * 180 / Math.PI).toFixed(1)}°`, "추가 회전각 (m−n)θ"], [dot.toFixed(4), "q·k 내적"]].forEach(([b, s]) => out.append(W.h("div", {}, W.h("b", {}, b), W.h("span", {}, s))));
  }
  draw();
});
