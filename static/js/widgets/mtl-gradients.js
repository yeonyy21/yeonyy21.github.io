// multi-task learning: 공유 parameter 위에서 두 작업의 gradient가 충돌할 때
W.register("mtl-gradients", (host) => {
  W.head(host, "MTL — 두 작업의 gradient가 싸울 때", "2D vector 계산");
  const C = W.colors();
  let ang = 120, w = 0.5, mag = 1, pc = false;
  const ctl = W.controls(host);
  W.slider(ctl, { label: "g₂ 각도 (g₁과의 사이각)", min: 0, max: 180, value: ang, fmt: (v) => v + "°", on: (v) => { ang = v; draw(); } });
  W.slider(ctl, { label: "Task 2 weight λ", min: 0, max: 1, step: 0.01, value: w, fmt: (v) => v.toFixed(2), on: (v) => { w = v; draw(); } });
  W.slider(ctl, { label: "‖g₂‖", min: 0.3, max: 2, step: 0.05, value: mag, fmt: (v) => v.toFixed(2), on: (v) => { mag = v; draw(); } });
  W.button(ctl, "PCGrad 투영 OFF", (b) => { pc = !pc; b.textContent = "PCGrad 투영 " + (pc ? "ON" : "OFF"); draw(); });
  const stage = host.appendChild(W.h("div"));
  const out = host.appendChild(W.h("div", { class: "w-out" }));
  W.note(host, "공유 몸통(trunk)의 업데이트는 <b>g = (1−λ)g₁ + λg₂</b>입니다. 두 gradient의 사이각이 90°를 넘으면(코사인 &lt; 0) 한 작업을 위한 업데이트가 다른 작업의 loss를 올립니다. <b>PCGrad</b>는 충돌하는 성분을 상대 gradient의 법선 방향으로 투영해서 지웁니다. 보안 관점에서는 '유용성'과 '안전성'이 같은 parameter를 놓고 다투는 상황으로 볼 수 있습니다. 유해 fine-tuning과 emergent misalignment이 한 작업의 업데이트가 다른 행동을 망가뜨린 사례입니다.");
  function draw() {
    const g1 = [1, 0]; const a = ang * Math.PI / 180; let g2 = [Math.cos(a) * mag, Math.sin(a) * mag];
    const dot = (u, v) => u[0] * v[0] + u[1] * v[1];
    let g1p = g1.slice(), g2p = g2.slice();
    if (pc && dot(g1, g2) < 0) {
      const p1 = dot(g1, g2) / dot(g2, g2); g1p = [g1[0] - p1 * g2[0], g1[1] - p1 * g2[1]];
      const p2 = dot(g2, g1) / dot(g1, g1); g2p = [g2[0] - p2 * g1[0], g2[1] - p2 * g1[1]];
    }
    const g = [(1 - w) * g1p[0] + w * g2p[0], (1 - w) * g1p[1] + w * g2p[1]];
    const cos = dot(g1, g2) / Math.hypot(...g1) / Math.hypot(...g2);
    stage.innerHTML = "";
    const svg = W.svg(stage, 720, 300, "멀티태스크 gradient vector");
    const cx = 260, cy = 220, S = 140;
    W.s("circle", { cx, cy, r: S, fill: "none", stroke: C.border, "stroke-dasharray": "3 5" }, svg);
    if (cos < 0) W.s("path", { d: `M${cx} ${cy} L${cx + S} ${cy} A${S} ${S} 0 0 0 ${cx + Math.cos(a) * S} ${cy - Math.sin(a) * S} Z`, fill: C.attack, opacity: 0.1 }, svg);
    const arrow = (v, col, lab, wd = 3, dash = "") => {
      const x = cx + v[0] * S, y = cy - v[1] * S;
      W.s("line", { x1: cx, y1: cy, x2: x, y2: y, stroke: col, "stroke-width": wd, "stroke-linecap": "round", "stroke-dasharray": dash }, svg);
      W.s("circle", { cx: x, cy: y, r: wd + 1.5, fill: col }, svg);
      W.s("text", { x: x + 8, y: y - 6, "font-size": 12.5, "font-weight": 700, fill: col, text: lab }, svg);
    };
    arrow(g1, C.attn, "g₁ task 1", 2.5, pc ? "4 4" : ""); arrow(g2, C.paper, "g₂ task 2", 2.5, pc ? "4 4" : "");
    if (pc) { arrow(g1p, C.attn, "g₁'", 3); arrow(g2p, C.paper, "g₂'", 3); }
    arrow(g, C.model, "공유 업데이트 g", 4.5);
    // 작업별 loss 변화 막대
    const d1 = dot(g, g1), d2 = dot(g, g2), bx = 480;
    const bar = (y, lab, v, col) => {
      W.s("text", { x: bx, y, "font-size": 12, fill: C.pri, text: lab }, svg);
      W.s("line", { x1: bx + 110, x2: bx + 110, y1: y - 14, y2: y + 8, stroke: C.sec }, svg);
      W.s("rect", { x: v >= 0 ? bx + 110 : bx + 110 + v * 80, y: y - 10, width: Math.abs(v) * 80, height: 14, rx: 3, fill: v >= 0 ? C.defense : C.attack }, svg);
    };
    W.s("text", { x: bx, y: 70, "font-size": 11, fill: C.sec, text: "g·gᵢ > 0 → 그 작업의 loss 감소" }, svg);
    bar(110, "Task 1 개선도", d1, C.attn); bar(150, "Task 2 개선도", d2, C.paper);
    out.innerHTML = "";
    [[cos.toFixed(3), "cos(g₁, g₂)"], [cos < 0 ? "⚠ 충돌" : "협력", "gradient 관계"], [(d1 < 0 || d2 < 0) ? "한 작업이 희생됨" : "둘 다 개선", "이번 스텝 결과"]].forEach(([b, s], i) =>
      out.append(W.h("div", {}, W.h("b", { style: (i === 1 && cos < 0) || (i === 2 && (d1 < 0 || d2 < 0)) ? `color:${C.attack}` : "" }, b), W.h("span", {}, s))));
  }
  draw();
});
