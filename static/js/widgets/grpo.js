// GRPO — 같은 문제의 답 8개를 서로 비교해 advantage 계산 (표본 표준편차, trl과 같은 방식)
W.register("grpo", (host) => {
  W.head(host, "GRPO — 같은 문제를 푼 답끼리 비교하기", "답을 클릭해 정답/오답을 바꿔 보세요");
  const C = W.colors(), G = 8;
  let r = [1, 0, 0, 1, 0, 0, 0, 0], p = 0.25, scale = "std", seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const ctl = W.controls(host);
  W.slider(ctl, { label: "모델이 이 문제를 맞힐 확률", min: 0, max: 1, step: 0.05, value: p, fmt: (v) => Math.round(v * 100) + "%", on: (v) => { p = v; roll(); } });
  W.select(ctl, { label: "normalize", value: scale, options: [{ v: "std", t: "평균을 빼고 std로 나누기 (GRPO)" }, { v: "none", t: "평균만 빼기 (Dr. GRPO 방식)" }], on: (v) => { scale = v; draw(); } });
  W.button(ctl, "🎲 답 8개 다시 뽑기", () => roll());
  const out = host.appendChild(W.h("div", { class: "w-out" })), stage = host.appendChild(W.h("div"));
  function roll() { r = Array.from({ length: G }, () => (rnd() < p ? 1 : 0)); draw(); }
  function draw() {
    const m = r.reduce((a, b) => a + b, 0) / G, sd = Math.sqrt(r.reduce((a, b) => a + (b - m) ** 2, 0) / (G - 1));
    const adv = r.map((x) => (scale === "std" ? (x - m) / (sd + 1e-4) : x - m)), dead = sd === 0;
    out.innerHTML = "";
    [[`${r.filter(Boolean).length} / ${G}`, "정답 수", C.defense], [m.toFixed(3), "그룹 평균 (baseline)", C.attn], [sd.toFixed(3), "std", C.model], [dead ? "없음" : "있음", "이 문제에서 배울 것", dead ? C.attack : C.defense]].forEach(([v, s, c]) => out.append(W.h("div", {}, W.h("b", { style: `color:${c}` }, v), W.h("span", {}, s))));
    stage.innerHTML = "";
    const svg = W.svg(stage, 720, 290, "답 8개의 reward와 advantage"), mid = 185, u = scale === "std" ? 36 : 85;
    W.s("text", { x: 12, y: 18, "font-size": 11.5, fill: C.sec, text: "reward" }, svg);
    W.s("text", { x: 12, y: 86, "font-size": 11.5, fill: C.sec, text: "advantage" }, svg);
    W.s("line", { x1: 12, x2: 708, y1: mid, y2: mid, stroke: C.sec }, svg);
    r.forEach((x, i) => {
      const cx = 60 + i * 86, a = adv[i], h = Math.abs(a) * u, col = x ? C.defense : C.attack;
      const g = W.s("g", { style: "cursor:pointer", tabindex: 0, role: "button", "aria-label": `답 ${i + 1} 바꾸기` }, svg);
      W.s("rect", { x: cx - 32, y: 26, width: 64, height: 40, rx: 9, fill: col, "fill-opacity": 0.16, stroke: col, "stroke-width": 1.6 }, g);
      W.s("text", { x: cx, y: 51, "text-anchor": "middle", "font-size": 14, "font-weight": 700, fill: col, text: x ? "✓ 1" : "✗ 0" }, g);
      const flip = () => { r[i] = 1 - r[i]; draw(); };
      g.addEventListener("click", flip); g.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); flip(); } });
      if (h > 0.5) W.s("rect", { x: cx - 22, y: a > 0 ? mid - h : mid, width: 44, height: h, rx: 5, fill: a > 0 ? C.defense : C.attack }, svg);
      W.s("text", { x: cx, y: a > 0 ? mid - h - 7 : mid + h + 17, "text-anchor": "middle", "font-size": 12.5, "font-weight": 700, fill: C.pri, text: (a > 0 ? "+" : "") + a.toFixed(2) }, svg);
      W.s("text", { x: cx, y: 280, "text-anchor": "middle", "font-size": 11.5, fill: C.sec, text: "답 " + (i + 1) }, svg);
    });
    if (dead) W.s("text", { x: 360, y: 130, "text-anchor": "middle", "font-size": 14, "font-weight": 700, fill: C.attack, text: "모두 같은 점수 → advantage가 전부 0 → gradient도 0" }, svg);
  }
  draw();
  W.note(host, "초록 막대인 답은 확률을 <b>올리고</b>, 빨간 막대인 답은 확률을 <b>내립니다</b>. 확률을 0%나 100%로 두면 비교할 상대가 없어서 아무것도 배우지 못합니다. 정답이 1개뿐일 때 그 답의 막대가 가장 길어지는 것도 확인해 보세요.");
});
