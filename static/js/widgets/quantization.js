// quantization: 격자에 스냅되는 weight + 같은 quantization 값 안에 숨는 공격(Exploiting LLM Quantization의 아이디어)
W.register("quantization", (host) => {
  W.head(host, "quantization — 연속값을 격자에 맞추기", "absmax 대칭 quantization · 실제 계산");
  const C = W.colors();
  let bits = 4, attack = false, shift = 0;
  const r = W.rng(3);
  const w = Array.from({ length: 48 }, () => W.gauss(r) * 0.45);
  const ctl = W.controls(host);
  W.slider(ctl, { label: "비트 수", min: 2, max: 8, value: bits, fmt: (v) => `INT${v}`, on: (v) => { bits = v; draw(); } });
  W.button(ctl, "⚔ 공격 구간 보기", (b) => { attack = !attack; b.classList.toggle("on", attack); draw(); }, "danger");
  W.slider(ctl, { label: "FP weight 이동 (구간 내)", min: -0.49, max: 0.49, step: 0.01, value: 0, fmt: (v) => v.toFixed(2) + "Δ", on: (v) => { shift = v; draw(); } });
  const stage = host.appendChild(W.h("div"));
  const out = host.appendChild(W.h("div", { class: "w-out" }));
  W.note(host, "absmax quantization에서는 Δ = max|w| / (2<sup>b−1</sup>−1)이고, q = round(w/Δ)·Δ입니다. <b>여러 실수 값이 같은 정수로 떨어지므로</b> quantization은 다대일 함수입니다. 공격 구간을 켜면 한 weight가 같은 quantization 값을 유지하는 구간 [q−Δ/2, q+Δ/2]이 보입니다. 공격자는 이 구간 안에서 FP weight를 움직여 <b>FP 모델은 정상, quantization 모델은 악성</b>이 되게 만들 수 있습니다(Egashira et al. 2024). 슬라이더를 움직여도 quantization 값(◆)은 그대로입니다.");
  function draw() {
    const qmax = 2 ** (bits - 1) - 1;
    const amax = Math.max(...w.map(Math.abs));
    const D = amax / qmax;
    const ww = w.slice(); const tgt = 7; ww[tgt] = Math.round(w[tgt] / D) * D + shift * D;
    const q = ww.map((x) => Math.max(-qmax, Math.min(qmax, Math.round(x / D))) * D);
    const mse = ww.reduce((s, x, i) => s + (x - q[i]) ** 2, 0) / ww.length;
    stage.innerHTML = "";
    const svg = W.svg(stage, 720, 220, "weight quantization 수직선");
    const L = 30, Wd = 660, xs = (v) => L + (v + amax * 1.05) / (2 * amax * 1.05) * Wd;
    for (let k = -qmax; k <= qmax; k++) {
      if (qmax > 40 && k % 8) continue;
      W.s("line", { x1: xs(k * D), x2: xs(k * D), y1: 40, y2: 170, stroke: C.border }, svg);
    }
    W.s("line", { x1: L, x2: L + Wd, y1: 105, y2: 105, stroke: C.sec }, svg);
    if (attack) {
      const qv = q[tgt];
      W.s("rect", { x: xs(qv - D / 2), y: 40, width: xs(qv + D / 2) - xs(qv - D / 2), height: 130, fill: C.attack, opacity: 0.14, stroke: C.attack, "stroke-dasharray": "4 3" }, svg);
      W.s("text", { x: xs(qv), y: 32, "text-anchor": "middle", "font-size": 11, fill: C.attack, text: "같은 quantization 값으로 떨어지는 구간" }, svg);
    }
    ww.forEach((x, i) => {
      const y = 60 + (i % 8) * 6, hl = attack && i === tgt;
      W.s("line", { x1: xs(x), y1: y, x2: xs(q[i]), y2: 150, stroke: hl ? C.attack : C.paper, opacity: hl ? 1 : 0.35, "stroke-width": hl ? 2 : 1 }, svg);
      W.s("circle", { cx: xs(x), cy: y, r: hl ? 5 : 3.2, fill: hl ? C.attack : C.paper }, svg);
      W.s("rect", { x: xs(q[i]) - 4, y: 146, width: 8, height: 8, transform: `rotate(45 ${xs(q[i])} 150)`, fill: hl ? C.attack : C.attn }, svg);
    });
    W.s("text", { x: L, y: 195, "font-size": 11, fill: C.sec, text: "● FP weight    ◆ quantization 값" }, svg);
    out.innerHTML = "";
    [[`${2 * qmax + 1}`, "표현 가능한 값의 수"], [D.toFixed(4), "스텝 Δ"], [mse.toExponential(2), "평균 제곱 오차"], [`${(16 / bits).toFixed(1)}×`, "BF16 대비 메모리 절감"]].forEach(([b, s]) => out.append(W.h("div", {}, W.h("b", {}, b), W.h("span", {}, s))));
  }
  draw();
});
