// Flow matching / MeanFlow / diffusion — 점 8개 데이터에 대한 정확한 marginal velocity로 계산 (신경망 없음)
// 규칙: t=0 데이터, t=1 noise, z_t = (1-t)x + tε, v = ε - x  (MeanFlow 논문과 같은 방향)
W.register("flow-field", (host, opts) => {
  const mode = opts.mode || "fm";
  const T = { fm: ["Flow matching — noise가 데이터로 흘러가는 길", "정확한 velocity field · 신경망 없음"], compare: ["Flow Matching과 MeanFlow — 한 걸음의 차이", "정확한 v와 u로 계산"], forward: ["데이터에 noise를 섞는 두 가지 길", "같은 점, 같은 noise"] }[mode];
  W.head(host, ...T);
  const P = 300, NP = 150, FINE = 160, X = Array.from({ length: 8 }, (_, i) => { const a = (i / 8) * 2 * Math.PI + 0.2, r = i % 2 ? 1.25 : 2.1; return [r * Math.cos(a), r * Math.sin(a)]; });
  let s = 77; const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647), gs = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(6.2831853 * rnd());
  const Z = Array.from({ length: NP }, () => [gs(), gs()]), own = Z.map(() => Math.floor(rnd() * X.length));
  let n = mode === "compare" ? 1 : 4, t = mode === "forward" ? 0.4 : 0, field = true, raf = 0;
  // 위치 z, 시각 t에서의 marginal velocity: v = (z - E[x|z]) / t
  const vel = (z, tt) => {
    let mx = 0, my = 0, sw = 0; const q = X.map((x) => -((z[0] - (1 - tt) * x[0]) ** 2 + (z[1] - (1 - tt) * x[1]) ** 2) / (2 * tt * tt)), top = Math.max(...q);
    X.forEach((x, i) => { const w = Math.exp(q[i] - top); sw += w; mx += w * x[0]; my += w * x[1]; });
    return [(z[0] - mx / sw) / tt, (z[1] - my / sw) / tt];
  };
  const euler = (k) => Z.map((z0) => { const pth = [z0]; let z = z0; for (let i = 0; i < k; i++) { const tt = 1 - i / k, v = vel(z, tt); z = [z[0] - v[0] / k, z[1] - v[1] / k]; pth.push(z); } return pth; });
  const at = (pth, tt) => { const k = pth.length - 1, f = (1 - tt) * k, i = Math.min(k - 1, Math.floor(f)), a = f - i; return [pth[i][0] * (1 - a) + pth[i + 1][0] * a, pth[i][1] * (1 - a) + pth[i + 1][1] * a]; };
  const fine = mode === "forward" ? null : euler(FINE); let A, B;
  const build = () => { if (mode === "forward") return; A = euler(n); B = mode === "fm" ? fine : fine.map((f) => Array.from({ length: n + 1 }, (_, i) => at(f, 1 - i / n))); };
  const miss = (paths) => { const e = paths.map((p) => p[p.length - 1]).map((z) => Math.min(...X.map((x) => Math.hypot(z[0] - x[0], z[1] - x[1])))); return e.reduce((a, b) => a + b, 0) / e.length; };
  const ab = Array.from({ length: 1001 }, () => 1); for (let i = 1; i <= 1000; i++) ab[i] = ab[i - 1] * (1 - (1e-4 + (0.02 - 1e-4) * (i - 1) / 999));

  const ctl = W.controls(host); let sT;
  if (mode !== "forward") W.slider(ctl, { label: "step 수 (NFE)", min: 1, max: 30, value: n, on: (v) => { n = v; build(); draw(); } });
  sT = W.slider(ctl, { label: mode === "forward" ? "noise의 양 t" : "시각 t (1 = noise, 0 = 데이터)", min: 0, max: 1, step: 0.01, value: t, fmt: (v) => v.toFixed(2), on: (v) => { stop(); t = v; draw(); } });
  const stop = () => { cancelAnimationFrame(raf); raf = 0; };
  W.button(ctl, "▶ 재생", () => {
    stop(); if (matchMedia("(prefers-reduced-motion: reduce)").matches) { t = mode === "forward" ? 1 : 0; sT.set(t); return draw(); }
    const t0 = performance.now(); const tick = (now) => { const f = Math.min(1, (now - t0) / 2600); t = mode === "forward" ? f : 1 - f; sT.set(t); draw(); if (f < 1) raf = requestAnimationFrame(tick); }; raf = requestAnimationFrame(tick);
  });
  if (mode !== "forward") W.button(ctl, "화살표 켜기/끄기", () => { field = !field; draw(); });
  const out = host.appendChild(W.h("div", { class: "w-out" })), cv = host.appendChild(W.h("canvas", { role: "img", "aria-label": T[0], style: "width:100%;height:auto;display:block;aspect-ratio:720/350" }));
  const dpr = Math.min(2, window.devicePixelRatio || 1); cv.width = 720 * dpr; cv.height = 350 * dpr;
  const g = cv.getContext("2d");
  function draw() {
    const C = W.colors(), S = 46, px = (x0, z) => [x0 + P / 2 + z[0] * S, 34 + P / 2 - z[1] * S];
    g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, 720, 350);
    const panel = (x0, title, pos, paths, col, arrows) => {
      g.save(); g.strokeStyle = C.border; g.lineWidth = 1; g.beginPath(); g.roundRect(x0, 34, P, P, 10); g.stroke(); g.clip();
      if (arrows && t > 0.02) for (let i = 0; i < 13; i++) for (let j = 0; j < 13; j++) {
        const z = [(i - 6) * 0.5, (j - 6) * 0.5], v = vel(z, t), m = Math.hypot(...v), L = Math.min(0.42, m * 0.16) / (m || 1), a = px(x0, z), b = px(x0, [z[0] - v[0] * L, z[1] - v[1] * L]);
        g.strokeStyle = C.sec; g.globalAlpha = 0.45; g.beginPath(); g.moveTo(...a); g.lineTo(...b); g.stroke(); g.fillStyle = C.sec; g.beginPath(); g.arc(b[0], b[1], 1.6, 0, 7); g.fill();
      }
      if (paths) { g.strokeStyle = col; g.globalAlpha = 0.22; g.lineWidth = 1; paths.forEach((p) => { g.beginPath(); const k = p.length - 1, last = (1 - t) * k; g.moveTo(...px(x0, p[0])); for (let i = 1; i <= Math.floor(last); i++) g.lineTo(...px(x0, p[i])); g.lineTo(...px(x0, at(p, t))); g.stroke(); }); }
      g.globalAlpha = 1; X.forEach((x) => { const [a, b] = px(x0, x); g.strokeStyle = C.model; g.lineWidth = 2; g.beginPath(); g.arc(a, b, 9, 0, 7); g.stroke(); });
      g.fillStyle = col; g.globalAlpha = 0.85; pos.forEach((z) => { const [a, b] = px(x0, z); g.beginPath(); g.arc(a, b, 3, 0, 7); g.fill(); });
      g.restore(); g.fillStyle = C.pri; g.font = "700 13.5px Pretendard, sans-serif"; g.textAlign = "center"; g.fillText(title, x0 + P / 2, 22);
    };
    const cards = [];
    if (mode === "forward") {
      const k = Math.round(t * 1000), a = Math.sqrt(ab[k]), b = Math.sqrt(1 - ab[k]);
      panel(30, "Flow matching: (1−t)·x + t·ε", Z.map((e, i) => [0, 1].map((d) => (1 - t) * X[own[i]][d] + t * e[d])), null, C.attn);
      panel(390, "DDPM: √ᾱ·x + √(1−ᾱ)·ε", Z.map((e, i) => [0, 1].map((d) => a * X[own[i]][d] + b * e[d])), null, C.paper);
      cards.push([(1 - t).toFixed(2), "FM: 남은 데이터", C.attn], [t.toFixed(2), "FM: 섞인 noise", C.attn], [a.toFixed(2), "DDPM: 남은 데이터 √ᾱ", C.paper], [b.toFixed(2), "DDPM: 섞인 noise √(1−ᾱ)", C.paper]);
    } else {
      panel(30, `Flow Matching · Euler ${n} step`, A.map((p) => at(p, t)), A, C.attn, field);
      panel(390, mode === "fm" ? `거의 정확한 답 · ${FINE} step` : `MeanFlow · ${n} step (이상적인 u)`, B.map((p) => at(p, t)), B, C.defense, field && mode === "fm");
      const ea = miss(A), eb = miss(B);
      cards.push([n + "번", "모델 호출 수 (NFE)", C.pri], [ea.toFixed(3), "Flow Matching: 데이터까지 평균 거리", ea > 0.1 ? C.attack : C.defense], [eb.toFixed(3), mode === "fm" ? `${FINE} step의 거리` : "MeanFlow: 데이터까지 평균 거리", C.defense]);
    }
    out.innerHTML = ""; cards.forEach(([v, l, c]) => out.append(W.h("div", {}, W.h("b", { style: `color:${c}` }, v), W.h("span", {}, l))));
  }
  build(); draw(); W.onTheme(draw);
  W.note(host, {
    fm: "노란 원 8개가 데이터, 움직이는 점이 sample입니다. 화살표는 지금 시각 t에서의 velocity 방향(데이터 쪽)입니다. step을 <b>1</b>로 줄이면 모든 점이 한가운데로 모입니다. t = 1에서 보이는 방향은 <b>모든 데이터의 평균</b>을 가리키기 때문입니다.",
    compare: "둘 다 step 1에서 시작합니다. Flow Matching은 <b>출발할 때의 방향</b>으로 끝까지 직진하고, MeanFlow는 <b>도착점까지의 평균 방향</b>으로 갑니다. 여기서는 학습 대신 ODE를 정밀하게 풀어 u를 구했으므로, 오른쪽은 MeanFlow가 완벽히 학습되었을 때의 모습입니다.",
    forward: "t = 1이면 두 방법 모두 순수한 noise가 됩니다. 중간 모습은 다릅니다. DDPM은 두 계수의 제곱의 합이 1이고(크기 유지), flow matching은 두 계수의 합이 1입니다(직선).",
  }[mode]);
});
