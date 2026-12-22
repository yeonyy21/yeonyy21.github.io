// logit 부분공간 → SVD로 hidden dimension 복원 (Carlini et al. 2024 핵심 아이디어를 실제 계산으로)
W.register("logit-subspace", (host) => {
  W.head(host, "logit만 보고 hidden dimension h 알아내기", "실제 SVD 계산 · 작은 차원");
  const C = W.colors();
  const V = 64, n = 48;
  let h = 12, noise = 0.01, seed = 1;
  const ctl = W.controls(host);
  W.slider(ctl, { label: "숨겨진 hidden dimension h", min: 2, max: 40, value: h, on: (v) => { h = v; draw(); } });
  W.slider(ctl, { label: "출력 노이즈", min: 0, max: 0.5, step: 0.005, value: noise, fmt: (v) => v.toFixed(3), on: (v) => { noise = v; draw(); } });
  W.button(ctl, "🔁 새 모델", () => { seed++; draw(); });
  const stage = host.appendChild(W.h("div"));
  const out = host.appendChild(W.h("div", { class: "w-out" }));
  W.note(host, `공격자는 서로 다른 prompt n = ${n}개를 보내고 길이 v = ${V}의 logit vector를 쌓아 행렬 Q(n×v)를 만듭니다. 모델 내부에서는 Q = H·Wᵀ (H: n×h hidden state, W: v×h LM head)이므로 <b>rank(Q) ≤ h</b>입니다. singular value를 크기순으로 그리면 <b>h번째 다음에서 절벽</b>이 생기고, 그 위치가 비공개 모델의 hidden dimension입니다. 논문은 이 방법으로 OpenAI ada와 babbage의 hidden dimension(1024, 2048)을 확인했습니다. 노이즈를 키우면 절벽이 흐려지는데, 출력에 잡음을 넣는 방어가 이것을 노립니다.`);

  // 대칭행렬 고유값 (Jacobi)
  function eigSym(A) {
    const N = A.length, a = A.map((r) => r.slice());
    for (let sweep = 0; sweep < 60; sweep++) {
      let off = 0;
      for (let p = 0; p < N; p++) for (let q = p + 1; q < N; q++) off += a[p][q] * a[p][q];
      if (off < 1e-18) break;
      for (let p = 0; p < N; p++) for (let q = p + 1; q < N; q++) {
        if (Math.abs(a[p][q]) < 1e-14) continue;
        const th = (a[q][q] - a[p][p]) / (2 * a[p][q]);
        const t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < N; k++) { const akp = a[k][p], akq = a[k][q]; a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq; }
        for (let k = 0; k < N; k++) { const apk = a[p][k], aqk = a[q][k]; a[p][k] = c * apk - s * aqk; a[q][k] = s * apk + c * aqk; }
      }
    }
    return a.map((r, i) => r[i]);
  }
  function draw() {
    const r = W.rng(seed * 977 + h);
    const H = Array.from({ length: n }, () => Array.from({ length: h }, () => W.gauss(r)));
    const Wm = Array.from({ length: V }, () => Array.from({ length: h }, () => W.gauss(r)));
    const Q = H.map((hr) => Wm.map((wr) => hr.reduce((s, x, k) => s + x * wr[k], 0) + W.gauss(r) * noise * Math.sqrt(h)));
    const G = Q.map((a) => Q.map((b) => a.reduce((s, x, k) => s + x * b[k], 0)));
    const sv = eigSym(G).map((x) => Math.sqrt(Math.max(x, 0))).sort((a, b) => b - a);
    let best = 1, gap = 0;
    for (let i = 0; i < sv.length - 1; i++) { const g = Math.log10(sv[i] + 1e-12) - Math.log10(sv[i + 1] + 1e-12); if (g > gap) { gap = g; best = i + 1; } }
    stage.innerHTML = "";
    const svg = W.svg(stage, 720, 260, "singular value 분포");
    const L = 50, Wd = 640, T0 = 16, Hh = 200;
    const lmax = Math.log10(sv[0]), lmin = Math.log10(Math.max(sv[sv.length - 1], sv[0] * 1e-8));
    const ys = (v) => T0 + (lmax - Math.log10(Math.max(v, 1e-12))) / (lmax - lmin || 1) * Hh;
    const bw = Wd / sv.length;
    sv.forEach((v, i) => {
      const y = Math.min(T0 + Hh, ys(v));
      W.s("rect", { x: L + i * bw + 1, y, width: bw - 2, height: T0 + Hh - y + 2, rx: 2, fill: i < best ? C.attn : C.sec, opacity: i < best ? 0.9 : 0.35 }, svg);
    });
    W.s("line", { x1: L + best * bw, x2: L + best * bw, y1: T0 - 6, y2: T0 + Hh + 4, stroke: C.attack, "stroke-width": 2, "stroke-dasharray": "5 4" }, svg);
    W.s("text", { x: L + best * bw + 6, y: T0 + 10, "font-size": 12, "font-weight": 700, fill: C.attack, text: `절벽 → ĥ = ${best}` }, svg);
    W.s("text", { x: L, y: T0 + Hh + 22, "font-size": 10.5, fill: C.sec, text: "singular value 인덱스 (큰 순서) →      세로축: log 스케일" }, svg);
    out.innerHTML = "";
    [[h, "실제 hidden dimension (비밀)"], [best, "복원한 차원 ĥ"], [best === h ? "✓ 성공" : "✗ 실패", "공격 결과"]].forEach(([b, s], i) =>
      out.append(W.h("div", {}, W.h("b", { style: i === 2 ? `color:${best === h ? C.defense : C.attack}` : "" }, String(b)), W.h("span", {}, s))));
  }
  draw();
});
