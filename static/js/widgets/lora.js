// LoRA — 큰 update 행렬을 얇은 두 행렬의 곱으로 근사 (SVD로 구한 rank-r 최선값)
W.register("lora", (host) => {
  W.head(host, "LoRA — 큰 변화를 얇은 행렬 두 개로", "20 × 20 toy 행렬 · 실제 SVD 계산");
  const C = W.colors(), n = 20;
  let k = 3, r = 2, noise = 0.05;
  const ctl = W.controls(host);
  W.slider(ctl, { label: "LoRA rank r", min: 1, max: 12, value: r, on: (v) => { r = v; draw(); } });
  W.slider(ctl, { label: "필요한 변화의 진짜 rank", min: 1, max: 10, value: k, on: (v) => { k = v; build(); draw(); } });
  W.slider(ctl, { label: "잡음", min: 0, max: 0.4, step: 0.05, value: noise, fmt: (v) => v.toFixed(2), on: (v) => { noise = v; build(); draw(); } });
  const out = host.appendChild(W.h("div", { class: "w-out" })), stage = host.appendChild(W.h("div"));
  let M, U, S, V;
  function build() {
    let s = 11; const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647), gs = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(6.2831853 * rnd());
    M = Array.from({ length: n }, () => new Array(n).fill(0));
    for (let q = 0; q < k; q++) { const a = Array.from({ length: n }, gs), b = Array.from({ length: n }, gs), w = 0.75 ** q; for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) M[i][j] += w * a[i] * b[j]; }
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) M[i][j] += noise * 2 * gs();
    // MᵀM의 고유분해 (Jacobi)
    const A = M.map((_, i) => M.map((_, j) => { let t = 0; for (let q = 0; q < n; q++) t += M[q][i] * M[q][j]; return t; }));
    const Q = A.map((_, i) => A.map((_, j) => (i === j ? 1 : 0)));
    for (let sw = 0; sw < 14; sw++) for (let a = 0; a < n; a++) for (let b = a + 1; b < n; b++) {
      if (Math.abs(A[a][b]) < 1e-11) continue;
      const t0 = (A[b][b] - A[a][a]) / (2 * A[a][b]), t = Math.sign(t0 || 1) / (Math.abs(t0) + Math.sqrt(t0 * t0 + 1)), c = 1 / Math.sqrt(t * t + 1), d = t * c;
      for (let q = 0; q < n; q++) { const x = A[q][a], y = A[q][b]; A[q][a] = c * x - d * y; A[q][b] = d * x + c * y; }
      for (let q = 0; q < n; q++) { const x = A[a][q], y = A[b][q]; A[a][q] = c * x - d * y; A[b][q] = d * x + c * y; }
      for (let q = 0; q < n; q++) { const x = Q[q][a], y = Q[q][b]; Q[q][a] = c * x - d * y; Q[q][b] = d * x + c * y; }
    }
    const ord = A.map((_, i) => i).sort((x, y) => A[y][y] - A[x][x]);
    S = ord.map((i) => Math.sqrt(Math.max(0, A[i][i]))); V = ord.map((i) => Q.map((row) => row[i]));
    U = V.map((v, q) => M.map((row) => row.reduce((t, x, j) => t + x * v[j], 0) / (S[q] || 1)));
  }
  function draw() {
    const R = M.map((_, i) => M.map((_, j) => { let t = 0; for (let q = 0; q < r; q++) t += S[q] * U[q][i] * V[q][j]; return t; }));
    const tot = S.reduce((a, x) => a + x * x, 0), cap = S.slice(0, r).reduce((a, x) => a + x * x, 0) / tot, d = 4096;
    out.innerHTML = "";
    [[(cap * 100).toFixed(1) + "%", "담아낸 변화의 비율", cap > 0.95 ? C.defense : C.model], [`${n * n} → ${2 * n * r}`, "toy 행렬의 숫자 개수", C.attn], [`${(2 * d * r / 1000).toFixed(0)}K`, "4096 × 4096 layer라면 (원래 16.8M)", C.attn], [(200 * r / d).toFixed(2) + "%", "원래 대비 비율", C.pri]].forEach(([v, s, c]) => out.append(W.h("div", {}, W.h("b", { style: `color:${c}` }, v), W.h("span", {}, s))));
    stage.innerHTML = "";
    const svg = W.svg(stage, 720, 300, "목표 행렬과 LoRA 근사"), cs = 9.4, mx = Math.max(...M.flat().map(Math.abs));
    const map = (X, x0, title, sub) => {
      W.s("text", { x: x0 + (n * cs) / 2, y: 20, "text-anchor": "middle", "font-size": 13, "font-weight": 700, fill: C.pri, text: title }, svg);
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) W.s("rect", { x: x0 + j * cs, y: 32 + i * cs, width: cs - 0.6, height: cs - 0.6, fill: X[i][j] > 0 ? C.attn : C.paper, "fill-opacity": Math.min(1, Math.abs(X[i][j]) / mx * 1.5).toFixed(3) }, svg);
      W.s("text", { x: x0 + (n * cs) / 2, y: 238, "text-anchor": "middle", "font-size": 11.5, fill: C.sec, text: sub }, svg);
    };
    map(M, 16, "필요한 변화 ΔW", "20 × 20"); map(R, 266, "B × A", `(20 × ${r}) × (${r} × 20)`); map(M.map((row, i) => row.map((x, j) => x - R[i][j])), 516, "놓친 부분", "ΔW − BA");
    W.s("text", { x: 235, y: 132, "text-anchor": "middle", "font-size": 22, fill: C.sec, text: "≈" }, svg);
    const bw = 32; S.slice(0, 20).forEach((x, i) => W.s("rect", { x: 26 + i * (bw + 2), y: 288 - (x / S[0]) * 34, width: bw, height: Math.max(1, (x / S[0]) * 34), rx: 2, fill: i < r ? C.defense : C.border }, svg));
  }
  build(); draw();
  W.note(host, "아래 막대는 ΔW의 <b>singular value</b>입니다. 초록색은 LoRA가 담은 성분, 회색은 버린 성분입니다. r을 진짜 rank까지 올리면 오른쪽 그림이 거의 비고, 그 뒤로는 r을 더 올려도 잡음만 외웁니다. 실제 LoRA는 SVD가 아니라 학습으로 A와 B를 찾으므로 이 그림은 <b>도달할 수 있는 최선</b>입니다.");
});
