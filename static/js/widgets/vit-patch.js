// ViT patch — 이미지를 patch로 자르고 한 줄로 세우기 + pixel 유사도
W.register("vit-patch", (host) => {
  W.head(host, "이미지를 단어처럼 — patch로 자르기", "patch를 클릭해 보세요");
  const N = 224; let ps = 32, sel = null;
  const ctl = W.controls(host);
  W.select(ctl, { label: "patch 크기", value: "32", options: ["56", "32", "16", "14", "8"].map((v) => ({ v, t: `${v} × ${v}` })), on: (v) => { ps = +v; sel = null; feats(); draw(); } });
  W.button(ctl, "선택 해제", () => { sel = null; draw(); });
  const out = host.appendChild(W.h("div", { class: "w-out" })), cv = host.appendChild(W.h("canvas", { role: "img", "aria-label": "patch로 나눈 이미지와 patch 순서", style: "width:100%;height:auto;display:block;cursor:pointer;aspect-ratio:720/330" }));
  const dpr = Math.min(2, window.devicePixelRatio || 1); cv.width = 720 * dpr; cv.height = 330 * dpr;
  // 직접 그린 장면: 밤하늘, 달, 산, 집
  const src = document.createElement("canvas"); src.width = src.height = N; const q = src.getContext("2d", { willReadFrequently: true });
  let gr = q.createLinearGradient(0, 0, 0, N); gr.addColorStop(0, "#14204a"); gr.addColorStop(0.6, "#5a4a8a"); gr.addColorStop(1, "#e08a6a"); q.fillStyle = gr; q.fillRect(0, 0, N, N);
  q.fillStyle = "#fff6d0"; q.beginPath(); q.arc(168, 48, 22, 0, 7); q.fill();
  q.fillStyle = "#ffffff"; [[20, 22], [58, 40], [92, 16], [120, 58], [36, 74], [206, 100], [136, 26]].forEach(([x, y]) => q.fillRect(x, y, 2.5, 2.5));
  q.fillStyle = "#2a2f5a"; q.beginPath(); q.moveTo(0, 160); q.lineTo(60, 92); q.lineTo(112, 150); q.lineTo(160, 104); q.lineTo(N, 168); q.lineTo(N, N); q.lineTo(0, N); q.fill();
  q.fillStyle = "#1c5a44"; q.beginPath(); q.ellipse(112, 226, 170, 46, 0, 0, 7); q.fill();
  q.fillStyle = "#c8553d"; q.fillRect(84, 150, 52, 40); q.fillStyle = "#7a2e22"; q.beginPath(); q.moveTo(76, 152); q.lineTo(110, 122); q.lineTo(144, 152); q.fill(); q.fillStyle = "#ffd873"; q.fillRect(94, 160, 12, 12); q.fillRect(114, 160, 12, 12);
  let F = [], g = N / ps;
  function feats() { g = Math.floor(N / ps); F = []; for (let i = 0; i < g; i++) for (let j = 0; j < g; j++) { const d = q.getImageData(j * ps, i * ps, ps, ps).data, f = [0, 0, 0]; for (let k = 0; k < d.length; k += 4) { f[0] += d[k]; f[1] += d[k + 1]; f[2] += d[k + 2]; } F.push(f.map((x) => x / (ps * ps) / 255 - 0.4)); } }
  const sim = (a, b) => { const d = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]); return Math.exp(-d * d * 28); };
  const c = cv.getContext("2d"), IX = 14, IY = 30, IS = 280;
  function draw() {
    const C = W.colors(), n = g * g, cell = IS / g; c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, 720, 330);
    c.font = "700 13px Pretendard, sans-serif"; c.fillStyle = C.pri; c.textAlign = "left"; c.fillText("이미지 224 × 224", IX, 18); c.fillText(`한 줄로 세운 patch ${n}개`, 340, 18);
    c.drawImage(src, 0, 0, g * ps, g * ps, IX, IY, IS, IS);
    const S = sel == null ? null : F.map((f) => sim(f, F[sel]));
    for (let i = 0; i < g; i++) for (let j = 0; j < g; j++) { const k = i * g + j; if (S) { c.fillStyle = `rgba(4,8,18,${(0.86 * (1 - S[k])).toFixed(3)})`; c.fillRect(IX + j * cell, IY + i * cell, cell, cell); } c.strokeStyle = "rgba(255,255,255,.28)"; c.lineWidth = g > 16 ? 0.4 : 1; c.strokeRect(IX + j * cell, IY + i * cell, cell, cell); }
    const W0 = 366, H0 = 280, per = Math.ceil(Math.sqrt((n * W0) / H0)), sz = Math.min(W0 / per, H0 / Math.ceil(n / per)), gap = sz > 14 ? 3 : 1;
    for (let k = 0; k < n; k++) { const x = 340 + (k % per) * sz, y = IY + Math.floor(k / per) * sz; c.globalAlpha = S ? 0.14 + 0.86 * S[k] : 1; c.drawImage(src, (k % g) * ps, Math.floor(k / g) * ps, ps, ps, x, y, sz - gap, sz - gap); c.globalAlpha = 1; if (sz > 30) { c.fillStyle = "rgba(0,0,0,.55)"; c.fillRect(x, y, 18, 13); c.fillStyle = "#fff"; c.font = "10px JetBrains Mono, monospace"; c.fillText(k + 1, x + 3, y + 10); } }
    if (sel != null) { c.strokeStyle = C.attack; c.lineWidth = 3; c.strokeRect(IX + (sel % g) * cell, IY + Math.floor(sel / g) * cell, cell, cell); }
    out.innerHTML = ""; [[n + "개", "token 수 (224² ÷ patch²)", C.attn], [(3 * ps * ps).toLocaleString(), "patch 하나의 숫자 개수 (P² × 3)", C.model], [((n * n) / 1000).toFixed(n > 100 ? 0 : 1) + "K", "attention 점수표의 칸 수 n²", n > 500 ? C.attack : C.pri]].forEach(([v, l, col]) => out.append(W.h("div", {}, W.h("b", { style: `color:${col}` }, v), W.h("span", {}, l))));
  }
  cv.addEventListener("click", (e) => { const b = cv.getBoundingClientRect(), x = ((e.clientX - b.left) / b.width) * 720 - IX, y = ((e.clientY - b.top) / b.height) * 330 - IY; if (x < 0 || y < 0 || x >= IS || y >= IS) return; sel = Math.floor((y / IS) * g) * g + Math.floor((x / IS) * g); draw(); });
  feats(); draw(); W.onTheme(draw);
  W.note(host, "patch를 클릭하면 <b>평균 색이 비슷한</b> patch가 밝게 남습니다. 실제 ViT의 attention은 색이 아니라 학습된 query와 key로 비교하지만, 멀리 떨어진 patch끼리 첫 layer부터 바로 연결된다는 점은 같습니다. patch를 작게 자르면 자세히 볼 수 있는 대신 n²이 폭발합니다.");
});
