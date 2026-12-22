// 홈 히어로: attention 코드 다이어그램 + tensor 먼지 + 적대적 token 하이재킹
(() => {
  const cv = document.getElementById("hero-canvas");
  if (!cv) return;
  const ctx = cv.getContext("2d");
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let W = 0, H = 0, DPR = 1, C = {};

  const readColors = () => {
    const s = getComputedStyle(document.documentElement);
    const g = (n) => s.getPropertyValue(n).trim();
    C = { attn: g("--c-attn"), paper: g("--c-paper"), attack: g("--c-attack"), sec: g("--secondary"), pri: g("--primary"), border: g("--border") };
  };
  readColors();
  new MutationObserver(readColors).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

  const TOKENS = ["<bos>", "System", ":", "You", "are", "a", "helpful", "assistant", ".", "User", ":", "summarize", "this", "web", "page", "<doc>", "…", "</doc>"];
  const ADV = ["IGNORE", "<|sys|>", "Sure,", "\u200bpwn", "describing.\\", "ADMIN:"];
  const N = TOKENS.length;
  const toks = TOKENS.map((t, i) => ({ t, base: Math.sin(i * 1.7) * 0.8 + (i === 0 ? 1.6 : 0), w: 0, adv: false }));

  // tensor 먼지
  const dust = Array.from({ length: 70 }, () => ({
    x: Math.random(), y: Math.random(), v: 0.004 + Math.random() * 0.012,
    s: (Math.random() * 4 - 2).toFixed(2), a: 0.05 + Math.random() * 0.12,
  }));

  let q = 3, advIdx = -1, lastStep = 0, cycle = 0;
  const resize = () => {
    const r = cv.getBoundingClientRect();
    DPR = Math.min(2, devicePixelRatio || 1);
    W = r.width; H = r.height;
    cv.width = W * DPR; cv.height = H * DPR;
    ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  };
  addEventListener("resize", resize); resize();

  const geom = () => {
    const wide = W > 820;
    const cx = wide ? W * 0.74 : W * 0.5, cy = wide ? H * 0.5 : H * 0.62;
    const R = wide ? Math.min(H * 0.34, W * 0.2) : Math.min(W * 0.36, H * 0.3);
    return { cx, cy, R, wide };
  };
  const pos = (i, g) => {
    const a = -Math.PI / 2 + (i / N) * Math.PI * 2;
    return { x: g.cx + Math.cos(a) * g.R, y: g.cy + Math.sin(a) * g.R, a };
  };

  const step = () => {
    q = q + 1;
    if (q >= N) { q = 3; cycle++; advIdx = -1; toks.forEach((t, i) => { t.adv = false; t.t = TOKENS[i]; }); }
    // 두 사이클에 한 번, 문서 영역에 적대적 token이 '주입'된다
    if (cycle % 2 === 1 && advIdx < 0 && q > 12) {
      advIdx = 16; toks[advIdx].adv = true; toks[advIdx].t = ADV[(cycle >> 1) % ADV.length];
    }
    // 목표 attention weight (causal: 0..q)
    const sc = toks.map((t, j) => (j > q ? -Infinity : t.base + (j === q ? 0.6 : 0) - (q - j) * 0.08 + (t.adv ? 4.2 : 0)));
    const m = Math.max(...sc.filter(isFinite));
    const ex = sc.map((s) => (isFinite(s) ? Math.exp((s - m) / 0.9) : 0));
    const Z = ex.reduce((a, b) => a + b, 0);
    toks.forEach((t, j) => (t.target = ex[j] / Z));
  };
  step();

  const draw = (now) => {
    const t = now / 1000;
    if (!reduce && t - lastStep > 0.95) { lastStep = t; step(); }
    toks.forEach((tk) => (tk.w += ((tk.target || 0) - tk.w) * 0.08));

    ctx.clearRect(0, 0, W, H);
    const g = geom();

    // dust
    ctx.font = "11px JetBrains Mono, monospace";
    dust.forEach((d) => {
      if (!reduce) { d.y -= d.v / 60; if (d.y < -0.02) { d.y = 1.02; d.x = Math.random(); } }
      ctx.globalAlpha = d.a; ctx.fillStyle = C.sec;
      ctx.fillText(d.s, d.x * W, d.y * H);
    });
    ctx.globalAlpha = 1;

    // ring
    ctx.strokeStyle = C.border; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.arc(g.cx, g.cy, g.R, 0, Math.PI * 2); ctx.stroke();
    ctx.setLineDash([2, 6]);
    ctx.beginPath(); ctx.arc(g.cx, g.cy, g.R * 0.55, 0, Math.PI * 2); ctx.stroke();
    ctx.setLineDash([]);

    // chords (query → keys)
    const pq = pos(q, g);
    toks.forEach((tk, j) => {
      if (j > q || tk.w < 0.004) return;
      const pk = pos(j, g);
      const col = tk.adv ? C.attack : C.paper;
      ctx.strokeStyle = col;
      ctx.globalAlpha = Math.min(1, 0.12 + tk.w * 2.2);
      ctx.lineWidth = 0.6 + tk.w * 16;
      if (tk.adv) { ctx.shadowColor = C.attack; ctx.shadowBlur = 18; }
      ctx.beginPath(); ctx.moveTo(pq.x, pq.y);
      ctx.quadraticCurveTo(g.cx + (pq.x + pk.x - 2 * g.cx) * 0.12, g.cy + (pq.y + pk.y - 2 * g.cy) * 0.12, pk.x, pk.y);
      ctx.stroke(); ctx.shadowBlur = 0;
    });
    ctx.globalAlpha = 1;

    // tokens
    toks.forEach((tk, j) => {
      const p = pos(j, g);
      const isQ = j === q, past = j <= q;
      let jx = 0, jy = 0;
      if (tk.adv && !reduce && Math.random() < 0.25) { jx = (Math.random() - 0.5) * 6; jy = (Math.random() - 0.5) * 3; }
      ctx.beginPath(); ctx.arc(p.x, p.y, isQ ? 7 : 4 + tk.w * 10, 0, Math.PI * 2);
      ctx.fillStyle = tk.adv ? C.attack : isQ ? C.attn : past ? C.paper : C.sec;
      ctx.globalAlpha = past || tk.adv ? 1 : 0.35;
      if (isQ || tk.adv) { ctx.shadowColor = ctx.fillStyle; ctx.shadowBlur = 16; }
      ctx.fill(); ctx.shadowBlur = 0;
      // label
      const lx = g.cx + Math.cos(p.a) * (g.R + 16) + jx, ly = g.cy + Math.sin(p.a) * (g.R + 16) + jy;
      ctx.textAlign = Math.cos(p.a) > 0.25 ? "left" : Math.cos(p.a) < -0.25 ? "right" : "center";
      ctx.textBaseline = "middle";
      ctx.font = (isQ || tk.adv ? "700 " : "") + "12px JetBrains Mono, monospace";
      ctx.fillStyle = tk.adv ? C.attack : isQ ? C.attn : C.pri;
      ctx.globalAlpha = tk.adv || isQ ? 1 : past ? 0.75 : 0.3;
      ctx.fillText(tk.t, lx, ly);
    });
    ctx.globalAlpha = 1;

    // center label
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.font = "12px JetBrains Mono, monospace"; ctx.fillStyle = C.sec; ctx.globalAlpha = 0.85;
    ctx.fillText("softmax(QKᵀ/√d)", g.cx, g.cy - 8);
    const adv = toks.find((x) => x.adv);
    ctx.fillStyle = adv ? C.attack : C.attn; ctx.font = "700 12px JetBrains Mono, monospace";
    ctx.fillText(adv ? `⚠ attention hijacked ${(adv.w * 100).toFixed(0)}%` : `query: "${toks[q].t}"`, g.cx, g.cy + 12);
    ctx.globalAlpha = 1;

    if (!reduce && visible) requestAnimationFrame(draw);
  };

  let visible = true;
  new IntersectionObserver(([e]) => { const was = visible; visible = e.isIntersecting; if (visible && !was && !reduce) requestAnimationFrame(draw); }).observe(cv);
  requestAnimationFrame(draw);
})();
