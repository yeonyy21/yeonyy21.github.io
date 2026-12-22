// 모델 해부도: architecture DNA 글리프 + 비교 차트 + alignment 표
(() => {
  const raw = document.getElementById("models-json");
  if (!raw) return;
  const M = JSON.parse(raw.textContent);
  const NS = "http://www.w3.org/2000/svg";
  const el = (tag, attrs = {}, parent) => { const n = document.createElementNS(NS, tag); for (const [k, v] of Object.entries(attrs)) { if (k === "style") n.setAttribute("style", (n.getAttribute("style") || "") + ";" + v); else if (/^(fill|stroke|stop-color)$/.test(k) && /var\(|color-mix/.test(String(v))) n.style.setProperty(k, v); else n.setAttribute(k, v); } if (parent) parent.appendChild(n); return n; };
  const txt = (parent, x, y, s, attrs = {}) => { const t = el("text", { x, y, "font-size": 11, fill: "var(--secondary)", ...attrs }, parent); t.textContent = s; return t; };
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  // layer별 attention 종류 — data의 layer_kinds 패턴을 layer 수만큼 반복
  // G = full(global) · S = sliding/local/chunked · L = linear(GDN/KDA) · X = sparse(top-k 선택) · H = 고압축(HCA)
  const KIND = {
    G: { h: 30, col: "var(--c-attn)", ko: "full attention" },
    X: { h: 25, col: "var(--c-paper)", ko: "sparse (top-k)" },
    H: { h: 19, col: "var(--c-mem)", ko: "고압축 attention" },
    S: { h: 14, col: "var(--c-defense)", ko: "sliding/local" },
    L: { h: 9, col: "var(--c-hw)", ko: "linear attention" },
  };
  const kindOf = (m, i) => { const p = m.layer_kinds || "G"; return p.length >= m.layers ? p[i] : p[i % p.length]; };
  // layer별 FFN 종류: true = MoE
  const isMoE = (m, i) => {
    if (m.arch !== "moe") return false;
    if (m.dense_first && i < m.dense_first) return false;
    if (m.moe_every) return i % m.moe_every === m.moe_every - 1;
    return true;
  };
  // token당 KV 바이트 (BF16). 하이브리드는 KV가 쌓이는 layer만 센다
  const kvBytes = (m) => {
    if (m.kv_skip || !m.layers) return 0;
    const L = m.kv_layers || m.layers;
    return m.kv_lora ? (m.kv_lora + m.rope_dim) * L * 2 : (m.kv_factor || 2) * L * m.kv_heads * m.head_dim * 2;
  };

  // ---------- DNA ----------
  document.querySelectorAll(".dna[data-model]").forEach((host) => {
    const m = M.find((x) => x.id === host.dataset.model); if (!m) return;
    const W = 320, svg = el("svg", { viewBox: `0 0 ${W} 96`, role: "img", "aria-label": m.name + " 구조 글리프" }, host);
    if (!m.layers) {
      el("rect", { x: 0, y: 6, width: W, height: 84, rx: 10, fill: "none", stroke: "var(--border)", "stroke-dasharray": "4 4" }, svg);
      txt(svg, W / 2, 44, "구조 비공개 — black-box", { "text-anchor": "middle", "font-size": 13, fill: "var(--primary)" });
      txt(svg, W / 2, 64, m.arch === "moe" ? "보고서상 sparse MoE" : "API로만 접근 가능", { "text-anchor": "middle" });
      return;
    }
    // 1) layer 스트립: 막대 높이·색 = attention 종류, 아래 띠 = MoE(주황)/Dense(파랑)
    const n = m.layers, bw = W / n, used = new Set();
    for (let i = 0; i < n; i++) {
      const k = KIND[kindOf(m, i)] || KIND.G, moe = isMoE(m, i); used.add(kindOf(m, i));
      el("rect", { x: i * bw + bw * 0.15, y: 30 - k.h, width: Math.max(0.8, bw * 0.7), height: k.h, rx: Math.min(2, bw / 3), fill: k.col, opacity: 0.92 }, svg);
      el("rect", { x: i * bw + bw * 0.15, y: 32, width: Math.max(0.8, bw * 0.7), height: 3, fill: moe ? "var(--c-model)" : "var(--c-attn)", opacity: moe ? 0.95 : 0.35 }, svg);
    }
    txt(svg, 0, 47, `${n} layers`, { fill: "var(--primary)" });
    const leg = [...used].map((u) => (KIND[u] || KIND.G).ko).join(" · ");
    txt(svg, W, 47, leg + (m.arch === "moe" ? " · 띠=MoE" : ""), { "text-anchor": "end", "font-size": 9 });
    // 2) expert / FFN
    if (m.arch === "moe" && m.experts) {
      const E = m.experts, cols = Math.min(64, E), rows = Math.ceil(E / cols), cw = (W - 0) / cols, ch = Math.min(6, 26 / rows);
      // 활성 expert: 결정적 의사난수 위치
      const act = new Set(); let s = 7;
      while (act.size < m.experts_active) { s = (s * 1103515245 + 12345) % 2147483648; act.add(s % E); }
      for (let e = 0; e < E; e++) {
        const r = Math.floor(e / cols), c = e % cols;
        el("rect", { x: c * cw + 0.5, y: 54 + r * (ch + 1), width: Math.max(1, cw - 1.2), height: ch, rx: 1, fill: act.has(e) ? "var(--c-attack)" : "var(--c-model)", opacity: act.has(e) ? 1 : 0.28 }, svg);
      }
      let lab = `${E} experts · ${m.experts_active} active`; if (m.shared_experts) lab += ` + ${m.shared_experts} shared`;
      txt(svg, 0, 92, lab, { fill: "var(--primary)" });
      if (m.params_active) txt(svg, W, 92, `활성 ${((m.params_active / m.params_total) * 100).toFixed(1)}%`, { "text-anchor": "end", fill: "var(--c-attack)" });
    } else {
      el("rect", { x: 0, y: 54, width: W, height: 22, rx: 5, fill: "var(--c-attn)", opacity: 0.25 }, svg);
      txt(svg, W / 2, 69, "Dense FFN — 모든 token이 모든 parameter를 통과", { "text-anchor": "middle", fill: "var(--primary)", "font-size": 10.5 });
      const head = m.kv_lora ? `Q${m.heads} · MLA 잠재 ${m.kv_lora}` : `Q${m.heads} : KV${m.kv_heads}  (${m.heads / m.kv_heads}:1 공유)`;
      txt(svg, 0, 92, head, { fill: "var(--primary)" });
    }
  });

  // ---------- 공통 가로 막대 차트 ----------
  function barChart(hostId, rows, { log = true, min, max, fmt, sub }) {
    const host = document.getElementById(hostId); if (!host) return;
    const W = 720, L = 150, R = 120, rowH = 26, T = 8, H = T + rows.length * rowH + 22;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}` }, host);
    const sx = (v) => L + (log ? (Math.log10(v) - Math.log10(min)) / (Math.log10(max) - Math.log10(min)) : v / max) * (W - L - R);
    // 눈금
    if (log) for (let e = Math.ceil(Math.log10(min)); e <= Math.log10(max); e++) {
      const x = sx(10 ** e);
      el("line", { x1: x, x2: x, y1: T, y2: H - 18, stroke: "var(--border)" }, svg);
      txt(svg, x, H - 4, fmt(10 ** e), { "text-anchor": "middle", "font-size": 10 });
    }
    rows.forEach((r, i) => {
      const y = T + i * rowH;
      txt(svg, L - 10, y + 16, r.label, { "text-anchor": "end", fill: "var(--primary)", "font-family": "Pretendard Variable, sans-serif", "font-size": 12 });
      const g = el("g", {}, svg);
      el("rect", { x: L, y: y + 4, width: Math.max(2, sx(r.v) - L), height: 16, rx: 4, fill: r.color, opacity: r.v2 != null ? 0.3 : 0.85 }, g);
      if (r.ext) el("rect", { x: sx(r.v), y: y + 4, width: Math.max(0, sx(r.ext) - sx(r.v)), height: 16, rx: 4, fill: "none", stroke: r.color, "stroke-dasharray": "3 3" }, g);
      if (r.v2 != null) el("rect", { x: L, y: y + 4, width: Math.max(2, sx(r.v2) - L), height: 16, rx: 4, fill: r.color, style: `filter: drop-shadow(0 0 6px ${r.color})` }, g);
      txt(svg, sx(r.ext || r.v) + 8, y + 16, sub(r), { fill: "var(--primary)" });
      g.addEventListener("mousemove", (e) => VizTip.show(r.tip, e));
      g.addEventListener("mouseleave", () => VizTip.hide());
    });
  }
  const fam = { Llama: "var(--c-mem)", Mistral: "var(--c-hw)", DeepSeek: "var(--c-attn)", Qwen: "var(--c-paper)", Gemma: "var(--c-defense)", "gpt-oss": "var(--c-model)", GPT: "var(--c-model)", Claude: "var(--c-hw)", Gemini: "var(--c-defense)" };

  const withP = M.filter((m) => m.params_total).sort((a, b) => b.params_total - a.params_total);
  barChart("chart-params", withP.map((m) => ({
    label: m.name, v: m.params_total, v2: m.params_active, color: fam[m.family] || "var(--c-attn)",
    tip: `<b>${esc(m.name)}</b>총 ${m.params_total}B · 활성 ${m.params_active}B<br>${m.arch === "moe" ? `token당 ${((m.params_active || 0) / m.params_total * 100).toFixed(1)}%만 계산` : "Dense: 전부 계산"}`,
  })), { min: 1, max: 1000, fmt: (v) => v + "B", sub: (r) => r.v === r.v2 ? `${r.v}B` : `${r.v}B / ${r.v2}B` });

  const withC = M.filter((m) => m.context).sort((a, b) => b.context - a.context);
  barChart("chart-context", withC.map((m) => ({
    label: m.name, v: m.context, ext: m.context_ext, color: fam[m.family] || "var(--c-attn)",
    tip: `<b>${esc(m.name)}</b>${fmtTokens(m.context)} token${m.context_ext ? ` (YaRN 확장 시 ${fmtTokens(m.context_ext)})` : ""}${m.window ? `<br>local window ${m.window}` : ""}`,
  })), { min: 4096, max: 16777216, fmt: fmtTokens, sub: (r) => fmtTokens(r.v) + (r.ext ? ` → ${fmtTokens(r.ext)}` : "") });

  const withKV = M.filter((m) => kvBytes(m) > 0).map((m) => ({ m, b: kvBytes(m) })).sort((a, b) => b.b - a.b);
  barChart("chart-kv", withKV.map(({ m, b }) => ({
    label: m.name, v: b / 1024, color: m.attn === "MLA" ? "var(--c-attn)" : fam[m.family] || "var(--c-mem)",
    tip: `<b>${esc(m.name)}</b>${m.kv_lora ? `(${m.kv_lora}+${m.rope_dim}) × ${m.kv_layers || m.layers} layer × 2B` : `${m.kv_factor || 2} × ${m.kv_layers || m.layers} layer × ${m.kv_heads} KVhead × ${m.head_dim} × 2B`}${m.kv_layers ? `<br>(${m.layers} layer 중 KV가 쌓이는 ${m.kv_layers} layer만)` : ""}<br>= <b style="display:inline">${(b / 1024).toFixed(0)} KB/token</b> → 128K token이면 ${(b * 131072 / 2 ** 30).toFixed(1)} GiB`,
  })), { log: false, min: 0, max: Math.max(...withKV.map((x) => x.b / 1024)) * 1.05, fmt: (v) => v, sub: (r) => r.v.toFixed(0) + " KB" });

  // ---------- 표 alignment ----------
  const table = document.getElementById("cmp-table");
  if (table) {
    const tbody = table.tBodies[0];
    table.querySelectorAll("th").forEach((th, ci) => th.addEventListener("click", () => {
      const num = th.hasAttribute("data-num") || th.dataset.k === "context";
      const dir = th.classList.contains("desc") ? 1 : -1;
      table.querySelectorAll("th").forEach((x) => x.classList.remove("asc", "desc"));
      th.classList.add(dir === 1 ? "asc" : "desc");
      [...tbody.rows].sort((a, b) => {
        const A = a.cells[ci], B = b.cells[ci];
        const va = num ? +(A.dataset.v || 0) : A.textContent, vb = num ? +(B.dataset.v || 0) : B.textContent;
        return (va > vb ? 1 : va < vb ? -1 : 0) * dir;
      }).forEach((r) => tbody.appendChild(r));
    }));
  }
})();
