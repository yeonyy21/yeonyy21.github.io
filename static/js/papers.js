// 논문 목록: 필터/alignment + "부위 × 연도" 연구 타임라인
(() => {
  const NS = "http://www.w3.org/2000/svg";
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const el = (tag, attrs = {}, parent) => {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) { if (k === "style") n.setAttribute("style", (n.getAttribute("style") || "") + ";" + v); else if (/^(fill|stroke|stop-color)$/.test(k) && /var\(|color-mix/.test(String(v))) n.style.setProperty(k, v); else n.setAttribute(k, v); }
    if (parent) parent.appendChild(n);
    return n;
  };

  // ---------- timeline ----------
  const raw = document.getElementById("timeline-data");
  const host = document.getElementById("paper-timeline");
  if (raw && host) {
    const D = JSON.parse(raw.textContent);
    const comps = D.components;
    const gcol = { train: "var(--c-train)", infer: "var(--c-attn)", mem: "var(--c-mem)", sys: "var(--c-sys)", hw: "var(--c-hw)" };
    const seen = new Set(), papers = [];
    D.papers.forEach((p) => { const k = p.id || p.url; if (!seen.has(k)) { seen.add(k); papers.push(p); } });
    const rc = document.getElementById("ref-count"); if (rc) rc.textContent = papers.length;
    const years = papers.map((p) => +p.y);
    const y0 = Math.min(...years), y1 = Math.max(new Date().getFullYear(), ...years);
    const L = 150, R = 20, T = 34, rowH = 24, W = 1160;
    const colW = (W - L - R) / (y1 - y0 + 1);
    const H = T + comps.length * rowH + 16;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "w-svg", role: "img", "aria-label": "모델 부위별 AI 보안 논문 연표" }, host);

    for (let y = y0; y <= y1; y++) {
      const x = L + (y - y0) * colW;
      el("rect", { x: x + 1, y: T - 6, width: colW - 2, height: comps.length * rowH + 6, rx: 8, fill: (y - y0) % 2 ? "transparent" : "color-mix(in srgb, var(--primary) 3%, transparent)" }, svg);
      const t = el("text", { x: x + colW / 2, y: 18, "text-anchor": "middle", fill: "var(--secondary)", "font-size": 12 }, svg); t.textContent = y;
    }
    comps.forEach((c, i) => {
      const yy = T + i * rowH + rowH / 2;
      el("line", { x1: L, x2: W - R, y1: yy, y2: yy, stroke: "var(--border)", "stroke-dasharray": "2 4" }, svg);
      const t = el("text", { x: L - 12, y: yy + 4, "text-anchor": "end", fill: gcol[c.group], "font-size": 12, "font-family": "Pretendard Variable, sans-serif", "font-weight": 600 }, svg);
      t.textContent = c.ko;
    });
    const cellCount = {};
    papers.sort((a, b) => a.y - b.y).forEach((p) => {
      const ci = comps.findIndex((c) => c.id === p.target); if (ci < 0) return;
      const key = p.y + ":" + ci; const k = (cellCount[key] = (cellCount[key] || 0) + 1) - 1;
      const cx = L + (p.y - y0) * colW + 16 + k * 17, cy = T + ci * rowH + rowH / 2;
      const note = p.id && D.notes[p.id];
      const color = gcol[comps[ci].group];
      const g = el("g", { class: "tl-dot", style: "cursor:pointer" }, svg);
      if (note) {
        el("rect", { x: cx - 7, y: cy - 7, width: 14, height: 14, transform: `rotate(45 ${cx} ${cy})`, fill: color, stroke: "var(--primary)", "stroke-width": 1.5 }, g);
      } else {
        el("circle", { cx, cy, r: 6, fill: color, opacity: 0.85 }, g);
      }
      g.addEventListener("mousemove", (e) => VizTip.show(`<b>${esc(p.t)}</b><span class="mono muted">${p.y} · ${esc(comps[ci].ko)}</span><br>${esc(p.attack)}${note ? '<br><span style="color:var(--c-paper)">이 블로그에 노트가 있습니다</span>' : ""}`, e));
      g.addEventListener("mouseleave", () => VizTip.hide());
      g.addEventListener("click", () => { location.href = note || (p.cls === "theory" ? p.url : (p.id ? "https://arxiv.org/abs/" + p.id : p.url)); });
    });
  }

  // ---------- filters ----------
  const grid = document.getElementById("paper-grid");
  if (!grid) return;
  const cards = [...grid.querySelectorAll(".paper-card")];
  const F = { kind: new Set(), targets: new Set(), class: new Set(), access: new Set(), status: new Set(), code: new Set() };
  const apply = () => {
    let n = 0;
    cards.forEach((c) => {
      const tg = c.dataset.targets.split(" ");
      const ok =
        (!F.kind.size || F.kind.has(c.dataset.kind) || (c.dataset.kind === "model" && F.kind.has("theory"))) &&
        (!F.targets.size || tg.some((t) => F.targets.has(t))) &&
        (!F.class.size || F.class.has(c.dataset.class)) &&
        (!F.access.size || F.access.has(c.dataset.access)) &&
        (!F.status.size || F.status.has(c.dataset.status)) &&
        (!F.code.size || F.code.has(c.dataset.code));
      c.classList.toggle("hide", !ok); if (ok) n++;
    });
    document.getElementById("paper-count").textContent = n + "편";
    document.getElementById("paper-empty").hidden = n > 0;
    document.getElementById("paper-reset").hidden = !Object.values(F).some((s) => s.size);
  };
  document.getElementById("paper-filters").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-f]"); if (!b) return;
    const s = F[b.dataset.f]; s.has(b.dataset.v) ? s.delete(b.dataset.v) : s.add(b.dataset.v);
    b.setAttribute("aria-pressed", s.has(b.dataset.v)); apply();
  });
  document.getElementById("paper-reset").addEventListener("click", () => {
    Object.values(F).forEach((s) => s.clear());
    document.querySelectorAll("#paper-filters button[data-f]").forEach((b) => b.setAttribute("aria-pressed", "false")); apply();
  });
  document.getElementById("paper-sort").addEventListener("change", (e) => {
    const k = e.target.value;
    const val = (c) => (k === "date" ? -c.dataset.date : k === "year" ? -c.dataset.year : +c.dataset.difficulty);
    cards.sort((a, b) => val(a) - val(b)).forEach((c) => grid.appendChild(c));
  });
  // ?target=kv-cache 같은 진입
  const qp = new URLSearchParams(location.search).get("target");
  if (qp) { const b = document.querySelector(`#paper-filters button[data-f="targets"][data-v="${qp}"]`); if (b) b.click(); }
})();
