// 레이더: 공격 유형 스파이더 차트 + 모델 부위 heatmap + 필터/검색
(() => {
  const raw = document.getElementById("radar-data");
  if (!raw) return;
  const D = JSON.parse(raw.textContent);
  const NS = "http://www.w3.org/2000/svg";
  const el = (tag, attrs = {}, parent) => { const n = document.createElementNS(NS, tag); for (const [k, v] of Object.entries(attrs)) { if (k === "style") n.setAttribute("style", (n.getAttribute("style") || "") + ";" + v); else if (/^(fill|stroke|stop-color)$/.test(k) && /var\(|color-mix/.test(String(v))) n.style.setProperty(k, v); else n.setAttribute(k, v); } if (parent) parent.appendChild(n); return n; };
  const cats = Object.keys(D.categories);
  const catCount = Object.fromEntries(cats.map((c) => [c, 0]));
  const tgtCount = {};
  D.papers.forEach((p) => { p.c.forEach((c) => (catCount[c] = (catCount[c] || 0) + 1)); p.t.forEach((t) => (tgtCount[t] = (tgtCount[t] || 0) + 1)); });
  const F = { cats: new Set(), targets: new Set() };
  const catColor = (c) => getComputedStyle(document.querySelector(".rc-" + c) || document.body).getPropertyValue("--chip").trim() || "var(--c-attn)";

  // ---------- 스파이더 차트 ----------
  const host = document.getElementById("radar-chart");
  const S = 440, cx = S / 2, cy = S / 2 + 6, R = 150;
  const svg = el("svg", { viewBox: `0 0 ${S} ${S + 10}`, role: "img", "aria-label": "공격 유형별 논문 수 레이더 차트" }, host);
  const maxV = Math.max(...Object.values(catCount), 1);
  const ang = (i) => -Math.PI / 2 + (i / cats.length) * Math.PI * 2;
  for (let k = 1; k <= 4; k++) {
    const pts = cats.map((_, i) => [cx + Math.cos(ang(i)) * R * k / 4, cy + Math.sin(ang(i)) * R * k / 4].join(",")).join(" ");
    el("polygon", { points: pts, fill: "none", stroke: "var(--border)", "stroke-dasharray": k < 4 ? "2 4" : "" }, svg);
  }
  const poly = el("polygon", { fill: "color-mix(in srgb, var(--c-attn) 22%, transparent)", stroke: "var(--c-attn)", "stroke-width": 2, style: "filter: drop-shadow(0 0 10px color-mix(in srgb, var(--c-attn) 60%, transparent)); transition: all .5s" }, svg);
  const dots = [];
  cats.forEach((c, i) => {
    const a = ang(i), x2 = cx + Math.cos(a) * R, y2 = cy + Math.sin(a) * R;
    el("line", { x1: cx, y1: cy, x2, y2, stroke: "var(--border)" }, svg);
    const lx = cx + Math.cos(a) * (R + 26), ly = cy + Math.sin(a) * (R + 22);
    const g = el("g", { style: "cursor:pointer" }, svg);
    const t = el("text", { x: lx, y: ly, "text-anchor": Math.abs(Math.cos(a)) < 0.2 ? "middle" : Math.cos(a) > 0 ? "start" : "end", "font-size": 12.5, "font-weight": 700, fill: catColor(c), "font-family": "Pretendard Variable, sans-serif" }, g);
    t.textContent = D.categories[c];
    const n = el("text", { x: lx, y: ly + 15, "text-anchor": t.getAttribute("text-anchor"), "font-size": 11, fill: "var(--secondary)", "font-family": "JetBrains Mono, monospace" }, g);
    n.textContent = catCount[c] + "편";
    g.addEventListener("click", () => toggle("cats", c));
    dots.push(el("circle", { r: 4, fill: catColor(c) }, svg));
  });
  const drawPoly = (counts) => {
    const mv = Math.max(...Object.values(counts), 1);
    const pts = cats.map((c, i) => { const r = R * (counts[c] || 0) / mv; return [cx + Math.cos(ang(i)) * r, cy + Math.sin(ang(i)) * r]; });
    poly.setAttribute("points", pts.map((p) => p.join(",")).join(" "));
    pts.forEach((p, i) => { dots[i].setAttribute("cx", p[0]); dots[i].setAttribute("cy", p[1]); });
  };
  drawPoly(catCount);

  // ---------- heatmap 다이어그램 ----------
  const arch = document.getElementById("radar-arch");
  const maxT = Math.max(...Object.values(tgtCount), 1);
  arch && arch.querySelectorAll(".comp").forEach((g) => {
    const n = tgtCount[g.dataset.id] || 0;
    g.style.setProperty("--heat", Math.sqrt(n / maxT));
    g.addEventListener("click", () => toggle("targets", g.dataset.id));
    g.addEventListener("mousemove", (e) => VizTip.show(`<b>${g.querySelector("title").textContent.split(" — ")[0]}</b>최근 논문 ${n}편. 누르면 이 부위의 논문만 보입니다`, e));
    g.addEventListener("mouseleave", () => VizTip.hide());
  });

  // ---------- 필터 칩 ----------
  const catBox = document.getElementById("radar-cats"), tgtBox = document.getElementById("radar-targets");
  cats.filter((c) => catCount[c]).forEach((c) => {
    const b = document.createElement("button");
    b.className = "chip rc rc-" + c; b.dataset.f = "cats"; b.dataset.v = c; b.setAttribute("aria-pressed", "false");
    b.textContent = `${D.categories[c]} ${catCount[c]}`; catBox.appendChild(b);
  });
  D.components.filter((c) => tgtCount[c.id]).sort((a, b) => tgtCount[b.id] - tgtCount[a.id]).forEach((c) => {
    const b = document.createElement("button");
    b.className = "chip dot g-" + c.group; b.dataset.f = "targets"; b.dataset.v = c.id; b.setAttribute("aria-pressed", "false");
    b.textContent = `${c.ko} ${tgtCount[c.id]}`; tgtBox.appendChild(b);
  });

  const items = [...document.querySelectorAll(".radar-item")];
  const q = document.getElementById("radar-q");
  function apply() {
    const term = (q.value || "").trim().toLowerCase();
    let n = 0; const cc = {};
    items.forEach((it) => {
      const ic = it.dataset.cats.split(" "), itg = it.dataset.targets.split(" ");
      const ok = (!F.cats.size || ic.some((c) => F.cats.has(c))) && (!F.targets.size || itg.some((t) => F.targets.has(t))) &&
        (!term || it.textContent.toLowerCase().includes(term));
      it.classList.toggle("hide", !ok);
      if (ok) { n++; ic.forEach((c) => (cc[c] = (cc[c] || 0) + 1)); }
    });
    document.querySelectorAll(".radar-day").forEach((h) => {
      const box = h.nextElementSibling;
      const any = box && [...box.children].some((c) => !c.classList.contains("hide"));
      h.style.display = box.style.display = any ? "" : "none";
    });
    document.getElementById("radar-count").textContent = `${n} / ${items.length}편`;
    drawPoly(Object.keys(cc).length ? cc : catCount);
    document.querySelectorAll("#radar-filters button[data-f]").forEach((b) => b.setAttribute("aria-pressed", F[b.dataset.f].has(b.dataset.v)));
    arch && arch.querySelectorAll(".comp").forEach((g) => g.classList.toggle("sel", F.targets.has(g.dataset.id)));
  }
  function toggle(f, v) { F[f].has(v) ? F[f].delete(v) : F[f].add(v); apply(); }
  document.getElementById("radar-filters").addEventListener("click", (e) => { const b = e.target.closest("button[data-f]"); if (b) toggle(b.dataset.f, b.dataset.v); });
  q.addEventListener("input", apply);
  document.getElementById("radar-reset").addEventListener("click", () => { F.cats.clear(); F.targets.clear(); q.value = ""; apply(); });
  apply();
})();
