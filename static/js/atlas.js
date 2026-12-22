// 공격 지도: 부위 클릭 → 패널, 필터 → 다이어그램 강조/배지/카탈로그 동기화
(() => {
  const raw = document.getElementById("atlas-data");
  if (!raw) return;
  const D = JSON.parse(raw.textContent);
  const comps = Object.fromEntries(D.components.map((c) => [c.id, c]));
  const svg = document.getElementById("atlas-svg");
  const panel = document.getElementById("atlas-panel");
  const cards = [...document.querySelectorAll(".attack-card")];
  const F = { class: new Set(), phase: new Set(), access: new Set() };
  let selected = null;

  const accessKo = { white: "⬜ white-box", gray: "◧ gray-box", black: "⬛ black-box" };
  const phaseKo = { training: "학습 시점", deployment: "배포 시점", inference: "추론 시점" };
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const active = () => F.class.size + F.phase.size + F.access.size > 0;
  const match = (a) =>
    (!F.class.size || F.class.has(a.class)) && (!F.phase.size || F.phase.has(a.phase)) && (!F.access.size || F.access.has(a.access));

  function refresh() {
    const shown = D.attacks.filter(match);
    // 카탈로그
    cards.forEach((el) => el.classList.toggle("hide", !shown.some((a) => "a-" + a.id === el.id)));
    const cnt = document.getElementById("atlas-count");
    if (cnt) cnt.textContent = shown.length + "개" + (active() ? " (필터 적용)" : "");
    // 다이어그램
    svg.querySelectorAll(".comp").forEach((g) => {
      const id = g.dataset.id;
      const hits = shown.filter((a) => a.targets.includes(id));
      const b = g.querySelector(".badge text"); if (b) b.textContent = hits.length;
      const badge = g.querySelector(".badge"); if (badge) badge.style.display = hits.length ? "" : "none";
      g.classList.toggle("dim", active() && hits.length === 0);
      g.classList.toggle("glow", active() && hits.length > 0);
      if (hits.length) g.style.setProperty("--fc", D.classes[hits[0].class].color);
    });
    if (selected) render(selected);
  }

  function attackHTML(a) {
    const cm = D.classes[a.class];
    const papers = a.papers.map((p) => `<li><a href="${p.id ? "https://arxiv.org/abs/" + p.id : p.url}" target="_blank" rel="noopener">${esc(p.t)}</a> <span class="mono muted">${p.y}</span></li>`).join("");
    const note = a.note && D.notes[a.note] ? `<a class="btn primary" href="${D.notes[a.note].url}">📝 해부 노트</a>` : "";
    return `<div class="panel-attack">
      <div class="chips"><span class="chip" style="--chip:${cm.color}">${cm.icon} ${cm.ko}</span><span class="chip">${accessKo[a.access]}</span><span class="chip">${phaseKo[a.phase]}</span><span class="chip mono">${a.owasp}</span></div>
      <h4>${esc(a.ko)} <small class="mono muted">${esc(a.en)}</small></h4>
      <p>${esc(a.mechanism)}</p>
      <p class="root"><b>🧬 구조적 원인</b> ${esc(a.root)}</p>
      <ul>${papers}</ul>
      <div class="chips">${a.defenses.map((d) => `<span class="chip" style="--chip:var(--c-defense)">🛡 ${esc(d)}</span>`).join("")}</div>
      <div class="panel-foot">${note}<a class="btn" href="#a-${a.id}">카탈로그에서 보기 ↓</a></div>
    </div>`;
  }

  function render(id) {
    const c = comps[id]; if (!c) return;
    const list = D.attacks.filter((a) => a.targets.includes(id) && match(a));
    const all = D.attacks.filter((a) => a.targets.includes(id)).length;
    panel.innerHTML = `
      <div class="panel-h g-${c.group}"><i class="dotc"></i><div><div class="eyebrow">${esc(c.en)}</div><h3>${esc(c.ko)}</h3></div></div>
      <p class="panel-desc">${esc(c.desc)}</p>
      <div class="panel-why"><b>WHY VULNERABLE · 구조적으로 왜 취약한가</b>${esc(c.surface)}</div>
      <div class="sec-title" style="margin:18px 0 4px"><h2 style="font-size:17px">이 부위를 노리는 공격 ${list.length}${list.length !== all ? ` / ${all}` : ""}</h2></div>
      ${list.length ? list.map(attackHTML).join("") : `<p class="muted">${all ? "현재 필터에 맞는 공격이 없어요." : "아직 등록된 공격이 없어요. 레이더에서 새 논문을 찾아보세요."}</p>`}
      <div class="panel-foot"><a class="btn" href="${c.page}">🧬 ${esc(c.ko)} 구조 배우기 →</a></div>`;
    panel.scrollTop = 0;
  }

  function open(id, scroll) {
    if (!comps[id]) return;
    selected = id;
    svg.querySelectorAll(".comp").forEach((g) => g.classList.toggle("active", g.dataset.id === id));
    render(id);
    if (history.replaceState) history.replaceState(null, "", "#" + id);
    if (scroll) document.querySelector(".atlas-stage").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  svg.addEventListener("click", (e) => { const g = e.target.closest(".comp"); if (g) open(g.dataset.id); });
  svg.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { const g = e.target.closest(".comp"); if (g) { e.preventDefault(); open(g.dataset.id); } } });
  svg.addEventListener("mousemove", (e) => {
    const g = e.target.closest(".comp");
    if (!g) return VizTip.hide();
    const c = comps[g.dataset.id];
    VizTip.show(`<b>${esc(c.ko)} · ${esc(c.en)}</b>${esc(c.desc)}<br><span class="mono" style="color:var(--c-attack)">⚔ 공격 ${g.dataset.count}건 — 클릭해서 보기</span>`, e);
  });
  svg.addEventListener("mouseleave", () => VizTip.hide());

  // 필터 칩
  document.getElementById("atlas-filters").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-f]"); if (!b) return;
    const set = F[b.dataset.f], v = b.dataset.v;
    set.has(v) ? set.delete(v) : set.add(v);
    b.setAttribute("aria-pressed", set.has(v));
    refresh();
  });

  // 매트릭스 셀/행
  document.querySelectorAll("[data-open]").forEach((el) => {
    const go = (e) => {
      e.preventDefault();
      if (el.dataset.class) {
        F.class.clear(); F.class.add(el.dataset.class);
        document.querySelectorAll('#atlas-filters button[data-f="class"]').forEach((b) => b.setAttribute("aria-pressed", b.dataset.v === el.dataset.class));
        refresh();
      }
      open(el.dataset.open, true);
    };
    el.addEventListener("click", go);
    el.addEventListener("keydown", (e) => { if (e.key === "Enter") go(e); });
  });

  // 해시로 진입 (#attention 등)
  const h = decodeURIComponent(location.hash.slice(1));
  if (comps[h]) open(h, true);
  addEventListener("hashchange", () => { const k = decodeURIComponent(location.hash.slice(1)); if (comps[k]) open(k, true); });
  refresh();
})();
