// 사이트 공통: 읽기 진행바, 3-pass 체크리스트, 명령 복사, 시각화 툴팁, 숫자 포맷
(() => {
  // ---- 공용 툴팁 ----
  let tip;
  window.VizTip = {
    show(html, ev) {
      if (!tip) { tip = document.createElement("div"); tip.className = "viz-tip"; document.body.appendChild(tip); }
      tip.innerHTML = html; tip.classList.add("on"); this.move(ev);
    },
    move(ev) {
      if (!tip || !ev) return;
      const pad = 14, w = tip.offsetWidth, h = tip.offsetHeight;
      let x = ev.clientX + pad, y = ev.clientY + pad;
      if (x + w > innerWidth - 8) x = ev.clientX - w - pad;
      if (y + h > innerHeight - 8) y = ev.clientY - h - pad;
      tip.style.left = x + "px"; tip.style.top = y + "px";
    },
    hide() { tip && tip.classList.remove("on"); },
  };

  // ---- context 길이 포맷 (131072 → 128K) ----
  // fmtTokens는 extend_head.html에서 먼저 정의 (본문 스크립트가 site.js보다 먼저 실행되므로)
  document.querySelectorAll(".ctx[data-ctx]").forEach((el) => {
    const v = el.dataset.ctx; if (v && v !== "<nil>") el.textContent = fmtTokens(v); else el.innerHTML = '<span class="muted">비공개</span>';
  });

  // ---- 읽기 진행바 ----
  const bar = document.getElementById("read-progress");
  if (bar) {
    const art = document.querySelector(".post-content") || document.body;
    const upd = () => {
      const r = art.getBoundingClientRect();
      const total = r.height - innerHeight * 0.6;
      const p = Math.min(1, Math.max(0, -r.top / (total || 1)));
      bar.style.width = (p * 100).toFixed(1) + "%";
    };
    addEventListener("scroll", upd, { passive: true }); upd();
  }

  // ---- 3-pass 체크리스트 (localStorage) ----
  document.querySelectorAll(".pass").forEach((box) => {
    const key = box.dataset.key, cbs = [...box.querySelectorAll("input[type=checkbox]")], fill = box.querySelector(".pass-bar span");
    let saved = []; try { saved = JSON.parse(localStorage.getItem(key) || "[]"); } catch (e) {}
    cbs.forEach((cb, i) => { cb.checked = !!saved[i]; });
    const sync = () => {
      const st = cbs.map((c) => c.checked);
      try { localStorage.setItem(key, JSON.stringify(st)); } catch (e) {}
      fill.style.width = (st.filter(Boolean).length / cbs.length * 100) + "%";
    };
    cbs.forEach((cb) => cb.addEventListener("change", sync)); sync();
  });

  // ---- 왼쪽 글 목록: 좁은 화면에서 접고 펴기, 현재 글이 보이도록 스크롤 ----
  const side = document.querySelector(".docs-side");
  if (side) {
    const btn = side.querySelector(".docs-side-btn");
    btn.addEventListener("click", () => btn.setAttribute("aria-expanded", side.classList.toggle("open")));
    const here = side.querySelector(".here");
    if (here && here.offsetTop > side.clientHeight * 0.7) side.scrollTop = here.offsetTop - side.clientHeight / 2;
  }

  // ---- 오른쪽 목차: 지금 읽는 곳 표시 ----
  const toc = [...document.querySelectorAll(".docs-toc a[href^='#']")];
  if (toc.length) {
    const heads = toc.map((a) => document.getElementById(decodeURIComponent(a.getAttribute("href").slice(1))));
    const mark = () => {
      let k = 0; heads.forEach((h, i) => { if (h && h.getBoundingClientRect().top < 140) k = i; });
      toc.forEach((a, i) => a.classList.toggle("on", i === k));
    };
    addEventListener("scroll", mark, { passive: true }); mark();
  }

  // ---- 명령 복사 버튼 ----
  document.addEventListener("click", async (e) => {
    const b = e.target.closest(".copy-cmd"); if (!b) return;
    try { await navigator.clipboard.writeText(b.dataset.cmd); const t = b.textContent; b.textContent = "복사했습니다: " + b.dataset.cmd; b.classList.add("ok"); setTimeout(() => { b.textContent = t; b.classList.remove("ok"); }, 2200); }
    catch (err) { prompt("복사해서 실행하세요", b.dataset.cmd); }
  });

  // ---- 용어 설명: 글에서 처음 나오는 용어에 점선을 긋고, 누르면 쉬운 뜻을 보여 준다 ----
  const docMain = document.querySelector("main[data-glossary]");
  if (docMain) fetch(docMain.dataset.glossary).then((r) => r.json()).then((G) => {
    const here = location.pathname, terms = [];
    for (const [id, t] of Object.entries(G)) if (!here.endsWith(t.page)) (t.match || []).forEach((m) => terms.push([m, id]));
    terms.sort((a, b) => b[0].length - a[0].length);
    const byText = new Map(terms.map(([m, id]) => [m.toLowerCase(), id]));
    const esc = (x) => x.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const re = new RegExp("(?<![A-Za-z0-9_\\-])(" + terms.map(([m]) => esc(m)).join("|") + ")(?![A-Za-z0-9_\\-]| attention| cache| prompt)", "gi");
    const skip = "a,code,pre,button,summary,.katex,.widget,.eq,.codenote,.fig,figure,.term,.pass,th,h1,h2,h3,h4", used = new Set();
    document.querySelectorAll(".post-content p, .post-content li, .post-content td").forEach((el) => {
      if (el.closest(skip)) return;
      const walk = document.createTreeWalker(el, NodeFilter.SHOW_TEXT), nodes = [];
      while (walk.nextNode()) if (!walk.currentNode.parentElement.closest(skip)) nodes.push(walk.currentNode);
      nodes.forEach((n) => {
        const text = n.nodeValue; let last = 0, out = null;
        for (const m of text.matchAll(re)) {
          const id = byText.get(m[0].toLowerCase());
          if (used.has(id)) continue;
          used.add(id); out = out || document.createDocumentFragment();
          out.append(text.slice(last, m.index));
          const b = document.createElement("span");
          b.className = "term"; b.tabIndex = 0; b.setAttribute("role", "button"); b.dataset.t = id; b.textContent = m[0];
          out.append(b); last = m.index + m[0].length;
        }
        if (out) { out.append(text.slice(last)); n.replaceWith(out); }
      });
    });
    const card = document.createElement("div"); card.className = "term-card"; card.hidden = true; card.setAttribute("role", "status"); document.body.append(card);
    let cur = null, timer;
    const close = () => { card.hidden = true; cur = null; };
    const open = (b) => {
      clearTimeout(timer); if (cur === b) return; cur = b;
      const t = G[b.dataset.t]; card.replaceChildren();
      const h = document.createElement("b"), p = document.createElement("p"), a = document.createElement("a");
      h.textContent = t.ko; p.textContent = t.easy; a.href = t.page; a.textContent = "자세히 읽기";
      card.append(h, p, a); card.hidden = false;
      const r = b.getBoundingClientRect(), w = card.offsetWidth, ht = card.offsetHeight;
      card.style.left = Math.max(12, Math.min(r.left, innerWidth - w - 12)) + scrollX + "px";
      card.style.top = (r.bottom + ht + 12 > innerHeight ? r.top - ht - 8 : r.bottom + 8) + scrollY + "px";
    };
    const later = () => { clearTimeout(timer); timer = setTimeout(close, 250); };
    document.addEventListener("click", (e) => { const b = e.target.closest(".term"); if (b) open(b); else if (!e.target.closest(".term-card")) close(); });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") close(); else if ((e.key === "Enter" || e.key === " ") && e.target.classList.contains("term")) { e.preventDefault(); open(e.target); } });
    if (matchMedia("(hover: hover)").matches) {
      document.addEventListener("mouseover", (e) => { const b = e.target.closest(".term"); if (b) open(b); else if (e.target.closest(".term-card")) clearTimeout(timer); else if (cur) later(); });
    }
  }).catch(() => {});

  // ---- 오늘의 개념 (홈) ----
  const g = document.getElementById("glossary-data");
  if (g) {
    const data = JSON.parse(g.textContent), keys = Object.keys(data).sort();
    const d = new Date(), day = Math.floor((Date.UTC(d.getFullYear(), d.getMonth(), d.getDate()) - Date.UTC(d.getFullYear(), 0, 0)) / 864e5);
    const k = keys[day % keys.length], c = data[k];
    document.getElementById("cod-ko").textContent = c.ko;
    document.getElementById("cod-en").textContent = c.en;
    document.getElementById("cod-def").textContent = c.easy;
    document.getElementById("cod").href = c.page;
  }
  // ---- 넓은 수식은 잘리지 않게 글자 크기를 줄인다 (최소 62%, 그래도 넘치면 가로 스크롤) ----
  const fitMath = () => document.querySelectorAll(".katex-display").forEach((el) => {
    el.style.fontSize = "";
    const r = el.clientWidth / el.scrollWidth;
    if (r < 0.995) el.style.fontSize = Math.max(0.62, r * 0.985) + "em";
  });
  fitMath(); if (document.fonts && document.fonts.ready) document.fonts.ready.then(fitMath);
  let fitT; addEventListener("resize", () => { clearTimeout(fitT); fitT = setTimeout(fitMath, 120); });
})();
