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

  // ---- 명령 복사 버튼 ----
  document.addEventListener("click", async (e) => {
    const b = e.target.closest(".copy-cmd"); if (!b) return;
    try { await navigator.clipboard.writeText(b.dataset.cmd); const t = b.textContent; b.textContent = "✓ 복사됨: " + b.dataset.cmd; b.classList.add("ok"); setTimeout(() => { b.textContent = t; b.classList.remove("ok"); }, 2200); }
    catch (err) { prompt("복사해서 실행하세요", b.dataset.cmd); }
  });

  // ---- 오늘의 개념 (홈) ----
  const g = document.getElementById("glossary-data");
  if (g) {
    const data = JSON.parse(g.textContent), keys = Object.keys(data).sort();
    const d = new Date(), day = Math.floor((Date.UTC(d.getFullYear(), d.getMonth(), d.getDate()) - Date.UTC(d.getFullYear(), 0, 0)) / 864e5);
    const k = keys[day % keys.length], c = data[k];
    document.getElementById("cod-ko").textContent = c.ko;
    document.getElementById("cod-en").textContent = "CONCEPT · " + c.en;
    document.getElementById("cod-def").textContent = c.def;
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
