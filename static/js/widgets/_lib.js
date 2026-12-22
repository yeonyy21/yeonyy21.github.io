// 위젯 공용 라이브러리 — 각 위젯 파일은 W.register(name, (host, opts) => {...}) 로 등록
(() => {
  const NS = "http://www.w3.org/2000/svg";
  const W = (window.W = {});
  const registry = {};

  W.register = (name, fn) => {
    registry[name] = fn;
    const run = () => document.querySelectorAll(`.widget[data-widget="${name}"]`).forEach((host) => {
      if (host.dataset.mounted) return; host.dataset.mounted = "1";
      try { fn(host, { ...host.dataset }); } catch (e) { console.error("[widget]", name, e); host.insertAdjacentHTML("beforeend", `<p class="w-note">시각화를 불러오지 못했어요: ${e.message}</p>`); }
    });
    document.readyState === "loading" ? document.addEventListener("DOMContentLoaded", run) : run();
  };

  W.css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  W.colors = () => ({
    attn: W.css("--c-attn"), attack: W.css("--c-attack"), defense: W.css("--c-defense"), model: W.css("--c-model"),
    paper: W.css("--c-paper"), mem: W.css("--c-mem"), hw: W.css("--c-hw"), train: W.css("--c-train"), sys: W.css("--c-sys"),
    pri: W.css("--primary"), sec: W.css("--secondary"), border: W.css("--border"), entry: W.css("--entry"), theme: W.css("--theme"), tert: W.css("--tertiary"),
  });
  W.onTheme = (fn) => new MutationObserver(fn).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

  W.h = (tag, attrs = {}, ...kids) => {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === "on") for (const [ev, f] of Object.entries(v)) n.addEventListener(ev, f);
      else if (k === "html") n.innerHTML = v;
      else if (k === "class") n.className = v;
      else n.setAttribute(k, v);
    }
    kids.flat().forEach((c) => c != null && n.append(c.nodeType ? c : document.createTextNode(c)));
    return n;
  };
  W.s = (tag, attrs = {}, parent) => {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "text") n.textContent = v;
      else if (k === "style") n.setAttribute("style", (n.getAttribute("style") || "") + ";" + v);
      else if (/^(fill|stroke|stop-color)$/.test(k) && /var\(|color-mix/.test(String(v))) n.style.setProperty(k, v);
      else n.setAttribute(k, v);
    }
    if (parent) parent.appendChild(n);
    return n;
  };
  W.svg = (host, w, h, label) => W.s("svg", { viewBox: `0 0 ${w} ${h}`, class: "w-svg", role: "img", "aria-label": label || "" }, host);

  W.head = (host, title, tag) => host.appendChild(W.h("div", { class: "w-head" }, W.h("span", { class: "w-title" }, title), tag ? W.h("span", { class: "w-tag" }, tag) : null));
  W.controls = (host) => host.appendChild(W.h("div", { class: "w-controls" }));
  W.note = (host, html) => host.appendChild(W.h("p", { class: "w-note", html }));

  W.slider = (box, { label, min, max, step = 1, value, fmt = (v) => v, on }) => {
    const out = W.h("output", {}, fmt(value));
    const inp = W.h("input", { type: "range", min, max, step, value, "aria-label": label });
    inp.addEventListener("input", () => { out.textContent = fmt(+inp.value); on(+inp.value); });
    box.appendChild(W.h("label", {}, label, inp, out));
    return { input: inp, set(v) { inp.value = v; out.textContent = fmt(v); } };
  };
  W.select = (box, { label, options, value, on }) => {
    const sel = W.h("select", { "aria-label": label }, options.map((o) => W.h("option", { value: o.v }, o.t)));
    sel.value = value; sel.addEventListener("change", () => on(sel.value));
    box.appendChild(W.h("label", {}, label, sel));
    return sel;
  };
  W.button = (box, text, on, cls = "") => { const b = W.h("button", { class: "w-btn " + cls, type: "button" }, text); b.addEventListener("click", () => on(b)); box.appendChild(b); return b; };

  // 결정적 난수 (mulberry32)
  W.rng = (seed = 1) => () => { seed |= 0; seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  W.gauss = (r) => { let u = 0, v = 0; while (!u) u = r(); while (!v) v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
  W.hash = (str) => { let h = 2166136261; for (const ch of str) { h ^= ch.codePointAt(0); h = Math.imul(h, 16777619); } return h >>> 0; };
  W.softmax = (xs, T = 1) => { const m = Math.max(...xs.filter(isFinite)); const e = xs.map((x) => (isFinite(x) ? Math.exp((x - m) / T) : 0)); const z = e.reduce((a, b) => a + b, 0) || 1; return e.map((x) => x / z); };
  W.fmtBytes = (b) => { const u = ["B", "KB", "MB", "GB", "TB"]; let i = 0; while (b >= 1024 && i < u.length - 1) { b /= 1024; i++; } return (b >= 100 ? b.toFixed(0) : b >= 10 ? b.toFixed(1) : b.toFixed(2)) + " " + u[i]; };
  W.models = () => { const el = document.getElementById("models-json"); return el ? JSON.parse(el.textContent) : []; };
  // 색 보간 (0..1) — heatmap
  W.heat = (v, c1, c2) => `color-mix(in srgb, ${c2} ${Math.round(Math.max(0, Math.min(1, v)) * 100)}%, ${c1})`;
})();
