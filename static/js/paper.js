// 논문 노트: 현재 읽는 섹션을 목차에서 강조
(() => {
  const links = [...document.querySelectorAll(".toc a[href^='#']")];
  if (!links.length) return;
  const map = new Map(links.map((a) => [decodeURIComponent(a.getAttribute("href").slice(1)), a]));
  const heads = [...document.querySelectorAll(".post-content h2[id], .post-content h3[id]")].filter((h) => map.has(h.id));
  const io = new IntersectionObserver((ents) => {
    ents.forEach((e) => {
      if (e.isIntersecting) {
        links.forEach((a) => a.style.color = "");
        const a = map.get(e.target.id); if (a) a.style.color = "var(--c-attn)";
      }
    });
  }, { rootMargin: "-20% 0px -70% 0px" });
  heads.forEach((h) => io.observe(h));
})();
