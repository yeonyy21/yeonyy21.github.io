// 대문 단면도: 번호나 설명 칸을 가리키면 같은 번호의 부품만 또렷하게 남긴다.
(() => {
  const root = document.getElementById("anatomy");
  if (!root) return;
  const parts = [...root.querySelectorAll(".an-parts > li")];
  const marks = [...root.querySelectorAll(".an-tower [data-k]")];
  const nums = [...root.querySelectorAll(".an-tower .num")];
  const play = document.getElementById("an-play");
  let timer = 0;

  const show = (k) => {
    root.classList.toggle("focus", !!k);
    marks.forEach((m) => m.classList.toggle("on", !!k && m.dataset.k.split(" ").includes(k)));
    nums.forEach((n) => n.classList.toggle("on", n.dataset.go === k));
    parts.forEach((p) => p.classList.toggle("on", p.dataset.p === k));
  };
  const stop = () => {
    if (!timer) return;
    clearInterval(timer); timer = 0; play.textContent = "차례로 따라가기"; show(null);
  };

  const bind = (el, k) => {
    el.addEventListener("pointerenter", (e) => { if (e.pointerType === "mouse" && !timer) show(k); });
    el.addEventListener("pointerleave", (e) => { if (e.pointerType === "mouse" && !timer) show(null); });
    el.addEventListener("focusin", () => { if (!timer) show(k); });
    el.addEventListener("focusout", () => { if (!timer) show(null); });
  };
  parts.forEach((p) => bind(p, p.dataset.p));
  nums.forEach((n) => {
    bind(n, n.dataset.go);
    n.addEventListener("click", (e) => {
      e.preventDefault(); stop(); show(n.dataset.go);
      root.querySelector("#an-" + n.dataset.go).scrollIntoView({ block: "nearest", behavior: "smooth" });
    });
  });

  // 빈 곳을 누르면 강조를 푼다
  document.addEventListener("click", (e) => {
    if (!timer && !e.target.closest("#anatomy .num, #anatomy li, #an-play")) show(null);
  });

  play.hidden = false;
  play.addEventListener("click", () => {
    if (timer) return stop();
    let i = 1; show("1"); play.textContent = "멈추기";
    timer = setInterval(() => { if (++i > 8) stop(); else show(String(i)); }, 2600);
  });
})();
