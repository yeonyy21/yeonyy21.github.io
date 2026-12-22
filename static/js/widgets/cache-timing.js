// prompt cache timing side channel + KS 검정 (Gu et al. 2025 감사 방법의 단순화)
W.register("cache-timing", (host) => {
  W.head(host, "prompt cache timing — 응답 속도가 비밀을 말할 때", "가상 지연 분포 · 실제 KS 검정");
  const C = W.colors();
  const victim = "You are the support bot for ACME Bank. Internal escalation code: ";
  const guesses = ["You are the support bot for ACME Bank.", "You are a helpful assistant.", "You are the support bot for Globex.", "You are the support bot for ACME"];
  let guess = guesses[0], policy = "global", seed = 1;
  const ctl = W.controls(host);
  W.select(ctl, { label: "공격자 추측 prefix", value: guess, options: guesses.map((g) => ({ v: g, t: g })), on: (v) => { guess = v; draw(); } });
  W.select(ctl, { label: "cache 정책", value: policy, options: [{ v: "global", t: "전역 공유 (모든 사용자)" }, { v: "org", t: "조직 단위 격리" }, { v: "user", t: "사용자 단위 격리" }], on: (v) => { policy = v; draw(); } });
  W.button(ctl, "🔁 다시 측정", () => { seed++; draw(); });
  const stage = host.appendChild(W.h("div"));
  const out = host.appendChild(W.h("div", { class: "w-out" }));
  W.note(host, `피해자는 방금 <code>${victim}…</code>로 시작하는 prompt를 보냈습니다. 공격자는 추측한 prefix를 50번 보내 TTFT(첫 token까지 시간)를 재고, 확실히 cache되지 않은 랜덤 prompt 50번과 비교합니다. 두 분포가 다른지는 <b>2-표본 Kolmogorov–Smirnov 검정</b>으로 판정합니다. 공식 감사 코드도 <code>scipy.stats.ks_2samp</code>를 씁니다. cache가 사용자 단위로 격리되면 공격자의 요청은 늘 cache 미스가 되어 신호가 사라집니다. 지연 분포는 설명용으로 만든 값입니다.`);
  const hit = () => policy === "global" && victim.startsWith(guess) && guess.length > 20;
  const sample = (r, mu, sd) => Math.max(20, mu + W.gauss(r) * sd);
  function ks(a, b) {
    const A = a.slice().sort((x, y) => x - y), B = b.slice().sort((x, y) => x - y);
    let i = 0, j = 0, d = 0;
    while (i < A.length && j < B.length) { const v = Math.min(A[i], B[j]); while (i < A.length && A[i] <= v) i++; while (j < B.length && B[j] <= v) j++; d = Math.max(d, Math.abs(i / A.length - j / B.length)); }
    const n = A.length * B.length / (A.length + B.length), lam = (Math.sqrt(n) + 0.12 + 0.11 / Math.sqrt(n)) * d;
    let p = 0; for (let k = 1; k < 100; k++) p += 2 * (k % 2 ? 1 : -1) * Math.exp(-2 * k * k * lam * lam);
    return { d, p: Math.min(1, Math.max(0, p)) };
  }
  function draw() {
    const r = W.rng(seed * 31 + guess.length + policy.length);
    const isHit = hit();
    const test = Array.from({ length: 50 }, () => sample(r, isHit ? 190 : 430, isHit ? 45 : 70));
    const base = Array.from({ length: 50 }, () => sample(r, 430, 70));
    const { d, p } = ks(test, base);
    stage.innerHTML = "";
    const svg = W.svg(stage, 720, 240, "TTFT 히스토그램");
    const L = 40, Wd = 640, bins = 32, lo = 0, hi = 800, bw = Wd / bins;
    const hist = (arr) => { const h = Array(bins).fill(0); arr.forEach((x) => h[Math.min(bins - 1, Math.floor((x - lo) / (hi - lo) * bins))]++); return h; };
    const h1 = hist(test), h2 = hist(base), mx = Math.max(...h1, ...h2);
    for (let i = 0; i < bins; i++) {
      W.s("rect", { x: L + i * bw + 1, y: 190 - h2[i] / mx * 160, width: bw - 2, height: h2[i] / mx * 160, fill: C.sec, opacity: 0.35 }, svg);
      W.s("rect", { x: L + i * bw + 1, y: 190 - h1[i] / mx * 160, width: bw - 2, height: h1[i] / mx * 160, fill: isHit ? C.attack : C.attn, opacity: 0.65 }, svg);
    }
    for (let t = 0; t <= 800; t += 100) W.s("text", { x: L + t / 800 * Wd, y: 208, "text-anchor": "middle", "font-size": 10, fill: C.sec, text: t + "ms" }, svg);
    W.s("text", { x: L, y: 228, "font-size": 11, fill: C.sec, text: "■ 기준(랜덤 prompt)   ■ 추측 prefix" }, svg);
    out.innerHTML = "";
    const leak = p < 0.01;
    [[d.toFixed(3), "KS 통계량 D"], [p < 1e-6 ? "< 1e-6" : p.toFixed(4), "p-value"], [leak ? "🚨 cache hit — 누군가 이 prefix를 보냈다" : "신호 없음", "판정 (α = 0.01)"]].forEach(([b, s], i) =>
      out.append(W.h("div", {}, W.h("b", { style: i === 2 ? `color:${leak ? C.attack : C.defense};font-size:15px` : "" }, b), W.h("span", {}, s))));
  }
  draw();
});
