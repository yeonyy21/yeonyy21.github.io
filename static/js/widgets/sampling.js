// decoding/sampling: temperature, top-k, top-p, logit bias
W.register("sampling", (host) => {
  W.head(host, "다음 token 고르기 — temperature · top-k · top-p · logit bias", "toy logit");
  const C = W.colors();
  const toks = [" Paris", " the", " a", " located", " Lyon", " not", " France", " known", " beautiful", " (", " Marseille", " PWNED"];
  const logits = [7.2, 4.1, 3.9, 3.4, 2.6, 2.2, 2.0, 1.7, 1.2, 0.8, 0.5, -2.5];
  let T = 1, K = 12, P = 1, biasTok = 11, bias = 0, picked = null;
  const ctl = W.controls(host);
  W.slider(ctl, { label: "temperature T", min: 0.1, max: 2.5, step: 0.05, value: T, fmt: (v) => v.toFixed(2), on: (v) => { T = v; draw(); } });
  W.slider(ctl, { label: "top-k", min: 1, max: 12, value: K, on: (v) => { K = v; draw(); } });
  W.slider(ctl, { label: "top-p", min: 0.1, max: 1, step: 0.01, value: P, fmt: (v) => v.toFixed(2), on: (v) => { P = v; draw(); } });
  W.select(ctl, { label: "logit bias 대상", value: "11", options: toks.map((t, i) => ({ v: String(i), t: JSON.stringify(t) })), on: (v) => { biasTok = +v; draw(); } });
  W.slider(ctl, { label: "bias", min: -10, max: 12, step: 0.5, value: 0, on: (v) => { bias = v; draw(); } });
  W.button(ctl, "🎲 sampling", () => {
    const p = probs(); let u = Math.random(), i = 0; for (; i < p.length; i++) { u -= p[i]; if (u <= 0) break; }
    picked = Math.min(i, p.length - 1); draw();
  });
  const stage = host.appendChild(W.h("div"));
  const out = host.appendChild(W.h("div", { class: "w-out" }));
  W.note(host, "prompt는 <code>The capital of France is</code>입니다. logit을 T로 나눈 뒤 softmax를 하고, top-k와 top-p로 후보를 자른 다음 다시 정규화합니다. <b>logit bias</b>는 여러 API가 제공했던 기능으로, 특정 token의 logit에 원하는 값을 더합니다. 모델 탈취 논문(Carlini et al. 2024)은 logit bias와 logprob을 조합해 <b>숨겨진 logit vector 전체를 복원</b>했습니다. 편의 기능이 곧 공격 표면이 된 사례입니다.");
  function probs() {
    const lg = logits.map((l, i) => l + (i === biasTok ? bias : 0));
    let p = W.softmax(lg, T);
    const order = p.map((x, i) => [x, i]).sort((a, b) => b[0] - a[0]);
    const keep = new Set(); let cum = 0;
    for (const [x, i] of order) { if (keep.size >= K) break; if (cum >= P && keep.size) break; keep.add(i); cum += x; }
    p = p.map((x, i) => (keep.has(i) ? x : 0)); const z = p.reduce((a, b) => a + b, 0); return p.map((x) => x / z);
  }
  function draw() {
    const p = probs();
    stage.innerHTML = "";
    const svg = W.svg(stage, 720, 300, "다음 token 확률 막대");
    const bw = 720 / toks.length;
    toks.forEach((t, i) => {
      const h = p[i] * 220, x = i * bw + 6;
      W.s("rect", { x, y: 250 - h, width: bw - 12, height: Math.max(1, h), rx: 5, fill: i === picked ? C.model : i === biasTok && bias ? C.attack : C.attn, opacity: p[i] ? 0.9 : 0.15 }, svg);
      if (!p[i]) W.s("text", { x: x + (bw - 12) / 2, y: 244, "text-anchor": "middle", "font-size": 14, fill: C.sec, text: "✕" }, svg);
      W.s("text", { x: x + (bw - 12) / 2, y: 266, "text-anchor": "middle", "font-size": 10.5, fill: C.pri, text: t.trim() || t }, svg);
      W.s("text", { x: x + (bw - 12) / 2, y: 245 - h, "text-anchor": "middle", "font-size": 10, fill: C.sec, text: p[i] ? (p[i] * 100).toFixed(p[i] < 0.1 ? 1 : 0) + "%" : "" }, svg);
    });
    const H = -p.reduce((s, x) => s + (x > 0 ? x * Math.log2(x) : 0), 0);
    out.innerHTML = "";
    [[H.toFixed(2) + " bits", "엔트로피"], [p.filter((x) => x > 0).length, "후보 token 수"], [picked != null ? JSON.stringify(toks[picked]) : "—", "샘플된 token"]].forEach(([b, s]) => out.append(W.h("div", {}, W.h("b", {}, String(b)), W.h("span", {}, s))));
  }
  draw();
});
