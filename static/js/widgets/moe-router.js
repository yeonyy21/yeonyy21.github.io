// MoE router: Token-choice vs Expert-choice, 용량 제한, 그리고 batch 공유로 인한 정보 누출
W.register("moe-router", (host, opts) => {
  W.head(host, "MoE router — token은 어느 expert에게 가는가", "단순화한 routing · 고정된 점수");
  const C = W.colors();
  let E = 6, k = 2, cap = 3, mode = opts.mode || "token", attacker = false;
  const ctl = W.controls(host);
  W.select(ctl, { label: "routing", value: mode, options: [{ v: "token", t: "Token-choice top-k" }, { v: "expert", t: "Expert-choice (expert가 token 선택)" }], on: (v) => { mode = v; draw(); } });
  W.slider(ctl, { label: "expert 수 E", min: 3, max: 8, value: E, on: (v) => { E = v; draw(); } });
  W.slider(ctl, { label: "top-k", min: 1, max: 3, value: k, on: (v) => { k = v; draw(); } });
  W.slider(ctl, { label: "expert 용량", min: 1, max: 6, value: cap, on: (v) => { cap = v; draw(); } });
  W.button(ctl, "⚔ 같은 batch에 공격자 token 섞기", (b) => { attacker = !attacker; b.classList.toggle("on", attacker); draw(); }, "danger");
  const stage = host.appendChild(W.h("div"));
  const out = host.appendChild(W.h("div", { class: "w-out" }));
  W.note(host, "<b>Token-choice</b>에서는 각 token이 점수 상위 k개 expert를 고르고, expert 용량을 넘으면 token이 버려집니다(✕). <b>Expert-choice</b>에서는 각 expert가 batch 전체에서 점수 상위 '용량'개 token을 고릅니다. 어느 쪽이든 <b>같은 batch에 있는 다른 사람의 token이 내 token의 routing을 바꿀 수 있습니다</b>. 공격자 token을 섞으면 피해자 token(초록)이 expert에서 밀려나는 모습이 보입니다. 공격자가 이 차이를 출력에서 관찰하면 피해자 입력에 대한 정보가 새어 나갑니다. 'Stealing User Prompts from MoE'가 이 원리를 이용했습니다.");

  const victim = ["my", "secret", "is", "4", "2"];
  const adv = ["x1", "x2", "x3", "x4"];
  const score = (tok, e) => { const r = W.rng(W.hash(tok + "|" + e)); return r() + (tok.startsWith("x") && e === 1 ? 0.9 : 0); };
  function route(tokens) {
    const S = tokens.map((t) => Array.from({ length: E }, (_, e) => score(t.t, e)));
    const assign = tokens.map(() => []), dropped = tokens.map(() => []), load = Array(E).fill(0);
    if (mode === "token") {
      // batch 순서대로 처리: 공격자 token이 앞에 오도록(용량 선점)
      tokens.forEach((t, i) => {
        const pref = S[i].map((s, e) => [s, e]).sort((a, b) => b[0] - a[0]).slice(0, k);
        pref.forEach(([, e]) => { if (load[e] < cap) { load[e]++; assign[i].push(e); } else dropped[i].push(e); });
      });
    } else {
      for (let e = 0; e < E; e++) {
        const ranked = tokens.map((t, i) => [S[i][e], i]).sort((a, b) => b[0] - a[0] || a[1] - b[1]).slice(0, cap);
        ranked.forEach(([, i]) => { assign[i].push(e); load[e]++; });
      }
    }
    return { assign, dropped, load };
  }
  function draw() {
    const base = victim.map((t) => ({ t, who: "v" }));
    const tokens = attacker ? [...adv.map((t) => ({ t, who: "a" })), ...base] : base;
    const ref = route(base);
    const res = route(tokens);
    stage.innerHTML = "";
    const n = tokens.length, H = Math.max(n, E) * 40 + 40;
    const svg = W.svg(stage, 720, H, "MoE routing 다이어그램");
    const tx = 90, ex = 560, ty = (i) => 30 + i * ((H - 50) / Math.max(1, n - 1 || 1)), ey = (e) => 30 + e * ((H - 50) / Math.max(1, E - 1));
    W.s("rect", { x: 300, y: 20, width: 90, height: H - 40, rx: 12, fill: C.model, opacity: 0.12, stroke: C.model }, svg);
    W.s("text", { x: 345, y: H / 2, "text-anchor": "middle", "font-size": 12, "font-weight": 700, fill: C.model, text: "ROUTER" }, svg);
    W.s("text", { x: 345, y: H / 2 + 16, "text-anchor": "middle", "font-size": 10, fill: C.sec, text: mode === "token" ? `top-${k}` : `cap ${cap}` }, svg);
    tokens.forEach((t, i) => {
      const y = ty(i), col = t.who === "a" ? C.attack : C.defense;
      const lost = t.who === "v" && JSON.stringify(res.assign[i]) !== JSON.stringify(ref.assign[i - (attacker ? adv.length : 0)]);
      res.assign[i].forEach((e) => W.s("path", { d: `M${tx + 30} ${y} C 300 ${y}, 390 ${ey(e)}, ${ex - 40} ${ey(e)}`, fill: "none", stroke: col, "stroke-width": 2, opacity: 0.6, "stroke-dasharray": "6 4", class: "flowline" }, svg));
      (res.dropped[i] || []).forEach((e) => W.s("text", { x: tx + 50, y: y + 4, "font-size": 13, fill: C.attack, text: "✕" }, svg));
      W.s("rect", { x: tx - 40, y: y - 12, width: 70, height: 24, rx: 6, fill: col, opacity: lost ? 1 : 0.22, stroke: col, "stroke-width": lost ? 2.5 : 1 }, svg);
      W.s("text", { x: tx - 5, y: y + 4, "text-anchor": "middle", "font-size": 12, fill: lost ? "#fff" : C.pri, text: t.t }, svg);
      if (lost) W.s("text", { x: tx - 48, y: y + 4, "text-anchor": "end", "font-size": 10.5, fill: C.attack, text: "routing 변경!" }, svg);
    });
    for (let e = 0; e < E; e++) {
      const y = ey(e), l = res.load[e];
      W.s("rect", { x: ex - 40, y: y - 15, width: 120, height: 30, rx: 8, fill: C.entry, stroke: l >= cap ? C.attack : C.model, "stroke-width": l >= cap ? 2 : 1 }, svg);
      W.s("text", { x: ex - 30, y: y + 4, "font-size": 11.5, fill: C.pri, text: `Expert ${e}` }, svg);
      for (let c = 0; c < cap; c++) W.s("rect", { x: ex + 30 + c * 8, y: y - 6, width: 6, height: 12, rx: 1.5, fill: c < l ? C.model : C.tert }, svg);
    }
    const changed = tokens.filter((t, i) => t.who === "v" && JSON.stringify(res.assign[i]) !== JSON.stringify(ref.assign[i - (attacker ? adv.length : 0)])).length;
    const drops = res.dropped.reduce((a, d) => a + d.length, 0);
    out.innerHTML = "";
    [[`${changed} / ${victim.length}`, "routing이 바뀐 피해자 token"], [drops, "용량 초과로 버려진 배정"], [res.load.join(" · "), "expert별 부하"]].forEach(([b, s], i) =>
      out.append(W.h("div", {}, W.h("b", { style: i === 0 && changed ? `color:${C.attack}` : "" }, String(b)), W.h("span", {}, s))));
  }
  draw();
});
