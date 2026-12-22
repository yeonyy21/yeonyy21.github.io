// VLM — 이미지와 영상이 context에서 몇 token을 차지하는지 (공개된 patch/merge 설정으로 계산)
W.register("vlm-tokens", (host) => {
  W.head(host, "이미지 한 장은 몇 token일까", "공개 config 기준 계산");
  const C = W.colors(), M = {
    qwen: { t: "Qwen4 (patch 16, 2×2 merge)", px: 32, ctx: 1048576, f: (w, h) => [Math.max(1, Math.round(w / 32)), Math.max(1, Math.round(h / 32))], n: "원본 해상도를 32의 배수로 맞춰 그대로 사용" },
    gemma: { t: "Gemma 4 (기본 예산 280)", px: 48, ctx: 262144, f: (w, h) => { let s = Math.sqrt((280 * 48 * 48) / (w * h)); return [Math.max(1, Math.floor((w * s) / 48)), Math.max(1, Math.floor((h * s) / 48))]; }, n: "이미지를 280 token 안에 들어가게 크기 조절" },
    llava: { t: "LLaVA-1.5 (고정 336²)", px: 14, ctx: 4096, f: () => [24, 24], n: "어떤 이미지든 336 × 336으로 바꿔 576 token" },
  };
  let m = "qwen", w = 1280, h = 720, k = 1, video = 0;
  const ctl = W.controls(host);
  W.select(ctl, { label: "모델", value: m, options: Object.entries(M).map(([v, o]) => ({ v, t: o.t })), on: (v) => { m = v; draw(); } });
  W.slider(ctl, { label: "가로", min: 224, max: 3840, step: 32, value: w, fmt: (v) => v + "px", on: (v) => { w = v; draw(); } });
  W.slider(ctl, { label: "세로", min: 224, max: 2176, step: 32, value: h, fmt: (v) => v + "px", on: (v) => { h = v; draw(); } });
  W.slider(ctl, { label: "이미지 수", min: 1, max: 50, value: k, on: (v) => { k = v; draw(); } });
  const out = host.appendChild(W.h("div", { class: "w-out" })), stage = host.appendChild(W.h("div"));
  function draw() {
    const o = M[m], [a, b] = o.f(w, h), n = a * b, tot = n * k, share = tot / o.ctx;
    out.innerHTML = "";
    [[n.toLocaleString(), `이미지 1장의 token (${a} × ${b})`, C.attn], [tot.toLocaleString(), `${k}장 합계`, C.model], [(share * 100).toFixed(share < 0.01 ? 2 : 1) + "%", `context ${o.ctx.toLocaleString()} 중 비율`, share > 1 ? C.attack : share > 0.5 ? C.model : C.defense], ["약 " + Math.round(tot * 0.75).toLocaleString() + "단어", "같은 자리에 들어갈 영어 글", C.pri]].forEach(([v, l, c]) => out.append(W.h("div", {}, W.h("b", { style: `color:${c}` }, v), W.h("span", {}, l))));
    stage.innerHTML = "";
    const svg = W.svg(stage, 720, 270, "이미지를 나누는 격자와 context 사용량"), sc = Math.min(330 / w, 178 / h), iw = w * sc, ih = h * sc, x0 = 12, y0 = 28;
    W.s("text", { x: 12, y: 18, "font-size": 12.5, "font-weight": 700, fill: C.pri, text: `한 칸 = token 1개` }, svg);
    W.s("rect", { x: x0, y: y0, width: iw, height: ih, rx: 4, fill: C.attn, "fill-opacity": 0.13, stroke: C.attn }, svg);
    const step = Math.max(1, Math.ceil(Math.max(a, b) / 60)); let d = "";
    for (let i = step; i < a; i += step) d += `M${(x0 + (iw * i) / a).toFixed(1)} ${y0}v${ih.toFixed(1)}`;
    for (let j = step; j < b; j += step) d += `M${x0} ${(y0 + (ih * j) / b).toFixed(1)}h${iw.toFixed(1)}`;
    if (d) W.s("path", { d, stroke: C.attn, "stroke-width": 0.6, opacity: 0.75, fill: "none" }, svg);
    if (step > 1) W.s("text", { x: x0, y: y0 + ih + 15, "font-size": 11, fill: C.sec, text: `(선은 ${step}칸마다 하나씩 표시)` }, svg);
    [["모델의 방식", o.n], ["한 token이 보는 넓이", m === "llava" ? "줄인 이미지에서 14 × 14 pixel" : m === "gemma" ? "크기 조절 후 48 × 48 pixel" : "32 × 32 pixel"], ["작은 글씨 읽기", m === "llava" ? "큰 이미지는 많이 축소되어 불리" : m === "gemma" ? "기본값에서는 불리, 예산을 늘리면 개선" : "해상도를 유지하므로 유리, 대신 비쌈"]].forEach(([t, v], i) => { W.s("text", { x: 372, y: 44 + i * 56, "font-size": 11.5, fill: C.sec, text: t }, svg); W.s("text", { x: 372, y: 63 + i * 56, "font-size": 13, "font-weight": 700, fill: C.pri, text: v }, svg); });
    W.s("rect", { x: 12, y: 236, width: 696, height: 20, rx: 6, fill: C.border, "fill-opacity": 0.6 }, svg);
    W.s("rect", { x: 12, y: 236, width: Math.max(2, 696 * Math.min(1, share)), height: 20, rx: 6, fill: share > 1 ? C.attack : C.attn }, svg);
    W.s("text", { x: 708, y: 229, "text-anchor": "end", "font-size": 11.5, fill: share > 1 ? C.attack : C.sec, text: share > 1 ? "context를 넘습니다" : "이미지가 차지한 context" }, svg);
  }
  draw();
  W.note(host, "Qwen4에서 4K 화면 캡처(3840 × 2176)를 여러 장 넣어 보세요. 이미지 token은 글자 token과 <b>똑같은 자리</b>를 차지하고, KV cache도 똑같이 씁니다. 실제 서비스는 최소·최대 pixel 제한이 있어 값이 조금 다를 수 있습니다.");
});
