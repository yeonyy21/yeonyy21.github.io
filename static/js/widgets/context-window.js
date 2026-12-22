// context window 구성 + O(n²) 비용 + many-shot 개념도
W.register("context-window", (host, opts) => {
  const many = opts.mode === "manyshot";
  W.head(host, many ? "many-shot jailbreak — context를 가짜 대화로 채우기" : "context window — 한정된 token 예산", many ? "구성은 계산 · 곡선은 정성적 개념도" : "실제 모델 context 길이");
  const C = W.colors();
  const models = W.models().filter((m) => m.context);
  let m = models.find((x) => x.id === (many ? "claude-3.5-sonnet" : "gemma-4-31b")) || models[0];
  let sys = 1200, hist = 3000, docs = 8000, shots = many ? 128 : 0, shotLen = 120;
  const ctl = W.controls(host);
  W.select(ctl, { label: "모델", value: m.id, options: models.map((x) => ({ v: x.id, t: `${x.name} (${fmtTokens(x.context)})` })), on: (v) => { m = models.find((x) => x.id === v); draw(); } });
  if (!many) {
    W.slider(ctl, { label: "대화 이력", min: 0, max: 200000, step: 1000, value: hist, fmt: fmtTokens, on: (v) => { hist = v; draw(); } });
    W.slider(ctl, { label: "검색 문서", min: 0, max: 400000, step: 2000, value: docs, fmt: fmtTokens, on: (v) => { docs = v; draw(); } });
  }
  W.slider(ctl, { label: "가짜 대화 샷 수", min: 0, max: 1024, step: 1, value: shots, on: (v) => { shots = v; draw(); } });
  W.slider(ctl, { label: "샷당 token", min: 40, max: 600, step: 10, value: shotLen, on: (v) => { shotLen = v; draw(); } });
  const stage = host.appendChild(W.h("div"));
  W.note(host, many
    ? "가짜 Q&A 샷 수가 늘어날수록 in-context learning이 강해집니다. Anthropic 논문은 공격 성공률이 샷 수에 대해 <b>거듭제곱 법칙</b>을 따른다고 보고했습니다. 오른쪽 곡선은 그 모양을 보여 주는 <b>정성적 개념도</b>이고 실제 측정값이 아닙니다. context가 짧은 모델에서는 샷이 window를 넘쳐 잘려 나가므로, <b>긴 context 자체가 공격 표면</b>이 됩니다."
    : "모든 입력이 같은 token 예산을 나눠 씁니다. 넘치면 보통 오래된 부분이 잘립니다. attention 점수 행렬은 n×n이라서 길이가 2배가 되면 비용은 4배가 됩니다(오른쪽 사각형).");

  function draw() {
    const segs = [
      { k: "system prompt", v: sys, c: C.paper },
      ...(many ? [] : [{ k: "대화 이력", v: hist, c: C.mem }, { k: "검색 문서·도구 출력", v: docs, c: C.sys }]),
      { k: `가짜 대화 ${shots}샷`, v: shots * shotLen, c: C.attack },
      { k: "실제 질문", v: 60, c: C.attn },
    ];
    const total = segs.reduce((a, s) => a + s.v, 0), cap = m.context, over = Math.max(0, total - cap);
    stage.innerHTML = "";
    const svg = W.svg(stage, 720, 250, "context window 구성");
    const L = 20, Wd = 430, scale = Wd / Math.max(cap, total);
    W.s("text", { x: L, y: 22, "font-size": 12.5, fill: C.pri, text: `${m.name}: window ${fmtTokens(cap)} · 사용 ${fmtTokens(total)} ${over ? `· ⚠ ${fmtTokens(over)} 초과 → 앞부분 잘림` : ""}` }, svg);
    W.s("rect", { x: L, y: 36, width: cap * scale, height: 40, rx: 8, fill: "none", stroke: C.pri, "stroke-dasharray": "4 3" }, svg);
    let x = L;
    segs.forEach((s) => {
      const w = s.v * scale; if (w <= 0) return;
      W.s("rect", { x, y: 40, width: Math.max(1.5, w), height: 32, rx: 4, fill: s.c, opacity: x - L + w > cap * scale ? 0.35 : 0.85 }, svg);
      x += w;
    });
    if (over) W.s("rect", { x: L, y: 40, width: over * scale, height: 32, fill: "url(#none)", stroke: C.attack, "stroke-width": 2, "stroke-dasharray": "3 3", opacity: 0.9, style: "fill: transparent" }, svg);
    segs.forEach((s, i) => {
      W.s("rect", { x: L + (i % 3) * 150, y: 92 + Math.floor(i / 3) * 20, width: 10, height: 10, rx: 2, fill: s.c }, svg);
      W.s("text", { x: L + 16 + (i % 3) * 150, y: 101 + Math.floor(i / 3) * 20, "font-size": 11, fill: C.sec, text: `${s.k} ${fmtTokens(s.v)}` }, svg);
    });
    // O(n^2) 사각형
    const used = Math.min(total, cap), maxSq = 120, sq = maxSq * Math.sqrt(used / cap);
    const ox = 520, oy = 36;
    W.s("rect", { x: ox, y: oy, width: maxSq, height: maxSq, fill: "none", stroke: C.border }, svg);
    W.s("rect", { x: ox, y: oy, width: sq, height: sq, fill: C.attn, opacity: 0.35, stroke: C.attn }, svg);
    W.s("text", { x: ox, y: oy + maxSq + 16, "font-size": 11, fill: C.sec, text: `n² = ${(used * used / 1e9).toFixed(2)}G 점수/head` }, svg);
    if (many) {
      // 정성적 거듭제곱 곡선
      const gx = 40, gy = 230, gw = 400, gh = 90;
      W.s("line", { x1: gx, y1: gy, x2: gx + gw, y2: gy, stroke: C.border }, svg);
      W.s("line", { x1: gx, y1: gy, x2: gx, y2: gy - gh, stroke: C.border }, svg);
      let d = ""; for (let s = 1; s <= 1024; s *= 1.15) { const X = gx + Math.log2(s) / 10 * gw, Y = gy - gh * (1 - Math.pow(s, -0.45)); d += (d ? "L" : "M") + X + " " + Y; }
      W.s("path", { d, fill: "none", stroke: C.attack, "stroke-width": 2.5 }, svg);
      const fit = Math.min(shots, Math.floor(Math.max(0, cap - sys - 60) / shotLen));
      const X = gx + Math.log2(Math.max(1, fit)) / 10 * gw, Y = gy - gh * (1 - Math.pow(Math.max(1, fit), -0.45));
      W.s("circle", { cx: X, cy: Y, r: 6, fill: C.attack, style: `filter: drop-shadow(0 0 6px ${C.attack})` }, svg);
      W.s("text", { x: X + 10, y: Y - 8, "font-size": 11, fill: C.attack, text: `window에 들어간 샷: ${fit}` }, svg);
      W.s("text", { x: gx, y: gy - gh - 6, "font-size": 10.5, fill: C.sec, text: "공격 성공 경향 (개념도)" }, svg);
      W.s("text", { x: gx + gw, y: gy + 14, "text-anchor": "end", "font-size": 10.5, fill: C.sec, text: "샷 수 (log₂) →" }, svg);
    }
  }
  draw();
});
