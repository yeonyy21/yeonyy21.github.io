// MHA / GQA / MQA / MLA — query head와 KV head의 연결, head별 관점(toy)
W.register("mha-heads", (host) => {
  W.head(host, "Head 연결도 — 누가 어떤 KV를 보나", "연결은 정의 그대로 · attention 패턴은 toy");
  const C = W.colors(), H = 8, DH = 64;
  let mode = "GQA", G = 2, head = 1;
  const PAL = [C.attn, C.model, C.defense, C.paper, C.attack, C.mem, C.hw || C.model, C.train || C.attn];
  const ctl = W.controls(host);
  W.select(ctl, { label: "방식", value: mode, options: [["MHA", "MHA (head마다 KV)"], ["GQA", "GQA (그룹 공유)"], ["MQA", "MQA (전부 공유)"], ["MLA", "MLA (latent 공유)"]].map(([v, t]) => ({ v, t })), on: (v) => { mode = v; draw(); } });
  W.select(ctl, { label: "GQA 그룹 수", value: "2", options: ["1", "2", "4", "8"].map((v) => ({ v, t: v })), on: (v) => { G = +v; mode = mode === "MLA" ? "MLA" : mode; draw(); } });
  const out = host.appendChild(W.h("div", { class: "w-out" }));
  const stage = host.appendChild(W.h("div"));
  const TOK = ["The", "cat", "sat", "because", "it", "was", "tired"];
  const VIEWS = [
    { n: "바로 앞 token", f: (i, j) => (j === i - 1 ? 3 : j === i ? 0.6 : 0) },
    { n: "대명사 → 명사", f: (i, j) => (i === 4 && j === 1 ? 4 : i > 4 && j === 1 ? 2.2 : j === i ? 1 : 0) },
    { n: "첫 token (attention sink)", f: (i, j) => (j === 0 ? 3.4 : 0) },
    { n: "자기 자신", f: (i, j) => (j === i ? 3.2 : 0) },
    { n: "동사 찾기", f: (i, j) => (j === 2 || j === 5 ? 2.6 : 0) },
    { n: "두 칸 앞", f: (i, j) => (j === i - 2 ? 3 : j === i ? 0.8 : 0) },
    { n: "접속사 이후 구간", f: (i, j) => (j >= 3 && i >= 3 ? 2 : 0.2) },
    { n: "골고루 보기", f: () => 0 },
  ];
  function draw() {
    const g = mode === "MHA" ? H : mode === "MQA" ? 1 : G, mla = mode === "MLA";
    const cached = mla ? 4 * DH + DH / 2 : 2 * g * DH, full = 2 * H * DH;
    out.innerHTML = "";
    [[mla ? "latent 1개 + RoPE key" : `${g} 개`, "저장하는 KV head"], [cached.toLocaleString(), "token당 저장 원소 (layer 하나)"], [(full / cached).toFixed(1).replace(".0", "") + "배", "MHA 대비 절약"]].forEach(([b, s]) => out.append(W.h("div", {}, W.h("b", {}, b), W.h("span", {}, s))));
    stage.innerHTML = "";
    const svg = W.svg(stage, 720, 400, "query head와 KV head의 연결");
    const qx = (i) => 60 + i * 44, y0 = 40, y1 = 190;
    W.s("text", { x: 38, y: 20, "font-size": 12, fill: C.sec, text: `Query head ${H}개 (눌러 보세요)` }, svg);
    const kvx = (k) => { const s = H / g; return (qx(k * s) + qx(k * s + s - 1)) / 2; };
    for (let i = 0; i < H; i++) {
      const k = mla ? 0 : Math.floor(i / (H / g)), tx = mla ? 214 : kvx(k), on = i === head;
      W.s("path", { d: `M${qx(i)} ${y0 + 26}C${qx(i)} ${y0 + 80} ${tx} ${y1 - 60} ${tx} ${y1 - (mla ? 4 : 2)}`, fill: "none", stroke: PAL[i], "stroke-width": on ? 3.2 : 1.6, opacity: on ? 1 : 0.42 }, svg);
      const grp = W.s("g", { style: "cursor:pointer", tabindex: 0, role: "button", "aria-label": `head ${i + 1}` }, svg);
      W.s("rect", { x: qx(i) - 16, y: y0, width: 32, height: 26, rx: 6, fill: PAL[i], opacity: on ? 1 : 0.55, stroke: on ? C.pri : "none", "stroke-width": 2 }, grp);
      W.s("text", { x: qx(i), y: y0 + 17, "text-anchor": "middle", "font-size": 12, "font-weight": 700, fill: C.theme, text: "Q" + (i + 1) }, grp);
      grp.addEventListener("click", () => { head = i; draw(); });
      grp.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); head = i; draw(); } });
    }
    if (mla) {
      W.s("rect", { x: 110, y: y1, width: 208, height: 34, rx: 8, fill: C.mem, opacity: 0.85 }, svg);
      W.s("text", { x: 214, y: y1 + 22, "text-anchor": "middle", "font-size": 13, "font-weight": 700, fill: C.theme, text: "latent c^KV (head 공용)" }, svg);
      W.s("text", { x: 214, y: 128, "text-anchor": "middle", "font-size": 11.5, fill: C.sec, text: "head마다 다른 W^UK, W^UV로 읽기" }, svg);
    } else for (let k = 0; k < g; k++) {
      const x = kvx(k), w = Math.min(60, 300 / g);
      W.s("rect", { x: x - w / 2, y: y1, width: w, height: 34, rx: 6, fill: C.mem, opacity: 0.85 }, svg);
      W.s("text", { x, y: y1 + 22, "text-anchor": "middle", "font-size": g === 8 ? 10.5 : 12.5, "font-weight": 700, fill: C.theme, text: "KV" + (k + 1) }, svg);
    }
    W.s("text", { x: 38, y: y1 + 58, "font-size": 12, fill: C.sec, text: "KV cache에 저장되는 것" }, svg);
    // 저장량 막대
    [["MHA", 2 * H * DH], ["GQA-" + G, 2 * G * DH], ["MQA", 2 * DH], ["MLA", 4.5 * DH]].forEach(([n, v], r) => {
      const y = 274 + r * 28, on = n.startsWith(mode), w = 260 * v / full;
      W.s("text", { x: 38, y: y + 13, "font-size": 12, "font-weight": on ? 700 : 400, fill: on ? C.pri : C.sec, text: n }, svg);
      W.s("rect", { x: 92, y, width: w, height: 17, rx: 4, fill: on ? C.mem : C.tert, stroke: C.border }, svg);
      W.s("text", { x: 98 + w, y: y + 13, "font-size": 11, fill: C.sec, text: v }, svg);
    });
    // head 관점
    const V = VIEWS[head], cs = 34, X = 470, Y = 72;
    W.s("text", { x: X - 62, y: 20, "font-size": 13, "font-weight": 700, fill: PAL[head], text: `Q${head + 1}의 관점: ${V.n}` }, svg);
    TOK.forEach((t, i) => {
      W.s("text", { x: X - 8, y: Y + i * cs + 21, "text-anchor": "end", "font-size": 11.5, fill: C.pri, text: t }, svg);
      const cx = X + i * cs + cs / 2; W.s("text", { x: cx, y: Y - 8, "font-size": 11, fill: C.sec, transform: `rotate(-38 ${cx} ${Y - 8})`, text: t }, svg);
      const p = W.softmax(TOK.slice(0, i + 1).map((_, j) => V.f(i, j)), 1);
      TOK.forEach((_, j) => {
        W.s("rect", { x: X + j * cs + 1, y: Y + i * cs + 1, width: cs - 2, height: cs - 2, rx: 4, fill: j <= i ? PAL[head] : C.tert, opacity: j <= i ? 0.08 + p[j] * 0.92 : 0.25 }, svg);
        if (j <= i && p[j] >= 0.2) W.s("text", { x: X + j * cs + cs / 2, y: Y + i * cs + 21, "text-anchor": "middle", "font-size": 10, fill: p[j] > 0.5 ? C.theme : C.pri, text: p[j] > 0.995 ? "1.0" : p[j].toFixed(2).slice(1) }, svg);
      });
    });
    W.s("text", { x: X - 62, y: Y + 7 * cs + 22, "font-size": 11.5, fill: C.sec, text: "행 = query, 열 = key · 회색 = causal mask" }, svg);
  }
  draw();
  W.note(host, "head_dim 64, head 8개인 작은 모델 기준입니다. MLA 막대는 DeepSeek-V2 논문의 비율(d_c = 4·d_h, RoPE key = d_h / 2)을 따랐습니다. 오른쪽 패턴은 head마다 다른 역할을 할 수 있다는 것을 보여주기 위해 손으로 만든 예시입니다. <b>Q3</b>를 누르면 모든 token이 첫 token에 attention을 버리는 <b>attention sink</b> 모양을 볼 수 있습니다.");
});
