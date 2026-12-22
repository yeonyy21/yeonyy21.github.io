// tensor 모양 추적기: Transformer 블록 한 번을 지나며 tensor가 어떻게 변하는지
W.register("tensor-shapes", (host, opts) => {
  W.head(host, "tensor 모양 추적기 — 블록 하나를 통과하는 여정", "실제 config 기반");
  const models = W.models().filter((m) => m.layers);
  let m = models.find((x) => x.id === (opts.preset || "llama-3.1-8b")) || models[0];
  let B = 1, T = 2048, step = 0, timer = null;
  const ctl = W.controls(host);
  W.select(ctl, { label: "모델", value: m.id, options: models.map((x) => ({ v: x.id, t: x.name })), on: (v) => { m = models.find((x) => x.id === v); draw(); } });
  W.slider(ctl, { label: "batch B", min: 1, max: 32, value: B, on: (v) => { B = v; draw(); } });
  W.slider(ctl, { label: "seq T", min: 6, max: 17, value: 11, fmt: (v) => 2 ** v, on: (v) => { T = 2 ** v; draw(); } });
  const play = W.button(ctl, "▶ 자동 재생", (b) => {
    if (timer) { clearInterval(timer); timer = null; b.textContent = "▶ 자동 재생"; return; }
    b.textContent = "⏸ 정지"; timer = setInterval(() => { step = (step + 1) % steps().length; draw(); }, 1600);
  });
  const strip = host.appendChild(W.h("div", { class: "w-tokens", style: "margin:8px 0" }));
  const stage = host.appendChild(W.h("div"));
  const info = host.appendChild(W.h("div", { class: "w-out" }));
  W.note(host, "직육면체의 각 변은 그 축 크기의 <b>로그</b>에 비례합니다. 4차원 tensor는 head 축을 겹친 판으로 그렸습니다. 메모리는 BF16(2바이트) 기준이고, 실제 구현은 일부 중간 tensor를 저장하지 않기도 합니다(예: FlashAttention은 T×T 점수 행렬을 HBM에 쓰지 않음).");

  const steps = () => {
    const d = m.d_model, h = m.heads, kv = m.attn === "MLA" ? m.heads : m.kv_heads, dh = m.head_dim, ff = m.ffn || d * 4, v = 128000;
    const moe = m.arch === "moe";
    return [
      { n: "token id", s: [B, T], ax: ["B", "T"], d: "tokenizer가 만든 정수 sequence. 아직 '의미'는 없다." },
      { n: "embedding", s: [B, T, d], ax: ["B", "T", "d_model"], d: `E[id] lookup으로 각 token이 ${d}차원 vector가 된다. 이것이 residual stream의 시작.` },
      { n: "Q projection", s: [B, h, T, dh], ax: ["B", "heads", "T", "d_head"], d: `x·W_Q 후 ${h}개 head로 쪼갠다(${h}×${dh}).` },
      { n: "K/V projection", s: [B, kv, T, dh], ax: ["B", "kv_heads", "T", "d_head"], d: m.attn === "MLA" ? `MLA는 K/V를 ${m.kv_lora}차원 latent vector로 압축해 cache하고, 계산할 때 head별로 복원한다.` : `${m.attn}: K/V head는 ${kv}개뿐(Q ${h}개가 ${h / kv}개씩 공유). 이 tensor가 KV cache에 쌓인다.` },
      { n: "점수 QKᵀ", s: [B, h, T, T], ax: ["B", "heads", "T(query)", "T(key)"], d: "모든 token 쌍의 유사도. 길이에 대해 O(T²) — context가 길어질수록 폭발한다." },
      { n: "softmax·V", s: [B, h, T, dh], ax: ["B", "heads", "T", "d_head"], d: "확률 weight로 V를 섞는다. 공격자 token이 weight를 가져가면 정보 흐름을 장악한다." },
      { n: "W_O + 잔차", s: [B, T, d], ax: ["B", "T", "d_model"], d: "head를 이어 붙여 다시 d_model로 projection하고, residual stream에 더한다: x ← x + Attn(x)." },
      { n: moe ? "MoE FFN" : "FFN 업", s: moe ? [B, T, m.experts_active, m.ffn_expert || ff] : [B, T, ff], ax: moe ? ["B", "T", "top-k expert", "d_expert"] : ["B", "T", "d_ff"], d: moe ? `router가 ${m.experts}개 중 ${m.experts_active}개 expert를 골라 각 expert의 FFN만 실행한다.` : `d_model → ${ff}로 넓혔다가(SwiGLU) 다시 줄인다. parameter의 대부분이 여기에.` },
      { n: "FFN + 잔차", s: [B, T, d], ax: ["B", "T", "d_model"], d: `x ← x + FFN(x). 이 블록을 ${m.layers}번 반복한다.` },
      { n: "LM head", s: [B, T, v], ax: ["B", "T", "vocab≈128K"], d: "마지막 hidden state를 어휘 크기로 projection → logit. h ≪ v 라는 사실이 모델 탈취 공격의 열쇠." },
    ];
  };

  const C = W.colors();
  function cuboid(svg, dims, axes, ox, oy, col) {
    const L = (n) => 14 + 26 * Math.log10(n + 1);
    const n = dims.length;
    const w = L(dims[n - 1]), hgt = n >= 2 ? L(dims[n - 2]) : 20;
    const depth = n >= 3 ? Math.min(90, L(dims[n - 3]) * 0.6) : 0;
    const stacks = n >= 4 ? Math.min(6, dims[1]) : 1;
    for (let s = stacks - 1; s >= 0; s--) {
      const x = ox + s * 10, y = oy - s * 10;
      const dx = depth * 0.7, dy = -depth * 0.5;
      W.s("polygon", { points: `${x},${y} ${x + w},${y} ${x + w + dx},${y + dy} ${x + dx},${y + dy}`, fill: col, opacity: 0.35 + (s === 0 ? 0.3 : 0), stroke: col }, svg);
      W.s("polygon", { points: `${x + w},${y} ${x + w + dx},${y + dy} ${x + w + dx},${y + dy + hgt} ${x + w},${y + hgt}`, fill: col, opacity: 0.25, stroke: col }, svg);
      W.s("rect", { x, y, width: w, height: hgt, fill: col, opacity: s === 0 ? 0.55 : 0.2, stroke: col }, svg);
    }
    const lab = (x, y, t, anchor = "middle") => W.s("text", { x, y, "text-anchor": anchor, "font-size": 11, fill: C.pri, text: t }, svg);
    lab(ox + w / 2, oy + hgt + 16, `${axes[n - 1]} = ${dims[n - 1].toLocaleString()}`);
    if (n >= 2) lab(ox - 8, oy + hgt / 2 + 4, `${axes[n - 2]} = ${dims[n - 2].toLocaleString()}`, "end");
    if (n >= 3) lab(ox + w + depth * 0.7 + 8 + (stacks - 1) * 10, oy - depth * 0.5 - (stacks - 1) * 10, `${axes[n - 3]} = ${dims[n - 3].toLocaleString()}`, "start");
    if (n >= 4) lab(ox + w / 2, oy - depth * 0.5 - stacks * 10 - 8, `${axes[0]} = ${dims[0]}`);
  }

  function draw() {
    const S = steps(); step = Math.min(step, S.length - 1);
    strip.innerHTML = "";
    S.forEach((st, i) => { const t = W.h("button", { class: "w-tok" + (i === step ? " sel" : ""), type: "button" }, `${i + 1}. ${st.n}`); t.onclick = () => { step = i; draw(); }; strip.appendChild(t); });
    const st = S[step];
    stage.innerHTML = "";
    const svg = W.svg(stage, 720, 260, `${st.n} tensor 모양 ${st.s.join("×")}`);
    const col = step === 4 ? C.attack : step >= 7 && step <= 8 ? C.model : step === 9 ? C.paper : C.attn;
    cuboid(svg, st.s, st.ax, 260, 70, col);
    W.s("text", { x: 20, y: 30, "font-size": 15, "font-weight": 700, fill: C.pri, text: `[${st.ax.join(", ")}]` }, svg);
    W.s("text", { x: 20, y: 50, "font-size": 12, fill: C.sec, text: `= [${st.s.map((x) => x.toLocaleString()).join(", ")}]` }, svg);
    const count = st.s.reduce((a, b) => a * b, 1);
    info.innerHTML = "";
    [[count.toLocaleString(), "원소 수"], [W.fmtBytes(count * 2), "BF16 메모리 (이 tensor 하나)"], [m.name, "모델"]].forEach(([b, s]) => info.append(W.h("div", {}, W.h("b", {}, b), W.h("span", {}, s))));
    info.append(W.h("div", { style: "grid-column: 1 / -1" }, W.h("span", { style: "font-size:14px;color:var(--content)" }, st.d)));
  }
  draw();
});
