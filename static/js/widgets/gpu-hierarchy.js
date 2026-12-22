// GPU 메모리 계층 (H100 SXM5 공식 수치) + FlashAttention 타일링 애니메이션
W.register("gpu-hierarchy", (host) => {
  W.head(host, "H100 메모리 계층과 FlashAttention 타일링", "NVIDIA 공식 사양 · 타일 애니메이션");
  const C = W.colors();
  let N = 4096, heads = 32, flash = true, tile = 0, timer = null;
  const ctl = W.controls(host);
  W.slider(ctl, { label: "sequence N", min: 9, max: 17, value: 12, fmt: (v) => fmtTokens(2 ** v), on: (v) => { N = 2 ** v; draw(); } });
  W.slider(ctl, { label: "head 수", min: 1, max: 128, value: heads, on: (v) => { heads = v; draw(); } });
  W.select(ctl, { label: "알고리즘", value: "flash", options: [{ v: "flash", t: "FlashAttention (타일)" }, { v: "naive", t: "표준 attention" }], on: (v) => { flash = v === "flash"; tile = 0; draw(); } });
  const stage = host.appendChild(W.h("div"));
  const out = host.appendChild(W.h("div", { class: "w-out" }));
  W.note(host, "수치 출처는 NVIDIA H100 데이터시트와 Hopper architecture 블로그(SXM5 기준)입니다. register 파일(SM당 64K×32비트)은 같은 블로그의 SM 구성을 따랐습니다. 표준 attention은 N×N 점수 행렬을 HBM에 쓰고 다시 읽습니다. <b>FlashAttention</b>은 Q·K·V를 SM의 SRAM에 들어가는 타일로 나눠 <b>점수 행렬을 HBM에 쓰지 않습니다</b>. 대신 온라인 softmax로 결과를 누적합니다. HBM 접근량은 표준 Θ(Nd + N²)에서 Θ(N²d²/M)로 줄어듭니다(M = SRAM 크기). 같은 GPU를 여러 사용자가 나눠 쓰면 이 온칩 메모리가 <b>LeftoverLocals</b> 같은 유출 경로가 됩니다.");

  const levels = [
    { k: "register", s: "SM당 256 KB · 132 SM", cap: 256e3 * 132, c: C.attack },
    { k: "L1 / 공유메모리 (SRAM)", s: "SM당 256 KB (L1+shared 합산)", cap: 256e3 * 132, c: C.hw },
    { k: "L2 cache", s: "50 MB", cap: 50e6, c: C.model },
    { k: "HBM3", s: "80 GB · 3.35 TB/s", cap: 80e9, c: C.attn },
    { k: "호스트 메모리", s: "PCIe Gen5 128 GB/s · NVLink 900 GB/s(GPU 간)", cap: 1e12, c: C.sec },
  ];
  function draw() {
    stage.innerHTML = "";
    const svg = W.svg(stage, 720, 330, "GPU 메모리 계층과 attention 타일링");
    // 피라미드
    levels.forEach((l, i) => {
      const w = 60 + i * 52, x = 150 - w / 2, y = 20 + i * 56;
      W.s("rect", { x, y, width: w, height: 46, rx: 6, fill: l.c, opacity: 0.2, stroke: l.c }, svg);
      W.s("text", { x: 150, y: y + 20, "text-anchor": "middle", "font-size": 11.5, "font-weight": 700, fill: C.pri, text: l.k }, svg);
      W.s("text", { x: 150, y: y + 36, "text-anchor": "middle", "font-size": 9.5, fill: C.sec, text: l.s }, svg);
    });
    W.s("text", { x: 20, y: 316, "font-size": 10.5, fill: C.sec, text: "▲ 빠르고 작다      ▼ 느리고 크다" }, svg);
    // attention 행렬 + 타일
    const ox = 330, oy = 30, S = 220, nb = 8, b = S / nb;
    W.s("text", { x: ox, y: oy - 10, "font-size": 11.5, fill: C.pri, text: `점수 행렬 S = QKᵀ  (${fmtTokens(N)} × ${fmtTokens(N)})` }, svg);
    for (let i = 0; i < nb; i++) for (let j = 0; j < nb; j++) {
      const done = flash ? i * nb + j < tile : true;
      W.s("rect", { x: ox + j * b, y: oy + i * b, width: b - 2, height: b - 2, rx: 3, fill: flash ? (done ? C.attn : C.tert) : C.attack, opacity: flash ? (done ? 0.5 : 0.35) : 0.55 }, svg);
    }
    if (flash) {
      const ti = Math.floor(tile / nb) % nb, tj = tile % nb;
      W.s("rect", { x: ox + tj * b - 2, y: oy + ti * b - 2, width: b + 2, height: b + 2, rx: 4, fill: "none", stroke: C.hw, "stroke-width": 3, style: `filter: drop-shadow(0 0 8px ${C.hw})` }, svg);
      W.s("text", { x: ox + S + 14, y: oy + 30, "font-size": 11.5, fill: C.hw, text: "▣ SRAM 타일" }, svg);
      W.s("text", { x: ox + S + 14, y: oy + 48, "font-size": 10.5, fill: C.sec, text: `Q블록 ${ti} × K블록 ${tj}` }, svg);
      W.s("text", { x: ox + S + 14, y: oy + 66, "font-size": 10.5, fill: C.sec, text: "온라인 softmax 누적" }, svg);
    } else {
      W.s("text", { x: ox + S + 14, y: oy + 30, "font-size": 11.5, fill: C.attack, text: "■ HBM에 통째로 기록" }, svg);
      W.s("text", { x: ox + S + 14, y: oy + 48, "font-size": 10.5, fill: C.sec, text: "S 쓰기 → 읽기 → P 쓰기 → 읽기" }, svg);
    }
    const sBytes = N * N * 2 * heads;
    out.innerHTML = "";
    [[W.fmtBytes(sBytes), `S 행렬 크기 (BF16, ${heads}head, batch 1)`], [flash ? "0 B" : W.fmtBytes(sBytes * 2), "HBM에 쓰는 중간 행렬 (S, P)"], [flash ? "Θ(N²d²/M)" : "Θ(Nd + N²)", "HBM 접근량 (논문의 분석)"]].forEach(([v, s], i) =>
      out.append(W.h("div", {}, W.h("b", { style: i === 1 && !flash ? `color:${C.attack}` : "" }, v), W.h("span", {}, s))));
  }
  const loop = () => { if (flash) { tile = (tile + 1) % 65; draw(); } };
  if (!matchMedia("(prefers-reduced-motion: reduce)").matches) timer = setInterval(loop, 280);
  draw();
});
