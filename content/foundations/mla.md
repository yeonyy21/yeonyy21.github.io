---
title: "MLA — KV cache를 latent vector 하나로 압축하기"
linkTitle: "MLA"
description: "DeepSeek의 Multi-head Latent Attention. low-rank 압축, matrix 흡수(absorb), decoupled RoPE를 실제 코드와 숫자로 풀어 봅니다."
weight: 33
stage: 3
icon: "🗜️"
components: [attention, kv-cache]
widgets: [kv-calculator]
models: [deepseek-v3, deepseek-r1, glm-5.3, kimi-k3]
refs:
  papers:
    - { t: "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model", who: "DeepSeek-AI", y: 2024, arxiv: "2405.04434", notepage: "/papers/deepseek-v2-mla/", note: "Section 2.1이 MLA. Table 1(KV cache 비교)과 Table 9(MHA와의 ablation)를 함께 보세요." }
    - { t: "DeepSeek-V3 Technical Report", who: "DeepSeek-AI", y: 2024, arxiv: "2412.19437", note: "같은 MLA를 671B 규모로 키운 모델." }
  code:
    - { repo: "deepseek-ai/DeepSeek-V3", ref: "9b4e9788e4a3a731f7567338ed15d3ec549ce03b", path: "inference/model.py", line: 396, fn: "MLA", what: "공식 구현. `naive`와 `absorb` 두 경로가 한 함수 안에 있습니다." }
---

**MLA(Multi-head Latent Attention)는 K와 V를 저장하지 않고, 둘을 함께 복원할 수 있는 작은 latent vector 하나만 저장합니다.** GQA가 KV head의 **개수**를 줄였다면, MLA는 KV 자체를 **압축**합니다. DeepSeek-V2에서 시작해 V3와 R1, GLM-5.3, Kimi K3가 쓰고 있습니다.

## 1. 쉬운 비유: 사진 대신 요약 카드

{{< analogy title="128명이 각자 사진을 보관할까, 요약 카드 한 장을 공유할까" >}}
회의에 128명(head)이 들어왔습니다. 발표자(token)가 지나갈 때마다

- **MHA**: 128명이 각자 사진을 찍어 보관합니다. 사진첩이 128권입니다.
- **GQA**: 16명씩 묶어 사진 한 장을 같이 봅니다. 8권이지만 자기 각도에서 찍은 사진은 없습니다.
- **MLA**: 발표자의 **요약 카드 한 장**만 보관합니다. 각자 자기만의 돋보기(projection)로 카드를 읽어 필요한 각도의 사진을 떠올립니다.

카드는 한 장뿐이지만 돋보기가 다르므로 128명의 관점은 그대로 살아 있습니다.
{{< /analogy >}}

DeepSeek-V3의 실제 숫자로 비교하면 이렇습니다. token 하나, layer 하나 기준입니다.

| 방식 | 저장하는 값의 개수 | 비율 |
|---|---|---|
| MHA (128 head, K 192 + V 128차원) | 40,960 | 71배 |
| GQA-8 (head_dim 128 가정) | 2,048 | 3.6배 |
| **MLA** (latent 512 + RoPE key 64) | **576** | 1 |

## 2. 논문의 언어로: Low-Rank Key-Value Joint Compression

{{< eq tex="\mathbf{c}_t^{KV} = W^{DKV}\mathbf{h}_t, \qquad \mathbf{k}_t^{C} = W^{UK}\mathbf{c}_t^{KV}, \qquad \mathbf{v}_t^{C} = W^{UV}\mathbf{c}_t^{KV}" caption="DeepSeek-V2 식 (9)–(11)" >}}
\mathbf{h}_t | t번째 token의 hidden state.
\mathbf{c}_t^{KV} \in \mathbb{R}^{d_c} | **저장하는 latent vector**. V2와 V3 모두 $d_c$ = 512입니다.
W^{DKV} | Down-projection. 7168차원을 512차원으로 압축합니다.
W^{UK}, W^{UV} | Up-projection. 카드를 head별 key와 value로 펼치는 "돋보기"입니다.
{{< /eq >}}

K와 V를 **따로** 압축하지 않고 하나로 합쳤기 때문에 논문은 *joint* compression이라고 부릅니다.

## 3. 첫 번째 트릭: 펼치지 않고 계산하기 (absorb)

여기서 의문이 듭니다. 매번 카드를 K, V로 펼치면 계산이 늘어나지 않을까요? 논문은 행렬 곱의 결합법칙으로 이 문제를 풉니다.

{{< eq tex="\mathbf{q}^\top \mathbf{k} = \mathbf{q}^\top (W^{UK}\mathbf{c}) = \big(W^{UK\top}\mathbf{q}\big)^\top \mathbf{c}" >}}
W^{UK}\mathbf{c} | 원래 순서. **과거의 모든 token**을 펼쳐야 합니다.
W^{UK\top}\mathbf{q} | 바꾼 순서. **지금의 query 하나만** 변환하면 됩니다.
{{< /eq >}}

카드 10만 장을 펼치는 대신 내 질문 하나를 "카드 언어"로 번역하는 것입니다. V도 같은 방식으로, 먼저 latent 공간에서 가중 평균을 낸 뒤 **마지막에 한 번만** 펼칩니다.

{{< callout type="insight" title="메모리 읽기를 계산으로 바꾼 것" >}}
공짜는 아닙니다. absorb를 하면 query와 key가 head당 192차원이 아니라 512 + 64 = 576차원에서 만나므로 곱셈은 3배로 늘어납니다. 대신 메모리에서 읽는 양이 71분의 1입니다. token을 하나씩 생성하는 decoding에서는 GPU의 병목이 계산이 아니라 **메모리 대역폭**이라서([GPU 구조](/foundations/gpu-architecture/)) 아주 유리한 거래입니다.
{{< /callout >}}

## 4. 두 번째 트릭: Decoupled RoPE

absorb에는 걸림돌이 하나 있습니다. RoPE입니다. key에 위치별 회전 $R_j$가 끼면 식이 이렇게 됩니다.

$$\mathbf{q}^\top R_{j-t}\, W^{UK}\,\mathbf{c}_j$$

회전 행렬이 q와 $W^{UK}$ **사이**에 있고 위치 j마다 다릅니다. 행렬 곱은 순서를 바꿀 수 없으니, query를 미리 한 번만 번역해 두는 트릭이 깨집니다. 논문의 표현으로는 "RoPE is incompatible with low-rank KV compression"입니다.

해결책은 **위치 담당을 따로 떼어내는 것**입니다.

{{< eq tex="\mathbf{q}_{t,i} = [\mathbf{q}_{t,i}^{C};\, \mathbf{q}_{t,i}^{R}],\quad \mathbf{k}_{t,i} = [\mathbf{k}_{t,i}^{C};\, \mathbf{k}_{t}^{R}],\quad \mathbf{k}_t^R = \mathrm{RoPE}(W^{KR}\mathbf{h}_t)" caption="DeepSeek-V2 식 (15)–(17)" >}}
\mathbf{k}^C | content 부분. latent에서 복원하며 회전이 없습니다 → absorb 가능.
\mathbf{k}_t^R \in \mathbb{R}^{64} | 위치 부분. RoPE가 걸려 있고, 아래첨자에 i가 없습니다. 즉 **모든 head가 공유**합니다.
[\,\cdot\,;\,\cdot\,] | 이어 붙이기. 내적은 content 점수 + 위치 점수로 나뉩니다.
{{< /eq >}}

그래서 최종 cache는 $(d_c + d_h^R)\,l$, 즉 layer당 512 + 64 = 576개입니다.

{{< diagram caption="MLA의 cache와 계산 경로. DeepSeek-V2 논문의 식 (9)–(19)를 바탕으로 새로 그렸습니다." >}}<svg viewBox="0 0 720 300" role="img" aria-label="MLA 구조도">
<defs><marker id="mlaA" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L8 4L0 8z" style="fill:var(--secondary)"/></marker></defs>
<g style="stroke:var(--secondary);stroke-width:1.6;fill:none" marker-end="url(#mlaA)"><path d="M120 150H168"/><path d="M120 150C140 150 140 235 168 235"/><path d="M288 150H336" /><path d="M288 235H336"/><path d="M476 150H520"/><path d="M476 235C500 235 500 172 520 166"/><path d="M580 62V118"/></g>
<rect x="24" y="126" width="96" height="48" rx="8" style="fill:var(--c-model);opacity:.2;stroke:var(--c-model)"/>
<rect x="170" y="126" width="118" height="48" rx="8" style="fill:none;stroke:var(--border);stroke-width:1.5"/><rect x="170" y="211" width="118" height="48" rx="8" style="fill:none;stroke:var(--border);stroke-width:1.5"/>
<rect x="326" y="96" width="162" height="180" rx="12" style="fill:none;stroke:var(--c-mem);stroke-width:2;stroke-dasharray:6 5"/>
<rect x="338" y="126" width="138" height="48" rx="8" style="fill:var(--c-mem);opacity:.28;stroke:var(--c-mem)"/><rect x="338" y="211" width="138" height="48" rx="8" style="fill:var(--c-paper);opacity:.28;stroke:var(--c-paper)"/>
<rect x="522" y="120" width="116" height="60" rx="8" style="fill:var(--c-attn);opacity:.2;stroke:var(--c-attn)"/><rect x="500" y="20" width="160" height="42" rx="8" style="fill:none;stroke:var(--c-attn);stroke-width:1.5"/>
<g style="fill:var(--primary);font-size:13px;font-weight:700;text-anchor:middle"><text x="72" y="147">h (7168)</text><text x="229" y="155">W^DKV</text><text x="229" y="240">W^KR + RoPE</text><text x="407" y="147">c^KV (512)</text><text x="407" y="232">k^R (64)</text><text x="580" y="147">attention</text><text x="580" y="38">q → 카드 언어로</text></g>
<g style="fill:var(--secondary);font-size:11.5px;text-anchor:middle"><text x="72" y="164">hidden state</text><text x="407" y="164">content</text><text x="407" y="249">위치 · 모든 head 공유</text><text x="580" y="165">점수 = content + 위치</text><text x="580" y="54">W^UK를 q쪽에 흡수</text><text x="407" y="116" style="fill:var(--c-mem);font-weight:700">KV cache에 저장</text></g></svg>{{< /diagram >}}

## 5. 직접 계산해 보기

<div id="kv-calc"></div>

{{< widget name="kv-calculator" preset="deepseek-v3" >}}

DeepSeek-V3는 token당 576 × 61 layer × 2 byte = **약 70 KB**입니다. 128K context면 약 9.2 GB로, 훨씬 작은 Llama 3.1 8B(17.2 GB)보다도 적습니다.

## 6. 정말 성능이 안 떨어질까

DeepSeek-V2 논문의 Table 9는 같은 모델에서 attention만 바꾼 비교입니다.

| Large MoE (약 250B) | MHA | MLA |
|---|---|---|
| KV cache per token (원소 수) | 860.2K | **34.6K** |
| BBH (3-shot) | 46.6 | **50.7** |
| MMLU (5-shot) | 57.5 | **59.0** |

25분의 1로 줄이고도 점수는 오히려 높습니다. parameter도 아낍니다. V3 크기에서 full-rank projection이면 layer당 약 5.9억 개가 필요하지만 MLA는 약 1.9억 개입니다.

## 7. 코드로 확인: naive와 absorb

{{< codenote repo="deepseek-ai/DeepSeek-V3" path="inference/model.py" fn="MLA.forward" line="446" branch="9b4e9788e4a3a731f7567338ed15d3ec549ce03b" >}}
`attn_impl` 설정에 따라 두 길로 갈라집니다. 아래는 실제 추론에서 쓰는 absorb 경로입니다. `c`가 latent 차원(512), `r`이 RoPE 차원(64)입니다.
{{< /codenote >}}

```python
q_nope = torch.einsum("bshd,hdc->bshc", q_nope, wkv_b[:, :self.qk_nope_head_dim])  # q를 latent 언어로
self.kv_cache[:bsz, start_pos:end_pos] = self.kv_norm(kv)          # 저장 ①: 512차원 latent
self.pe_cache[:bsz, start_pos:end_pos] = k_pe.squeeze(2)           # 저장 ②: 64차원 RoPE key
scores = (torch.einsum("bshc,btc->bsht", q_nope, self.kv_cache[:bsz, :end_pos]) +     # content 점수
          torch.einsum("bshr,btr->bsht", q_pe, self.pe_cache[:bsz, :end_pos])) * self.softmax_scale  # + 위치 점수
# … softmax …
x = torch.einsum("bsht,btc->bshc", scores, self.kv_cache[:bsz, :end_pos])   # latent에서 평균
x = torch.einsum("bshc,hdc->bshd", x, wkv_b[:, -self.v_head_dim:])          # 마지막에 한 번만 펼침
```

두 경로의 결과가 정말 같은지 NumPy로 확인할 수 있습니다.

```python
import numpy as np
rng = np.random.default_rng(0); T, C, H, dc, dh = 6, 32, 4, 8, 8
h = rng.normal(size=(T, C)); Wd = rng.normal(size=(C, dc))
Uk, Uv = rng.normal(size=(2, H, dh, dc)); q = rng.normal(size=(1, H, dh))
sm = lambda x: np.exp(x - x.max(-1, keepdims=True)) / np.exp(x - x.max(-1, keepdims=True)).sum(-1, keepdims=True)
c = h @ Wd                                                     # cache: (T, dc)
K = np.einsum('tc,hdc->thd', c, Uk); V = np.einsum('tc,hdc->thd', c, Uv)
naive = np.einsum('sht,thd->shd', sm(np.einsum('shd,thd->sht', q, K) / dh**.5), V)
a = sm(np.einsum('shc,tc->sht', np.einsum('shd,hdc->shc', q, Uk), c) / dh**.5)
absorb = np.einsum('hdc,shc->shd', Uv, np.einsum('sht,tc->shc', a, c))
print(np.allclose(naive, absorb), K.size + V.size, c.size)     # True 384 48
```

## 8. MLA 다음은?

MLA는 token 하나의 크기를 줄였지만 **token의 개수**는 그대로입니다. 1M context에서는 여전히 1M개를 다 봐야 합니다. 그래서 2026년 모델은 다음 단계로 갔습니다.

- **GLM-5.3**: MLA + 상위 2,048개만 고르는 sparse attention
- **Kimi K3**: 93 layer 중 24개만 MLA, 나머지 69개는 linear attention
- **DeepSeek-V4**: MLA를 버리고, **token 축을 압축**하는 CSA/HCA로 전환

## 정리: 다음에 볼 것

- token 수를 줄이는 방법: [Efficient Attention](/foundations/efficient-attention/)
- 저장된 cache가 어떻게 쓰이고 공유되나: [KV Cache](/foundations/kv-cache/)
- 논문 전체 읽기: [DeepSeek-V2 노트](/papers/deepseek-v2-mla/)
