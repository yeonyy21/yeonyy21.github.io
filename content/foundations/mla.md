---
title: "MLA, KV cache를 요약 카드 한 장으로 줄인 DeepSeek의 방법"
linkTitle: "MLA"
description: "Key와 Value를 따로 저장하지 않고 압축된 숫자 묶음 하나만 남기는 attention입니다. 왜 빨라지는지 식과 코드로 확인합니다."
terms: [attention, qkv, kv-cache, mha, gqa, rope]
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

회의에 128명이 들어와 발표를 듣습니다. 발표자가 바뀔 때마다 128명이 각자 사진을 찍어 보관하면 사진첩이 128권 생깁니다. 16명씩 묶어 사진 한 장을 같이 보면 8권으로 줄지만, 자기 각도에서 찍은 사진은 사라집니다.

DeepSeek의 MLA(Multi-head Latent Attention)는 다른 길을 갔습니다. 발표마다 요약 카드 한 장만 남기고, 각자 자기 돋보기로 카드를 읽어 필요한 모습을 떠올리게 했습니다. 카드는 한 장이지만 돋보기가 128개라 관점은 그대로 살아 있습니다.

이 글은 [Multi-head attention과 GQA](/foundations/multi-head-attention/)를 먼저 읽으면 훨씬 쉽습니다. 한 줄로 줄이면, 모델은 이미 읽은 단어마다 Key와 Value라는 숫자 묶음을 저장하는데 이 저장량이 너무 커서 줄이려고 나온 방법들입니다.

앞의 두 방식이 MHA와 GQA입니다. MHA는 128명이 각자 사진을 찍는 방식이고, GQA는 몇 명씩 묶어 한 장을 같이 보는 방식입니다. DeepSeek-V3의 숫자로 비교하면 token 하나, layer 하나에 이만큼 저장합니다.

| 방식 | 저장하는 값의 개수 | 비율 |
|---|---|---|
| MHA (128 head, K 192 + V 128차원) | 40,960 | 71배 |
| GQA-8 (head_dim 128 가정) | 2,048 | 3.6배 |
| MLA (latent 512 + RoPE key 64) | 576 | 1 |

DeepSeek-V2에서 처음 나왔고 V3와 R1, GLM-5.3, Kimi K3, Mistral Large 4도 씁니다.

## 카드를 만들고 읽는 식

{{< eq tex="\mathbf{c}_t^{KV} = W^{DKV}\mathbf{h}_t, \qquad \mathbf{k}_t^{C} = W^{UK}\mathbf{c}_t^{KV}, \qquad \mathbf{v}_t^{C} = W^{UV}\mathbf{c}_t^{KV}" caption="DeepSeek-V2 식 (9)–(11)" >}}
\mathbf{h}_t | t번째 token의 hidden state.
\mathbf{c}_t^{KV} \in \mathbb{R}^{d_c} | 저장하는 latent vector. V2와 V3 모두 $d_c$ = 512입니다.
W^{DKV} | Down-projection. 7168차원을 512차원으로 압축합니다.
W^{UK}, W^{UV} | Up-projection. 카드를 head별 key와 value로 펼치는 "돋보기"입니다.
{{< /eq >}}

첫 번째 식이 카드를 만드는 일이고, 뒤의 두 식이 카드를 읽는 일입니다. 숫자 7,168개를 512개로 줄여 저장했다가, 필요할 때 행렬을 곱해 Key와 Value로 되살립니다. 사진도 작은 파일로 압축해 두었다가 볼 때 펼칩니다. 다만 MLA에서는 무엇을 남기고 무엇을 버릴지를 모델이 학습으로 정합니다. 이렇게 압축된 숫자 묶음을 latent라고 부릅니다.

K와 V를 따로 압축하지 않고 하나로 합쳤기 때문에 논문은 joint compression이라고 부릅니다.

## 카드를 펼치지 않고 읽는 요령

매번 카드를 K와 V로 펼치면 계산이 오히려 늘지 않을까요? 논문은 곱하는 순서를 바꿔서 해결했습니다. 2 × (3 × 4)와 (2 × 3) × 4가 같듯이, 행렬도 묶는 순서를 바꿔도 결과가 같습니다.

{{< eq tex="\mathbf{q}^\top \mathbf{k} = \mathbf{q}^\top (W^{UK}\mathbf{c}) = \big(W^{UK\top}\mathbf{q}\big)^\top \mathbf{c}" >}}
W^{UK}\mathbf{c} | 원래 순서. 과거의 모든 token을 펼쳐야 합니다.
W^{UK\top}\mathbf{q} | 바꾼 순서. 지금의 query 하나만 변환하면 됩니다.
{{< /eq >}}

지나온 단어 10만 개의 카드를 모두 펼치는 대신, 지금 질문 하나를 카드에 적힌 말로 바꿔서 묻습니다. 외국어로 된 카드 10만 장을 전부 번역하느니 질문 하나를 그 외국어로 번역하는 편이 빠릅니다. V도 카드 상태로 먼저 섞은 다음 마지막에 한 번만 펼칩니다.

공짜는 아닙니다. 이렇게 하면 질문과 카드가 head당 192차원이 아니라 576차원에서 만나서 곱셈이 3배로 늘어납니다. 그래도 메모리에서 읽는 양은 71분의 1입니다. 단어를 하나씩 쓸 때 GPU는 계산할 힘이 남아도는데 메모리에서 숫자가 도착하기를 기다립니다([GPU 구조](/foundations/gpu-architecture/)). 요리사는 놀고 있고 재료 배달이 늦는 주방과 같아서, 계산이 조금 늘더라도 배달량을 줄이는 쪽이 이득입니다.

## RoPE와 부딪히는 문제

이 요령에는 걸림돌이 있습니다. Key를 단어의 위치만큼 돌려 순서를 알려 주는 [RoPE](/foundations/positional-encoding/)입니다. 회전 $R$이 끼면 식이 이렇게 됩니다.

$$\mathbf{q}^\top R_{j-t}\, W^{UK}\,\mathbf{c}_j$$

회전이 질문과 $W^{UK}$ 사이에 끼어 있고 위치마다 다릅니다. 행렬 곱은 묶는 순서는 바꿔도 되지만 앞뒤 자리를 맞바꾸면 결과가 달라집니다. 단어 10만 개의 회전이 모두 다르니 질문도 10만 번 바꿔야 합니다. 질문을 한 번만 바꿔 두는 요령이 통하지 않습니다.

그래서 위치를 맡는 작은 Key를 따로 떼어 냈습니다. 내용을 찾는 Key에는 회전을 걸지 않아 요령을 그대로 쓰고, 순서는 작은 Key가 맡습니다. 이름은 decoupled RoPE입니다.

{{< eq tex="\mathbf{q}_{t,i} = [\mathbf{q}_{t,i}^{C};\, \mathbf{q}_{t,i}^{R}],\quad \mathbf{k}_{t,i} = [\mathbf{k}_{t,i}^{C};\, \mathbf{k}_{t}^{R}],\quad \mathbf{k}_t^R = \mathrm{RoPE}(W^{KR}\mathbf{h}_t)" caption="DeepSeek-V2 식 (15)–(17)" >}}
\mathbf{k}^C | content 부분. latent에서 복원하며 회전이 없습니다 → absorb 가능.
\mathbf{k}_t^R \in \mathbb{R}^{64} | 위치 부분. RoPE가 걸려 있고, 아래첨자에 i가 없습니다. 즉 모든 head가 공유합니다.
[\,\cdot\,;\,\cdot\,] | 이어 붙이기. 내적은 content 점수 + 위치 점수로 나뉩니다.
{{< /eq >}}

결국 layer마다 카드 512개와 위치용 64개, 합쳐서 576개의 숫자를 저장합니다.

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

## 모델을 바꿔 가며 계산하기

<div id="kv-calc"></div>

{{< widget name="kv-calculator" preset="deepseek-v3" >}}

DeepSeek-V3는 token 하나에 576 × 61 layer × 2 byte, 약 70 KB를 씁니다. 글이 128K token이면 9.2 GB쯤입니다. 훨씬 작은 Llama 3.1 8B(17.2 GB)보다도 적습니다.

## 줄였는데 점수는 올랐다

DeepSeek-V2 논문의 Table 9는 다른 조건을 그대로 두고 attention만 바꿔 비교했습니다. BBH는 추론 문제를, MMLU는 여러 과목의 지식을 묻는 시험이고 점수가 높을수록 좋습니다. 괄호 안의 3-shot은 문제를 내기 전에 풀이 예시를 세 개 보여 줬다는 뜻입니다.

| Large MoE (약 250B) | MHA | MLA |
|---|---|---|
| KV cache per token (원소 수) | 860.2K | 34.6K |
| BBH (3-shot) | 46.6 | 50.7 |
| MMLU (5-shot) | 57.5 | 59.0 |

25분의 1로 줄이고도 점수가 올랐습니다. parameter도 아낍니다. V3 크기에서 압축하지 않은 행렬을 쓰면 layer마다 5.9억 개가 필요하지만 MLA는 1.9억 개면 됩니다.

## 공식 코드의 두 갈래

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

펼쳐서 계산한 값과 펼치지 않고 계산한 값이 같은지 NumPy로 확인해 보세요.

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

## 그다음에 나온 것

MLA는 단어 하나의 기억을 줄였지만 단어의 수는 그대로입니다. 글이 1M token이면 카드 100만 장을 다 봐야 합니다. GLM-5.3과 Mistral Large 4는 여기에 중요한 2,048장만 고르는 sparse attention을 더했습니다. Kimi K3는 93 layer 가운데 24개에만 MLA를 쓰고 나머지는 읽은 내용을 요약해 들고 가는 linear attention으로 채웠습니다. DeepSeek-V4는 MLA를 떠나 여러 단어의 카드를 하나로 합치는 방식으로 옮겨 갔습니다.

단어의 수를 줄이는 방법은 [Efficient Attention](/foundations/efficient-attention/)에서, 논문 전체는 [DeepSeek-V2 노트](/papers/deepseek-v2-mla/)에서 이어집니다.
