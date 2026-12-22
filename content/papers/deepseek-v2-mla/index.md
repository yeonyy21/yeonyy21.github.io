---
title: "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model"
title_ko: "MLA의 탄생 — KV cache를 4%로 줄이고도 더 똑똑하게"
date: 2026-12-22
kind: theory
field: "Attention · Architecture"
arxiv: "2405.04434"
authors: "DeepSeek-AI"
venue: "arXiv 2024 (기술 보고서)"
year: 2024
status: done
difficulty: 4
targets: [attention, kv-cache, moe-router]
keywords: ["Multi-head Latent Attention", "low-rank compression", "decoupled RoPE", "DeepSeekMoE", "KV cache"]
contribution: "K와 V를 하나의 작은 latent vector로 압축해 저장하는 MLA를 제안했습니다. 이전 방법들과 달리 KV cache를 크게 줄이면서도 성능이 떨어지지 않았습니다."
models: [deepseek-v3, deepseek-r1, kimi-k3, glm-5.3]
foundations: [mla, multi-head-attention, kv-cache, moe]
concepts: [mla, gqa, mqa, kv-cache, rope, moe, svd]
description: "DeepSeek-V2 보고서의 Section 2.1을 식 (9)–(19) 순서로 읽고, V3 공식 코드에서 absorb가 실제로 어떻게 쓰이는지 확인합니다."
tldr: "GQA와 MQA는 KV cache를 줄이는 대신 성능을 잃었습니다. MLA는 K, V를 **작은 latent vector로 압축해 저장**하고 필요할 때 펼칩니다. 같은 조건의 비교에서 cache는 MHA의 **4~14%** 인데 점수는 오히려 대부분 더 높았습니다."
links:
  - { name: "V3 추론 코드", url: "https://github.com/deepseek-ai/DeepSeek-V3" }
code:
  repo: "deepseek-ai/DeepSeek-V3"
  license: "MIT"
  branch: "9b4e9788e4a3a731f7567338ed15d3ec549ce03b"
  files:
    - { path: "inference/model.py", fn: "MLA", line: 396, what: "V2에서 제안한 MLA의 공식 구현 (V3 저장소)." }
    - { path: "inference/model.py", fn: "MLA.forward", line: 446, what: "`naive`와 absorb 두 방식이 나란히 있어 비교하기 좋습니다." }
  reimpl: true
tags: [attention, mla, kv-cache, deepseek]
---

{{< pass >}}

## 세 줄 요약
{{< tldr >}}
1. **문제**: KV cache가 추론의 병목이다. GQA와 MQA로 줄이면 성능이 떨어진다.
2. **방법**: K와 V를 합쳐 d_c차원 latent로 압축해 저장한다(**MLA**). 압축과 충돌하는 RoPE는 작은 key에 따로 담는다(**decoupled RoPE**).
3. **결과**: 이전 모델인 DeepSeek 67B와 비교해 KV cache **93.3%** 감소, 최대 처리량 5.76배, 학습 비용 42.5% 절약.
{{< /tldr >}}

## 이 논문 이전에는

[KV cache](/foundations/kv-cache/)를 줄이는 방법은 **나눠 쓰기**였습니다. MQA는 모든 head가 K, V 한 벌을, GQA는 몇 명씩 한 벌을 함께 씁니다. 대가가 있습니다. 이 보고서의 Appendix D.1이 직접 재 보았습니다. parameter 수를 7B로 맞춘 dense 모델 세 개입니다.

| 7B dense | MQA | GQA (8 group) | MHA |
|---|---|---|---|
| BBH | 33.2 | 35.6 | **37.0** |
| MMLU | 37.9 | 41.2 | **45.2** |
| C-Eval | 30.0 | 37.7 | **42.9** |
| CMMLU | 34.6 | 38.4 | **43.5** |

많이 나눠 쓸수록 성능이 뚜렷하게 떨어집니다. 저자들의 질문은 "덜 잃으면서 줄일 수 없을까?"였고, 답은 "**나누지 말고 압축하자**"였습니다.

## 핵심 아이디어

{{< analogy title="사진 앨범을 공유하기 vs 압축 파일로 보관하기" >}}
- **GQA** = 여러 사람이 앨범 한 권을 함께 씁니다. 각자 찍고 싶은 사진을 포기해야 합니다.
- **MLA** = 각자의 사진을 모두 **압축 파일 하나**로 저장합니다. 볼 때는 자기만의 방식으로 풀어 봅니다.

사진 사이에 겹치는 내용이 많다면, 압축 파일은 아주 작아도 거의 다 복원됩니다.
{{< /analogy >}}

## 방법 — 논문 따라 읽기

쉬운 설명은 [MLA 기초](/foundations/mla/)에 있습니다. 여기서는 보고서의 식 번호를 따라갑니다.

### Section 2.1.2 — 압축하고 펼치기

{{< eq tex="\mathbf{c}^{KV}_t = W^{DKV}\mathbf{h}_t, \qquad \mathbf{k}^C_t = W^{UK}\mathbf{c}^{KV}_t, \qquad \mathbf{v}^C_t = W^{UV}\mathbf{c}^{KV}_t" caption="식 (9)–(11)" >}}
\mathbf{c}^{KV}_t | 저장하는 것은 **이것 하나**입니다. d_c = 512.
W^{DKV} | 줄이는 행렬. K와 V가 함께 씁니다.
W^{UK}, W^{UV} | 펼치는 행렬. head마다 다른 K, V가 나옵니다.
{{< /eq >}}

query도 비슷하게 압축하지만, 이것은 저장과 관계없이 학습할 때의 메모리를 아끼기 위한 것입니다.

### Section 2.1.3 — RoPE와의 충돌

펼치는 행렬을 query 쪽에 미리 곱해 두면(absorb) 추론할 때 K를 펼칠 필요가 없습니다. 그런데 RoPE는 K를 **위치마다 다른 각도로 회전**시킵니다. 회전이 가운데에 끼면 행렬을 미리 합칠 수 없습니다.

해결책은 위치 정보를 **작은 전용 key**(64차원)로 떼어 내는 것입니다.

{{< eq tex="\mathbf{o}_{t,i} = \sum_{j=1}^{t}\mathrm{Softmax}_j\!\left(\frac{\mathbf{q}^\top_{t,i}\mathbf{k}_{j,i}}{\sqrt{d_h + d^R_h}}\right)\mathbf{v}^C_{j,i}, \qquad \mathbf{k}_{t,i} = [\mathbf{k}^C_{t,i};\, \mathbf{k}^R_t]" caption="식 (16)–(18)" >}}
\mathbf{k}^C_{t,i} | 내용을 담은 key. latent에서 펼칩니다. 회전하지 않습니다.
\mathbf{k}^R_t | 위치를 담은 key. RoPE를 적용하고 모든 head가 **함께** 씁니다.
d_h + d^R_h | 두 key를 이어 붙인 길이.
{{< /eq >}}

이어 붙인 vector의 내적은 두 내적의 합입니다. 즉 점수 = **내용 점수 + 위치 점수**가 됩니다.

### Section 2.1.4 — 얼마나 줄어드나

{{< widget name="kv-calculator" preset="deepseek-v3" >}}

token 하나, layer 하나에 저장하는 숫자는 d_c + d_h^R = 512 + 64 = **576개**입니다. 같은 크기의 MHA라면 head 수 × head 크기 × 2로 수만 개입니다.

### Section 2.2 — DeepSeekMoE

이 보고서의 나머지 절반은 [MoE](/foundations/moe/)입니다. 160개의 작은 expert 중 6개와 shared expert 2개를 씁니다. 전체 236B 중 21B만 활성화됩니다. "작은 expert를 많이"라는 방향은 V3와 V4까지 이어집니다.

## 실험 결과

가장 중요한 표는 Appendix D.2의 Table 9입니다. attention만 다르고 나머지는 같은 모델 두 쌍입니다.

| | 16B MHA | 16B **MLA** | 250B MHA | 250B **MLA** |
|---|---|---|---|---|
| token당 KV cache (숫자 개수) | 110.6K | **15.6K** | 860.2K | **34.6K** |
| BBH | 37.9 | **39.0** | 46.6 | **50.7** |
| MMLU | 48.7 | **50.0** | 57.5 | **59.0** |
| C-Eval | **51.6** | 50.9 | 57.9 | **59.2** |
| CMMLU | 52.3 | **53.4** | 60.7 | **62.5** |

cache는 **14%** (작은 모델), **4%** (큰 모델)로 줄었는데 점수는 여덟 번 중 일곱 번 더 높습니다. 줄이면 잃는다는 상식을 뒤집은 결과입니다.

{{< callout type="insight" title="왜 더 좋아졌을까" >}}
보고서는 이유를 자세히 설명하지 않습니다. 가능한 해석 하나는 압축이 **중요한 정보만 남기는** 역할을 한다는 것입니다. 다만 모델 크기를 맞추는 과정에서 다른 조건도 조금 달라지므로(활성 parameter 25.0B 대 21.5B), 확정된 설명으로 받아들이지는 않는 편이 좋습니다.
{{< /callout >}}

## 코드로 읽기

{{< codenote repo="deepseek-ai/DeepSeek-V3" path="inference/model.py" fn="MLA.forward" line="446" branch="9b4e9788e4a3a731f7567338ed15d3ec549ce03b" >}}
absorb 방식의 핵심 부분입니다. 펼치는 행렬 `wkv_b`를 key가 아니라 **query에** 곱하고, cache에는 압축된 `kv`를 그대로 저장합니다. 두 줄로 된 `scores`가 "내용 점수 + 위치 점수"입니다.
{{< /codenote >}}

```python
q_nope = torch.einsum("bshd,hdc->bshc", q_nope, wkv_b[:, :self.qk_nope_head_dim])
self.kv_cache[:bsz, start_pos:end_pos] = self.kv_norm(kv)
self.pe_cache[:bsz, start_pos:end_pos] = k_pe.squeeze(2)
scores = (torch.einsum("bshc,btc->bsht", q_nope, self.kv_cache[:bsz, :end_pos]) +
          torch.einsum("bshr,btr->bsht", q_pe, self.pe_cache[:bsz, :end_pos])) * self.softmax_scale
```

두 방식의 결과가 정말 같은지 확인해 보겠습니다.

```python
import numpy as np
rng = np.random.default_rng(0)
d_h, d_c, n = 16, 4, 10
W_UK = rng.normal(size=(d_h, d_c)); c = rng.normal(size=(n, d_c)); q = rng.normal(size=d_h)
naive  = (c @ W_UK.T) @ q            # 과거의 key 10개를 모두 펼친 뒤 내적
absorb = c @ (W_UK.T @ q)            # query 하나만 옮긴 뒤 내적
print(np.allclose(naive, absorb))    # True
```

## 한계와 이후 연구

- **구현이 복잡합니다.** absorb, decoupled RoPE, 별도의 position cache까지 필요해서 GQA보다 최적화된 kernel을 만들기 어렵습니다.
- **길이에 비례하는 것은 그대로입니다.** token당 크기를 줄였을 뿐, 1M token이면 여전히 1M개를 저장합니다. V3.2는 [sparse attention](/foundations/efficient-attention/)을 더했고, V4는 token 방향으로도 압축하는 [CSA·HCA](/papers/deepseek-v4/)로 넘어갔습니다.

## 2026년 모델에서의 흔적

- **Kimi K3**: 4 layer마다 한 번 나오는 full attention이 gate를 더한 MLA입니다. latent는 512차원입니다.
- **GLM-5.3**: MLA와 sparse attention을 함께 씁니다.
- **DeepSeek-V4**: MLA를 떠났지만 "저장하기 전에 압축한다"는 생각은 더 강해졌습니다.

모델별 KV cache는 [모델 도감](/models/)에서 비교할 수 있습니다.

## 남은 질문

{{< callout type="question" title="압축된 cache는 더 안전할까" >}}
KV cache가 유출되면 원래 prompt를 복원할 수 있다는 연구들이 있습니다. MLA의 cache는 576개의 숫자뿐이라 정보가 적습니다. 복원이 더 어려울까요, 아니면 "성능이 유지될 만큼 정보가 남아 있다"는 사실이 곧 복원도 가능하다는 뜻일까요?
{{< /callout >}}
