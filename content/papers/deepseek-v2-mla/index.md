---
title: "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model"
title_ko: "MLA의 탄생, KV cache를 4%로 줄이고도 똑똑하게"
nav: "MLA (DeepSeek-V2)"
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
description: "K와 V를 작은 묶음으로 압축해 저장하는 MLA를 처음 내놓은 보고서입니다. 식 번호를 따라 읽고 V3 공식 코드와 맞춰 봅니다."
terms: [kv-cache, mqa, gqa, mha, rope, qkv]
tldr: "KV cache를 나눠 쓰면 성능이 떨어집니다. MLA는 나누지 않고 압축했습니다. 같은 조건에서 cache는 4~14%로 줄었는데 점수는 대부분 더 높았습니다."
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

사진을 보관할 자리가 모자랄 때 방법은 두 가지입니다. 여러 사람이 앨범 한 권을 같이 쓰거나, 각자의 사진을 압축 파일로 저장하거나. 앨범을 같이 쓰면 찍고 싶은 사진을 포기해야 합니다. 압축 파일은 비슷한 사진이 많을수록 작아지면서도 거의 다 되살아납니다.

LLM은 이미 읽은 단어마다 Key와 Value라는 숫자 묶음을 저장해 두고 다시 씁니다. 이 저장 공간이 [KV cache](/foundations/kv-cache/)입니다. 이것을 줄이는 MQA와 GQA는 앨범을 같이 쓰는 쪽입니다. 여러 head가 K와 V 한 벌을 나눠 봅니다. 대가가 얼마나 큰지 이 보고서가 직접 재 봤습니다. parameter 수를 7B로 맞춘 모델 세 개입니다.

| 7B dense | MQA | GQA (8 group) | MHA |
|---|---|---|---|
| BBH | 33.2 | 35.6 | 37.0 |
| MMLU | 37.9 | 41.2 | 45.2 |
| C-Eval | 30.0 | 37.7 | 42.9 |
| CMMLU | 34.6 | 38.4 | 43.5 |

왼쪽의 BBH는 추론 문제, MMLU는 여러 과목의 영어 지식 문제, C-Eval과 CMMLU는 중국어 지식 문제입니다. 모두 높을수록 좋습니다. 오른쪽으로 갈수록 K와 V를 덜 나눠 씁니다.

많이 나눠 쓸수록 점수가 뚜렷하게 떨어집니다. 그래서 DeepSeek는 압축을 택했습니다. 쉬운 설명은 [MLA 기초](/foundations/mla/)에 있고, 여기서는 보고서의 식 번호를 따라갑니다.

## 줄여서 저장하고 펼쳐서 쓰기

{{< eq tex="\mathbf{c}^{KV}_t = W^{DKV}\mathbf{h}_t, \qquad \mathbf{k}^C_t = W^{UK}\mathbf{c}^{KV}_t, \qquad \mathbf{v}^C_t = W^{UV}\mathbf{c}^{KV}_t" caption="식 (9)–(11)" >}}
\mathbf{c}^{KV}_t | 저장하는 것은 이것 하나입니다. d_c = 512.
W^{DKV} | 줄이는 행렬. K와 V가 함께 씁니다.
W^{UK}, W^{UV} | 펼치는 행렬. head마다 다른 K, V가 나옵니다.
{{< /eq >}}

h는 단어 하나의 숫자 묶음이고, 여기에 줄이는 행렬을 곱해 숫자 512개짜리 c를 만듭니다. 저장하는 것은 c뿐입니다. 필요할 때 펼치는 행렬을 곱해 K와 V로 되돌립니다.

query도 비슷하게 압축하지만, 저장과는 상관없고 학습할 때 메모리를 아끼려는 목적입니다.

## RoPE와 부딪히는 문제

펼치는 행렬을 query 쪽에 미리 곱해 두면 과거의 K를 일일이 펼치지 않아도 됩니다. 저장된 단어가 10만 개라면 10만 번 펼칠 일을 질문 한 번 바꾸는 일로 줄입니다. 보고서는 이 요령을 absorb라고 부릅니다.

그런데 단어의 순서를 알려 주는 RoPE는 K를 위치마다 다른 각도로 돌립니다. 회전이 가운데 끼면 단어마다 계산이 달라져서 행렬을 미리 합칠 수 없습니다. 그래서 위치 정보만 담는 64차원짜리 작은 key를 따로 만들었습니다. 내용은 압축한 쪽에서, 순서는 작은 key에서 맡습니다.

{{< eq tex="\mathbf{o}_{t,i} = \sum_{j=1}^{t}\mathrm{Softmax}_j\!\left(\frac{\mathbf{q}^\top_{t,i}\mathbf{k}_{j,i}}{\sqrt{d_h + d^R_h}}\right)\mathbf{v}^C_{j,i}, \qquad \mathbf{k}_{t,i} = [\mathbf{k}^C_{t,i};\, \mathbf{k}^R_t]" caption="식 (16)–(18)" >}}
\mathbf{k}^C_{t,i} | 내용을 담은 key. latent에서 펼칩니다. 회전하지 않습니다.
\mathbf{k}^R_t | 위치를 담은 key. RoPE를 적용하고 모든 head가 함께 씁니다.
d_h + d^R_h | 두 key를 이어 붙인 길이.
{{< /eq >}}

이어 붙인 묶음의 내적은 두 내적의 합이라, 점수가 내용 점수와 위치 점수로 깔끔하게 나뉩니다.

## 얼마나 줄어드나

{{< widget name="kv-calculator" preset="deepseek-v3" >}}

단어 하나, layer 하나에 저장하는 숫자는 512 + 64 = 576개입니다. 같은 크기의 MHA라면 수만 개입니다.

보고서의 나머지 절반은 [MoE](/foundations/moe/) 이야기입니다. 작은 expert 160개 중 6개와 shared expert 2개를 써서 전체 236B 가운데 21B만 움직입니다.

## 줄였는데 점수가 올랐다

attention만 다르고 나머지는 같은 모델 두 쌍을 비교한 표입니다.

| | 16B MHA | 16B MLA | 250B MHA | 250B MLA |
|---|---|---|---|---|
| token당 KV cache (숫자 개수) | 110.6K | 15.6K | 860.2K | 34.6K |
| BBH | 37.9 | 39.0 | 46.6 | 50.7 |
| MMLU | 48.7 | 50.0 | 57.5 | 59.0 |
| C-Eval | 51.6 | 50.9 | 57.9 | 59.2 |
| CMMLU | 52.3 | 53.4 | 60.7 | 62.5 |

cache는 작은 모델에서 14%, 큰 모델에서 4%로 줄었는데 여덟 번 중 일곱 번 점수가 더 높습니다. 이유는 보고서에 자세히 나오지 않습니다. 압축이 중요한 정보만 남기는 역할을 했다는 풀이가 있지만, 모델 크기를 맞추면서 활성 parameter도 25.0B와 21.5B로 달라졌으니 확정된 설명으로 받아들이지는 않는 편이 좋습니다.

이전 모델 DeepSeek 67B와 비교하면 KV cache는 93.3% 줄었고, 최대 처리량은 5.76배가 됐습니다.

## 코드로 읽기

{{< codenote repo="deepseek-ai/DeepSeek-V3" path="inference/model.py" fn="MLA.forward" line="446" branch="9b4e9788e4a3a731f7567338ed15d3ec549ce03b" >}}
absorb 방식의 핵심 부분입니다. 펼치는 행렬 `wkv_b`를 key가 아니라 query에 곱하고, cache에는 압축된 `kv`를 그대로 저장합니다. 두 줄로 된 `scores`가 "내용 점수 + 위치 점수"입니다.
{{< /codenote >}}

```python
q_nope = torch.einsum("bshd,hdc->bshc", q_nope, wkv_b[:, :self.qk_nope_head_dim])
self.kv_cache[:bsz, start_pos:end_pos] = self.kv_norm(kv)
self.pe_cache[:bsz, start_pos:end_pos] = k_pe.squeeze(2)
scores = (torch.einsum("bshc,btc->bsht", q_nope, self.kv_cache[:bsz, :end_pos]) +
          torch.einsum("bshr,btr->bsht", q_pe, self.pe_cache[:bsz, :end_pos])) * self.softmax_scale
```

펼친 뒤 내적한 값과 query만 옮겨 내적한 값이 같은지 확인합니다.

```python
import numpy as np
rng = np.random.default_rng(0)
d_h, d_c, n = 16, 4, 10
W_UK = rng.normal(size=(d_h, d_c)); c = rng.normal(size=(n, d_c)); q = rng.normal(size=d_h)
naive  = (c @ W_UK.T) @ q            # 과거의 key 10개를 모두 펼친 뒤 내적
absorb = c @ (W_UK.T @ q)            # query 하나만 옮긴 뒤 내적
print(np.allclose(naive, absorb))    # True
```

## 그 뒤로

Kimi K3는 4 layer마다 한 번씩 gate를 더한 MLA를 쓰고, GLM-5.3은 MLA와 sparse attention을 함께 씁니다. Mistral Small 4와 Large 4도 MLA를 받아들였습니다. 정작 DeepSeek는 V4에서 MLA를 떠나 단어 방향으로 압축하는 [CSA와 HCA](/papers/deepseek-v4/)로 옮겨 갔습니다. 저장하기 전에 압축한다는 생각은 더 강해졌습니다.

대신 구현이 복잡합니다. 단어 하나의 크기만 줄였기 때문에 1M token이면 여전히 1M개를 저장해야 합니다.

KV cache는 사용자가 넣은 글에서 계산한 값이라, 새어 나가면 원래 prompt를 되살릴 수 있다는 연구들이 있습니다. MLA의 cache는 단어마다 숫자가 576개뿐이라 안전해 보이지만, 성능이 유지될 만큼 정보가 남아 있다는 사실을 잊으면 안 됩니다. 압축은 암호화가 아닙니다. 압축은 자리를 아끼려고 줄일 뿐이고, 되돌리는 방법을 숨기지 않습니다.
