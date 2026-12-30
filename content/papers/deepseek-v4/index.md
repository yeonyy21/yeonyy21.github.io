---
title: "DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence"
title_ko: "DeepSeek-V4 해부, 100만 token을 싸게 읽는 설계"
nav: "DeepSeek-V4"
group: model
date: 2026-12-22
kind: theory
field: "Attention · Architecture"
arxiv: "2606.19348"
authors: "DeepSeek-AI"
venue: "arXiv 2026 (기술 보고서)"
year: 2026
status: done
difficulty: 5
targets: [attention, kv-cache, residual, moe-router, pretraining]
keywords: ["Compressed Sparse Attention", "Heavily Compressed Attention", "mHC", "Muon", "on-policy distillation"]
contribution: "KV를 token 방향으로 압축하는 CSA와 HCA를 번갈아 쌓아 1M context의 비용을 크게 낮추고, mHC와 Muon으로 조 단위 모델을 안정적으로 학습했습니다."
models: [deepseek-v4-pro, deepseek-v3]
foundations: [efficient-attention, residual-norm, optimization, moe, training-pipeline]
concepts: [attention, kv-cache, moe, residual, mtp, quantization]
description: "DeepSeek-V4 보고서에서 달라진 네 가지를 봅니다. 단어를 묶어 압축하는 attention, 네 갈래 residual, Muon, 전문가를 합치는 학습을 예와 코드로 풉니다."
terms: [kv-cache, mla, sparse-attention, residual, moe, muon]
tldr: "단어를 4개씩, 128개씩 압축하는 두 가지 attention을 번갈아 쌓았습니다. 1M context에서 V3.2의 계산 27%, KV cache 10%만 씁니다."
links:
  - { name: "모델 weight", url: "https://huggingface.co/collections/deepseek-ai/deepseek-v4" }
code:
  repo: "huggingface/transformers"
  license: "Apache-2.0"
  branch: "d21dedb0b9e270a24da1f0df4cc169510b54dd8d"
  files:
    - { path: "src/transformers/models/deepseek_v4/modeling_deepseek_v4.py", fn: "compress_kv", line: 342, what: "여러 token의 KV를 softmax weight로 합쳐 하나로 만드는 함수." }
    - { path: "src/transformers/models/deepseek_v4/modeling_deepseek_v4.py", fn: "DeepseekV4Indexer", line: 383, what: "압축된 entry 중 볼 것을 고르는 lightning indexer." }
    - { path: "src/transformers/models/deepseek_v4/modeling_deepseek_v4.py", fn: "DeepseekV4HyperConnection", line: 690, what: "mHC. docstring의 그림만 봐도 이해가 됩니다." }
    - { path: "src/transformers/models/deepseek_v4/modeling_deepseek_v4.py", fn: "DeepseekV4HashRouter", line: 894, what: "token id로 expert를 정하는 처음 3 layer의 router." }
  reimpl: true
tags: [architecture, long-context, sparse-attention, deepseek]
---

1,000쪽짜리 책에서 답을 찾는다고 합시다. 네 줄마다 요약 메모를 붙여 두고 관련 있어 보이는 메모만 골라 자세히 보면 정밀합니다. 한 장을 한 문장으로 줄인 목차 전체를 훑으면 거칠지만 빠뜨리는 곳이 없습니다. 지금 펼친 쪽은 원문 그대로 읽으면 됩니다. DeepSeek-V4는 이 셋을 번갈아 씁니다.

DeepSeek의 attention은 버전마다 문제를 하나씩 풀어 왔습니다.

| 버전 | 질문 | 답 |
|---|---|---|
| V2, V3 | token 하나의 KV를 얼마나 작게? | [MLA](/papers/deepseek-v2-mla/): vector를 압축 |
| V3.2 | 모든 token을 다 봐야 하나? | DSA: 중요한 것만 고르기 |
| V4 | token마다 하나씩 저장해야 하나? | CSA, HCA: 여러 token을 하나로 합치기 |

표의 token은 모델이 글을 읽는 단위로 단어 조각이라고 생각하면 되고, KV는 이미 읽은 token마다 저장해 두는 숫자 묶음입니다. V2는 묶음 하나의 크기를, V3.2는 볼 묶음의 수를, V4는 저장할 묶음의 수를 줄였습니다.

agent와 긴 추론이 늘면서 context는 100만 token으로 가고 있습니다. V4-Pro는 전체 1.6T, 활성 49B짜리 모델인데 1M context에서 V3.2와 비교해 계산은 27%, KV cache는 10%만 씁니다.

## 묶어서 줄이는 CSA와 HCA

1M token에서 실제로 몇 개를 보는지 세어 봤습니다. V4-Pro 기준이고, 최근 단어를 보는 창은 뺐습니다.

| | 압축 후 저장 | 실제로 보는 것 |
|---|---|---|
| 일반 attention | 1,048,576 | 1,048,576 |
| CSA (4개씩) | 262,144 | 그중 1,024 |
| HCA (128개씩) | 8,192 | 전부 |

{{< widget name="sparse-attention" mode="csa" >}}

먼저 이웃한 단어의 KV를 합칩니다. 그냥 평균 내지 않고 모델이 정한 비율로 섞습니다. "나는 어제 부산에 갔다"라면 "부산"의 비중을 크게 두는 식입니다. CSA(Compressed Sparse Attention)는 4개를 하나로 줄이면서 앞의 4개까지 겹쳐서 봅니다. 묶음의 경계에서 문장이 잘리는 문제를 덜어 줍니다.

CSA는 여기서 한 번 더 고릅니다. 압축한 묶음도 26만 개나 되기 때문입니다. indexer라는 작은 전용 점수판이 어떤 묶음을 볼지 정하고, 점수가 높은 1,024개만 자세히 봅니다. 아래 식은 이 점수를 매기는 계산입니다. 지금 단어의 질문과 묶음의 이름표를 곱하고, 음수는 0으로 바꾼 다음, 비중을 곱해 더합니다.

{{< eq tex="I_{t,s} = \sum_{h=1}^{n_h^I} w_{t,h}\,\mathrm{ReLU}\big((\mathbf{q}^I_{t,h})^\top \mathbf{K}^{I\text{Comp}}_s\big)" caption="Lightning indexer의 점수 (표기는 단순화)" >}}
\mathbf{q}^I_{t,h} | 지금 token의 indexer query. V4는 64개의 head를 씁니다.
\mathbf{K}^{I\text{Comp}}_s | s번째 압축 entry의 key.
w_{t,h} | head마다 다른 비중.
{{< /eq >}}

마지막으로 고른 묶음과 최근 128 token의 원본을 함께 봅니다. 볼 것이 없을 때는 아무것도 보지 않는 선택지도 둡니다.

## 네 갈래로 늘린 residual

residual은 layer가 계산한 결과를 원래 값에 더해 다음 층으로 넘기는 길입니다. 보통은 길이 하나입니다. Hyper-Connections는 네 갈래로 늘리고 서로 섞습니다. 표현력은 늘지만 섞는 행렬이 조금만 커도 61 layer를 지나며 숫자가 폭발합니다. 1.2를 61번 곱하면 6만이 넘습니다. mHC는 섞는 행렬의 행과 열을 각각 더하면 1이 되게 묶어 뒀습니다.

{{< eq tex="\mathbf{X}_{l+1} = \mathbf{B}_l\mathbf{X}_l + \mathbf{C}_l\,\mathcal{F}_l(\mathbf{A}_l\mathbf{X}_l)" >}}
\mathbf{A}_l | 4갈래를 하나로 모아 layer에 넣는 비율.
\mathcal{F}_l | attention이나 FFN.
\mathbf{C}_l | 결과를 4갈래로 다시 나눠 주는 비율.
\mathbf{B}_l | 갈래끼리 섞는 행렬. doubly stochastic(행과 열의 합이 모두 1)입니다.
{{< /eq >}}

물통 네 개의 물을 서로 옮겨 담는 것과 같습니다. 아무리 섞어도 전체 물의 양은 그대로입니다. 묶어 두지 않으면 얼마나 위험한지 계산해 보겠습니다.

```python
import numpy as np
free = np.array([[1.1, .1], [.1, 1.1]])      # 행의 합이 1.2
ds   = np.array([[.9, .1], [.1, .9]])        # doubly stochastic
x = np.array([1., 1.])
for M in (free, ds):
    print((np.linalg.matrix_power(M, 61) @ x)[0])     # 61 layer 뒤: 67617.0, 1.0
```

이런 행렬을 만드는 계산은 [Residual과 normalization](/foundations/residual-norm/)에 있습니다.

## 학습이 터지지 않게

모델은 틀린 만큼 숫자를 고치며 배우는데, 얼마나 고칠지 정하는 방법을 optimizer라고 합니다. 대부분의 weight를 널리 쓰이던 AdamW 대신 [Muon](/foundations/optimization/)으로 학습합니다. embedding이나 normalization처럼 행렬로 보기 어려운 부분만 AdamW를 씁니다.

조 단위 MoE를 학습하면 틀린 정도(loss)가 갑자기 튀는데, 원인은 단어를 어느 expert에게 보낼지 정하는 router였습니다. 이상한 값이 router를 흔들고 흔들린 router가 더 이상한 값을 만듭니다. V4는 expert를 고르는 일을 조금 전의 모델에게 미리 맡겨 둡니다. 화난 상태에서 바로 답장하지 않고 어제 정해 둔 규칙을 따르는 것과 비슷합니다. 시간이 약 20% 더 들어서 loss가 튈 때만 켭니다. 저자들도 왜 통하는지는 모른다고 적었습니다.

post-training에서는 분야별 전문가 열 명 남짓을 따로 키운 다음 학생 하나에 합칩니다. [학습 과정](/foundations/training-pipeline/)에 설명이 있습니다.

## 결과

base 모델끼리 비교한 표의 일부입니다. base 모델은 대화하는 법을 가르치기 전의 모델입니다. AGIEval과 MMLU는 여러 과목의 시험 문제이고, MMLU-Pro는 보기를 늘려 더 어렵게 만든 시험입니다.

| | V3.2 | V4-Flash | V4-Pro |
|---|---|---|---|
| 전체 / 활성 parameter | 671B / 37B | 284B / 13B | 1.6T / 49B |
| AGIEval | 80.1 | 82.6 | 83.1 |
| MMLU | 87.8 | 88.7 | 90.1 |
| MMLU-Pro | 65.5 | 68.3 | 73.5 |

가운데 열을 보세요. 활성 parameter가 3분의 1인 Flash가 V3.2를 모두 앞섭니다. 흔한 구성(BF16, GQA)과 비교하면 1M context의 KV cache가 약 2%로 줄었습니다.

## 코드로 읽기

{{< codenote repo="huggingface/transformers" path="src/transformers/models/deepseek_v4/modeling_deepseek_v4.py" fn="DeepseekV4HyperConnection" line="690" branch="d21dedb0b9e270a24da1f0df4cc169510b54dd8d" >}}
Sinkhorn-Knopp 전체가 다섯 줄입니다. `dim=-1`로 나누면 행의 합이, `dim=-2`로 나누면 열의 합이 1이 됩니다. 한쪽을 맞추면 다른 쪽이 조금 어긋나지만, 반복하면 둘 다 맞아 갑니다.
{{< /codenote >}}

```python
comb = torch.softmax(comb_w * comb_scale + comb_b, dim=-1) + self.hc_eps

comb = comb / (comb.sum(dim=-2, keepdim=True) + self.hc_eps)
for _ in range(self.hc_sinkhorn_iters - 1):
    comb = comb / (comb.sum(dim=-1, keepdim=True) + self.hc_eps)
    comb = comb / (comb.sum(dim=-2, keepdim=True) + self.hc_eps)
```

{{< codenote repo="huggingface/transformers" path="src/transformers/models/deepseek_v4/modeling_deepseek_v4.py" fn="DeepseekV4HashRouter" line="894" branch="d21dedb0b9e270a24da1f0df4cc169510b54dd8d" >}}
expert를 표에서 찾아 정합니다(`tid2eid`: token id → expert id). 고르는 일은 고정이지만, 섞는 비율은 여전히 학습합니다.
{{< /codenote >}}

```python
indices = self.tid2eid[input_ids.reshape(-1)].long()
weights = scores.gather(1, indices)
```

## 어디를 노릴 수 있을까

앞쪽 layer는 단어 번호만 보고 expert를 정하고, 그 표는 공개돼 있습니다. 어떤 단어가 어느 expert로 가는지 누구나 미리 압니다. 특정 expert에 몰리는 단어만 골라 긴 prompt를 만들면 서비스가 느려지는지, 자기 환경에서 실험해 볼 만합니다.

CSA에서 indexer가 고르지 않은 묶음은 보이지 않습니다. 안전 규칙이 긴 문서에 밀려 뽑히지 않거나, 점수를 높게 받도록 만든 문장이 중요한 내용을 밀어내는 상황도 따져 봐야 합니다.

같은 문제를 다른 회사들은 다르게 풀었습니다. Qwen4와 Kimi K3, Mistral 5는 대부분의 layer를 [linear attention](/foundations/linear-attention/)으로 바꿨고 MiniMax-M3는 묶음 단위로 골라 봅니다. [Sparse attention](/foundations/efficient-attention/)에서 나란히 비교합니다. 저자들은 구조가 복잡해졌다고 인정하면서 꼭 필요한 것만 남기는 일을 다음 과제로 꼽았습니다.
