---
title: "DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence"
title_ko: "DeepSeek-V4 — 백만 token을 일상으로 만드는 설계"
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
description: "DeepSeek-V4 기술 보고서의 네 가지 변화, CSA·HCA, mHC, Muon, On-Policy Distillation을 쉬운 예와 transformers 코드로 풀어 읽습니다."
tldr: "V3의 뼈대에서 네 가지를 바꿨습니다. attention은 token을 **4개씩, 128개씩 압축**하는 두 종류를 번갈아 쓰고, residual은 **mHC**로, optimizer는 **Muon**으로, post-training은 전문가를 합치는 **OPD**로. 1M context에서 V3.2 대비 계산 27%, KV cache 10%만 씁니다."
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

{{< pass >}}

## 세 줄 요약
{{< tldr >}}
1. **문제**: agent와 긴 추론이 늘면서 context는 백만 token으로 가는데, attention 비용은 길이의 제곱으로 늘어난다.
2. **방법**: KV를 압축한 뒤 골라 보는 **CSA**와, 훨씬 강하게 압축해 전부 보는 **HCA**를 번갈아 쌓는다. 여기에 mHC, Muon, FP4 학습을 더한다.
3. **결과**: V4-Pro(1.6T, 활성 49B)는 1M context에서 V3.2 대비 **FLOPs 27%, KV cache 10%** 만 사용한다.
{{< /tldr >}}

## 이 논문 이전에는

DeepSeek의 attention은 버전마다 한 가지 질문에 답해 왔습니다.

| 버전 | 질문 | 답 |
|---|---|---|
| V2, V3 | token 하나의 KV를 얼마나 작게? | [MLA](/papers/deepseek-v2-mla/): vector를 압축 |
| V3.2 | 모든 token을 다 봐야 하나? | DSA: 중요한 것만 고르기 |
| **V4** | token마다 하나씩 저장해야 하나? | **CSA, HCA**: 여러 token을 하나로 합치기 |

## 핵심 아이디어

{{< analogy title="두꺼운 책을 읽는 두 가지 방법" >}}
1,000쪽짜리 책에서 답을 찾습니다.

- **CSA** = 네 줄마다 요약 메모를 붙여 두고, **관련 있어 보이는 메모만 골라** 자세히 봅니다. 정밀합니다.
- **HCA** = 한 장을 한 문장으로 줄인 **목차 전체를 훑습니다**. 거칠지만 빠뜨리는 곳이 없습니다.
- **Sliding window** = 지금 펼친 쪽은 원문 그대로 읽습니다.

셋을 번갈아 쓰면 책이 아무리 두꺼워도 길을 잃지 않습니다.
{{< /analogy >}}

1M token에서 실제로 보는 개수를 세어 보면 이렇습니다(V4-Pro 기준, 최근 token을 보는 window는 제외).

| | 압축 후 저장 | 실제로 보는 것 |
|---|---|---|
| 일반 attention | 1,048,576 | 1,048,576 |
| CSA (4개씩) | 262,144 | 그중 **1,024** |
| HCA (128개씩) | **8,192** | 전부 |

{{< widget name="sparse-attention" mode="csa" >}}

## 방법 — 논문 따라 읽기

### Section 2.3 — CSA와 HCA

**① 압축.** 이웃한 token의 KV를 평균 내는 것이 아니라, 모델이 정한 비율로 섞습니다. CSA는 4개를 하나로 줄이지만 앞의 4개까지 겹쳐서 봅니다. 경계에서 문장이 잘리는 문제를 줄이기 위해서입니다.

**② 고르기 (CSA만).** 작은 전용 점수판이 어떤 entry를 볼지 정합니다.

{{< eq tex="I_{t,s} = \sum_{h=1}^{n_h^I} w_{t,h}\,\mathrm{ReLU}\big((\mathbf{q}^I_{t,h})^\top \mathbf{K}^{I\text{Comp}}_s\big)" caption="Lightning indexer의 점수 (표기는 단순화)" >}}
\mathbf{q}^I_{t,h} | 지금 token의 indexer query. V4는 64개의 head를 씁니다.
\mathbf{K}^{I\text{Comp}}_s | s번째 압축 entry의 key.
w_{t,h} | head마다 다른 비중.
{{< /eq >}}

**③ 보기.** 고른 entry와 최근 128 token의 원본을 함께 봅니다.

나머지 세부도 흥미롭습니다. Q와 KV에 RMSNorm을 적용해 점수가 폭발하지 않게 하고, 모든 head가 KV를 함께 쓰며(MQA), softmax의 합이 꼭 1일 필요가 없도록 "아무것도 안 보기" 선택지(sink logit)를 줍니다.

### Section 2.2 — mHC: 여러 갈래의 residual

보통 residual은 길이 하나입니다. **Hyper-Connections**는 이것을 4갈래로 늘리고 갈래끼리 섞습니다. 표현력은 늘지만 섞는 행렬이 조금만 커도 61 layer를 지나며 폭발합니다. **mHC**는 섞는 행렬의 모든 행과 열의 합이 1이 되도록 강제합니다.

{{< eq tex="\mathbf{X}_{l+1} = \mathbf{B}_l\mathbf{X}_l + \mathbf{C}_l\,\mathcal{F}_l(\mathbf{A}_l\mathbf{X}_l)" >}}
\mathbf{A}_l | 4갈래를 하나로 모아 layer에 넣는 비율.
\mathcal{F}_l | attention이나 FFN.
\mathbf{C}_l | 결과를 4갈래로 다시 나눠 주는 비율.
\mathbf{B}_l | 갈래끼리 섞는 행렬. **doubly stochastic**(행과 열의 합이 모두 1)입니다.
{{< /eq >}}

물통 네 개의 물을 서로 옮겨 담는 것과 같습니다. 아무리 섞어도 **전체 물의 양은 그대로**입니다. 행렬을 이렇게 만드는 방법이 Sinkhorn-Knopp인데, 행을 나누고 열을 나누기를 20번 반복합니다. 자세한 계산은 [Residual · Norm](/foundations/residual-norm/)에 있습니다.

### Section 2.4 — Muon

대부분의 weight를 AdamW 대신 [Muon](/foundations/optimization/)으로 학습합니다. embedding, 출력 head, normalization처럼 행렬로 보기 어려운 부분만 AdamW를 씁니다.

### Section 4.2.3 — 학습이 터질 때

조 단위 MoE를 학습하면 loss가 갑자기 튑니다. 원인은 router였습니다. 이상한 값이 router를 흔들고, 흔들린 router가 더 이상한 값을 만드는 악순환입니다.

**Anticipatory Routing**은 routing 결정을 **조금 전의 모델**로 미리 해 둡니다. 화난 상태에서 바로 답장하지 않고 어제의 내가 써 둔 규칙을 따르는 것과 비슷합니다. 이 방법은 약 20%의 시간이 더 들기 때문에, loss가 튈 때만 자동으로 켰다가 끕니다.

### Section 5 — 전문가를 키워 하나로 합치기

분야별 전문가를 SFT와 GRPO로 따로 키운 뒤, 10개가 넘는 선생님이 학생 하나를 가르치는 **On-Policy Distillation**으로 합칩니다. [학습 Pipeline](/foundations/training-pipeline/)에서 식 (29)를 설명했습니다.

## 실험 결과

Table 1에서 base 모델끼리 비교한 일부입니다.

| | V3.2 | V4-Flash | V4-Pro |
|---|---|---|---|
| 전체 / 활성 parameter | 671B / 37B | 284B / **13B** | 1.6T / 49B |
| AGIEval | 80.1 | 82.6 | **83.1** |
| MMLU | 87.8 | 88.7 | **90.1** |
| MMLU-Pro | 65.5 | 68.3 | **73.5** |

가장 놀라운 것은 가운데 열입니다. **활성 parameter가 3분의 1**인 Flash가 V3.2를 모두 앞섭니다. 구조와 학습 방법의 발전이 크기를 이긴 사례입니다.

효율은 이렇게 요약됩니다. 흔한 구성(BF16, GQA8)을 기준으로 1M context의 KV cache가 약 **2%** 입니다.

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
expert를 **표에서 찾아** 정합니다(`tid2eid`: token id → expert id). 고르는 일은 고정이지만, 섞는 비율은 여전히 학습합니다.
{{< /codenote >}}

```python
indices = self.tid2eid[input_ids.reshape(-1)].long()
weights = scores.gather(1, indices)
```

행렬을 제한하지 않으면 왜 위험한지 확인해 보겠습니다.

```python
import numpy as np
free = np.array([[1.1, .1], [.1, 1.1]])      # 행의 합이 1.2
ds   = np.array([[.9, .1], [.1, .9]])        # doubly stochastic
x = np.array([1., 1.])
for M in (free, ds):
    print((np.linalg.matrix_power(M, 61) @ x)[0])     # 61 layer 뒤: 67617.0, 1.0
```

## 한계와 이후 연구

- **복잡합니다.** 저자들도 위험을 줄이려고 검증된 부품을 많이 남긴 탓에 구조가 복잡해졌다고 인정하고, 꼭 필요한 것만 남기는 방향을 다음 과제로 꼽습니다.
- **안정화 기법의 원리를 모릅니다.** Anticipatory Routing이 왜 통하는지는 열린 질문으로 남겨 두었습니다.
- 작은 정보 하나를 정확히 찾는 일에서 압축이 언제 손해를 보는지는 독립적인 평가가 더 필요합니다.

## 2026년 모델에서의 흔적

같은 해에 나온 모델들이 같은 문제를 다르게 풉니다. Qwen4와 Kimi K3는 대부분의 layer를 [linear attention](/foundations/linear-attention/)으로 바꿨고, MiniMax-M3는 block 단위로 골라 봅니다. DeepSeek-V4는 linear attention 없이 **압축**으로 갔습니다. [Efficient Attention](/foundations/efficient-attention/)에서 나란히 비교합니다.

## 남은 질문

{{< callout type="attack" title="고정된 표는 예측할 수 있다" >}}
Hash routing은 token id만 보고 expert를 정하고, 그 표는 공개되어 있습니다. 공격자는 **어떤 token이 어떤 expert로 가는지 미리 압니다**. 특정 expert만 바쁘게 만드는 입력을 만들어 서비스를 느리게 할 수 있을까요? 6개의 expert에 몰리는 token만 골라 긴 prompt를 만드는 실험은 누구나 해 볼 수 있습니다. (자신의 환경에서만 시험하세요.)
{{< /callout >}}

{{< callout type="question" title="요약에 숨은 문장" >}}
indexer가 고르지 않은 entry는 CSA에서 **보이지 않습니다**. 안전 규칙이 긴 문서 뒤로 밀려나 선택되지 않는다면 어떻게 될까요? 반대로 공격자가 indexer의 점수를 높게 받는 문장을 만들면, 진짜 중요한 내용을 밀어낼 수 있을까요?
{{< /callout >}}
