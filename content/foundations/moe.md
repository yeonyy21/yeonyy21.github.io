---
title: "MoE, 1.6조 parameter 모델이 490억 개만 쓰는 방법"
linkTitle: "MoE"
description: "큰 모델을 작은 전문가 여럿으로 나누고 단어마다 몇 명만 부르는 구조입니다. 고르는 방법과 골고루 나누는 요령, 그리고 새로 생긴 공격까지 봅니다."
terms: [ffn, parameter, token, softmax, dot-product]
weight: 50
stage: 5
icon: "🎛️"
components: [moe-router, ffn]
widgets: [moe-router]
models: [mixtral-8x7b, deepseek-v3, qwen4-35b-a3b, deepseek-v4-pro, kimi-k3, glm-5.3, minimax-m3, gpt-oss-120b]
refs:
  papers:
    - { t: "Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer", who: "Shazeer et al.", y: 2017, arxiv: "1701.06538", note: "현대 MoE의 출발점." }
    - { t: "Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity", who: "Fedus et al.", y: 2021, arxiv: "2101.03961", note: "expert를 하나만 고르는(top-1) 단순한 설계와 capacity 개념." }
    - { t: "DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models", who: "Dai et al.", y: 2024, arxiv: "2401.06066", note: "잘게 쪼갠 expert + shared expert. 지금 가장 널리 쓰이는 형태." }
    - { t: "Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts", who: "Wang et al.", y: 2024, arxiv: "2408.15664", note: "loss를 건드리지 않고 bias로 부하를 맞추는 방법." }
    - { t: "Mixture-of-Experts with Expert Choice Routing", who: "Zhou et al.", y: 2022, arxiv: "2202.09368", note: "token이 아니라 expert가 고르는 방식. prompt 유출 공격의 무대가 됩니다." }
  code:
    - { repo: "deepseek-ai/DeepSeek-V3", ref: "9b4e9788e4a3a731f7567338ed15d3ec549ce03b", path: "inference/model.py", line: 535, fn: "Gate", what: "sigmoid affinity + bias로 고르고, 원래 점수로 섞는 부분." }
    - { repo: "huggingface/transformers", ref: "d21dedb0b9e270a24da1f0df4cc169510b54dd8d", path: "src/transformers/models/qwen4_moe/modeling_qwen4_moe.py", line: 700, fn: "Qwen4MoeTextTopKRouter", what: "가장 읽기 쉬운 softmax top-k router." }
---

의사 한 명이 모든 과를 보는 병원과 전문의 256명이 있는 종합병원이 있습니다. 종합병원에서는 접수처가 환자를 보고 여덟 명에게만 보냅니다. 병원이 가진 지식은 256명분이지만 환자 한 명에게 드는 시간은 여덟 명분입니다.

MoE(Mixture of Experts)가 이렇게 일합니다. 모델에서 지식을 담는 부품인 큰 FFN 하나를 작은 FFN(expert) 여러 개로 나누고, 접수처인 router가 단어마다 몇 개만 고릅니다. DeepSeek-V4-Pro는 parameter가 1.6조 개지만 단어 하나를 처리할 때 490억 개만 씁니다. 2026년에 공개된 큰 모델은 거의 모두 MoE입니다.

## 접수처가 하는 일

expert가 4개이고 2개를 고르는 작은 예입니다. router는 단어의 숫자 묶음과 expert마다 하나씩 있는 숫자 묶음을 내적해 점수를 냅니다. 내적은 같은 자리끼리 곱해 모두 더하는 계산이고, 둘이 비슷할수록 점수가 높습니다. 점수를 softmax로 비율로 바꾼 뒤 가장 높은 둘을 고릅니다.

| expert | 점수 | softmax | 선택 | 다시 normalize |
|---|---|---|---|---|
| 1 | 2.0 | 0.532 | ✓ | 0.622 |
| 2 | 0.5 | 0.119 | | |
| 3 | 1.5 | 0.323 | ✓ | 0.378 |
| 4 | −1.0 | 0.026 | | |

고른 둘의 비율은 0.532와 0.323이라 합이 1이 되지 않습니다. 둘을 합으로 나눠 다시 1로 맞춘 값이 마지막 칸입니다. 최종 출력은 0.622 × expert₁(x) + 0.378 × expert₃(x)입니다. 2번과 4번은 아예 계산하지 않습니다.

{{< eq tex="\mathbf{h}'_t = \mathbf{u}_t + \sum_{i=1}^{N_s}\mathrm{FFN}^{(s)}_i(\mathbf{u}_t) + \sum_{i=1}^{N_r} g_{i,t}\,\mathrm{FFN}^{(r)}_i(\mathbf{u}_t)" caption="DeepSeekMoE (DeepSeek-V2 논문 식 20)" >}}
\mathbf{u}_t | t번째 token의 FFN 입력.
N_s | shared expert 수. 모든 token이 거칩니다. 공통 지식을 맡아서 나머지 expert가 전문화되게 합니다.
N_r | routed expert 수. DeepSeek-V3와 Qwen4는 256개입니다.
g_{i,t} | gating value. top-k에 들지 못하면 정확히 0이라 계산을 건너뜁니다.
{{< /eq >}}

식은 세 가지를 더합니다. 들어온 값 자체, 모든 단어가 거치는 shared expert의 결과, 그리고 router가 고른 expert의 결과에 비율을 곱한 값입니다. ∑ 기호는 번호를 바꿔 가며 모두 더하라는 뜻입니다.

모든 단어가 반드시 거치는 shared expert를 하나 두는 모델도 많습니다. 종합병원의 기본 검진에 해당합니다.

{{< widget name="moe-router" >}}

## 정말 얼마나 아낄까

expert 하나의 크기는 3 × d_model × 중간 차원입니다. 두 모델로 계산해 보겠습니다.

| | Qwen4-35B-A3B | DeepSeek-V3 |
|---|---|---|
| expert 하나 | 3 × 2048 × 512 = 3.1M | 3 × 7168 × 2048 = 44M |
| expert 수 × MoE layer 수 | 256 × 40 | 256 × 58 |
| routed expert 전체 | 32.2B | 654B |
| token당 활성 (routed 8 + shared 1) | 1.1B | 23B |

parameter의 90% 이상이 expert에 있고 한 번에 3.5%만 움직입니다. 다만 메모리에는 전부 올려 둬야 합니다. 다음 단어가 어느 expert를 부를지 모르기 때문입니다. 오늘 진료하는 의사가 여덟 명이어도 병원은 의사 256명의 진료실을 갖춰 둬야 합니다. MoE로 계산은 아끼지만 메모리는 아끼지 못합니다.

expert를 잘게 나누는 데도 이유가 있습니다. Mixtral처럼 8개 중 2개를 고르면 조합이 28가지지만, 256개 중 8개를 고르면 약 400조 가지입니다. 단어마다 훨씬 세밀하게 맞춥니다.

## 한쪽으로 몰리는 문제

그냥 학습시키면 router가 초반에 조금 잘한 expert에게 단어를 몰아줍니다. 그 expert만 더 배우고, 더 많이 뽑히고, 나머지는 놀게 됩니다. routing collapse라고 부릅니다.

처음에는 쏠림이 심하면 벌점을 주었습니다. 효과는 있지만 답을 잘 맞히는 일과 골고루 나누는 일이 부딪혀 성능이 떨어집니다. DeepSeek-V3는 벌점 대신 expert마다 보정값(bias)을 하나씩 뒀습니다. 바쁜 expert는 보정값을 내려 덜 뽑히게 하고, 한가한 expert는 올려 더 뽑히게 합니다. 마트에서 줄이 긴 계산대의 손님을 옆 계산대로 안내하는 직원 역할입니다.

{{< eq tex="g'_{i,t} = \begin{cases} s_{i,t}, & s_{i,t} + b_i \in \mathrm{Topk}(\{s_{j,t}+b_j\}, K_r)\\ 0, & \text{otherwise}\end{cases}" caption="DeepSeek-V3 식 (16)" >}}
s_{i,t} | token과 expert의 affinity 점수 (V3는 sigmoid).
b_i | load balancing bias. step마다 γ만큼 올리거나 내립니다. V3의 γ는 학습 대부분에서 0.001입니다.
{{< /eq >}}

고를 때는 보정한 점수를 쓰고, 결과를 섞을 때는 원래 점수를 씁니다. 배정은 고르게 하되 출력에는 손대지 않으려는 설계입니다.

{{< codenote repo="deepseek-ai/DeepSeek-V3" path="inference/model.py" fn="Gate.forward" line="535" branch="9b4e9788e4a3a731f7567338ed15d3ec549ce03b" >}}
배정에 쓰는 점수와 결과를 섞는 점수를 나누려고 `original_scores`를 따로 보관합니다.
{{< /codenote >}}

```python
scores = scores.sigmoid()
original_scores = scores                       # 섞을 때 쓸 원래 점수
if self.bias is not None:
    scores = scores + self.bias                # 고를 때만 bias를 더한다
# … (expert group 제한은 생략) …
indices = torch.topk(scores, self.topk, dim=-1)[1]
weights = original_scores.gather(1, indices)   # gating value는 원래 점수로
weights /= weights.sum(dim=-1, keepdim=True)
```

## 최신 모델의 expert 구성

전체는 모델이 가진 parameter이고, 활성은 단어 하나를 처리할 때 실제로 계산하는 parameter입니다. B는 10억, T는 1조입니다. 모델 이름에 붙은 35B-A3B는 전체 350억 개에 활성(active) 30억 개라는 뜻입니다.

| 모델 | 전체 / 활성 | expert 수 | 고르는 수 | 특징 |
|---|---|---|---|---|
| Mixtral 8x7B | 47B / 13B | 8 | 2 | 공개 MoE의 시작 |
| Qwen4-35B-A3B | 35B / 3B | 256 | 8 + shared 1 | shared expert에도 gate |
| MiniMax-M3 | 428B / 23B | 128 | 4 + shared 1 | 처음 3 layer는 dense |
| GLM-5.3 | 약 753B | 256 | 8 + shared 1 | 처음 3 layer는 dense |
| DeepSeek-V4-Pro | 1.6T / 49B | 384 | 6 + shared 1 | 처음 3 layer는 hash routing |
| Kimi K3 | 2.8T / 104B | 896 | 16 + shared 2 | 줄인 차원(3584)에서 expert를 계산하는 LatentMoE |

DeepSeek-V4의 앞쪽 layer는 hash routing을 씁니다. token 번호만 보고 정해진 규칙으로 expert를 배정하는 방식입니다. 앞쪽에서는 아직 문맥이 쌓이지 않아 똑똑하게 고를 근거가 없으니 단순한 규칙으로도 충분하다고 봤습니다.

Kimi K3와 Mistral 5는 expert를 작은 차원에서 계산하는 LatentMoE를 씁니다. 단어를 줄여서 보내고 결과를 다시 늘립니다. 아낀 비용으로 expert의 수를 크게 늘렸습니다.

## 접수처가 정보를 흘린다

단어를 나눠 보내는 과정에서도 정보가 새어 나갑니다. 서비스는 여러 사람의 질문을 한 묶음으로 처리합니다. expert마다 받을 수 있는 단어 수가 정해져 있다면, 옆 사람의 단어가 자리를 먼저 차지해서 내 단어가 밀려나는 일이 생깁니다. 그러면 내 질문은 그대로인데 답이 달라집니다. 이 차이를 거꾸로 추적하면 옆 사람의 prompt를 알아낼 수 있습니다. [Stealing User Prompts from Mixture of Experts](/papers/moe-prompt-stealing/)가 이 공격입니다. 위 그림에서 Expert-choice로 바꾸고 공격자를 켜 보세요.

```python
import numpy as np
z = np.array([2.0, .5, 1.5, -1.0]); p = np.exp(z) / np.exp(z).sum()
top = np.argsort(-p)[:2]
print(p.round(3), top, (p[top] / p[top].sum()).round(3))   # [0.532 0.119 0.323 0.026] [0 2] [0.622 0.378]
```

모델마다 expert를 어떻게 나눴는지는 [모델 비교](/models/)에서 한눈에 볼 수 있습니다.
