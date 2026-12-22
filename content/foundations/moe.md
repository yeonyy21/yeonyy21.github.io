---
title: "Mixture of Experts — 1.6T 모델이 49B처럼 움직이는 법"
linkTitle: "MoE"
description: "Router, top-k, shared expert, load balancing. 2026년 대형 모델의 표준이 된 MoE를 작은 숫자부터 실제 config까지 따라갑니다."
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

**MoE(Mixture of Experts)는 큰 FFN 하나를 작은 FFN(expert) 여러 개로 쪼개고, token마다 몇 개만 골라 쓰는 구조입니다.** 지식을 저장하는 parameter는 크게 늘리면서 계산량은 작게 유지합니다. DeepSeek-V4-Pro는 전체 1.6T parameter 중 token 하나를 처리할 때 **49B**만 씁니다. 2026년에 공개된 대형 모델은 거의 모두 MoE입니다.

## 1. 쉬운 비유: 종합병원

{{< analogy title="환자 한 명을 모든 의사가 볼 필요는 없다" >}}
- **Dense 모델** = 의사 한 명이 모든 과를 봅니다. 실력을 키우려면 이 한 명이 점점 더 많이 배워야 하고, 진료 시간도 길어집니다.
- **MoE 모델** = 전문의 256명이 있는 종합병원입니다. **접수처(router)** 가 환자를 보고 8명에게만 보냅니다.

병원 전체의 지식은 256명분이지만 환자 한 명이 쓰는 시간은 8명분입니다. 여기에 모든 환자가 거치는 **공통 검진(shared expert)** 을 하나 두기도 합니다.
{{< /analogy >}}

## 2. Router가 하는 일을 숫자로

expert 4개, top-2인 작은 예입니다. router는 token vector와 expert마다 하나씩 있는 vector를 내적해 점수를 냅니다.

| expert | 점수 | softmax | 선택 | 다시 normalize |
|---|---|---|---|---|
| 1 | 2.0 | 0.532 | ✓ | **0.622** |
| 2 | 0.5 | 0.119 | | |
| 3 | 1.5 | 0.323 | ✓ | **0.378** |
| 4 | −1.0 | 0.026 | | |

최종 출력은 0.622 × expert₁(x) + 0.378 × expert₃(x)입니다. expert 2와 4는 **아예 계산하지 않습니다.**

{{< eq tex="\mathbf{h}'_t = \mathbf{u}_t + \sum_{i=1}^{N_s}\mathrm{FFN}^{(s)}_i(\mathbf{u}_t) + \sum_{i=1}^{N_r} g_{i,t}\,\mathrm{FFN}^{(r)}_i(\mathbf{u}_t)" caption="DeepSeekMoE (DeepSeek-V2 논문 식 20)" >}}
\mathbf{u}_t | t번째 token의 FFN 입력.
N_s | shared expert 수. 모든 token이 거칩니다. 공통 지식을 맡아서 나머지 expert가 전문화되게 합니다.
N_r | routed expert 수. DeepSeek-V3와 Qwen4는 256개입니다.
g_{i,t} | gating value. top-k에 들지 못하면 **정확히 0**이라 계산을 건너뜁니다.
{{< /eq >}}

{{< widget name="moe-router" >}}

## 3. 실제로 얼마나 아낄까

expert 하나의 크기는 SwiGLU라서 3 × d_model × 중간 차원입니다.

| | Qwen4-35B-A3B | DeepSeek-V3 |
|---|---|---|
| expert 하나 | 3 × 2048 × 512 = 3.1M | 3 × 7168 × 2048 = 44M |
| expert 수 × MoE layer 수 | 256 × 40 | 256 × 58 |
| routed expert 전체 | **32.2B** | **654B** |
| token당 활성 (routed 8 + shared 1) | **1.1B** | **23B** |

전체 parameter의 90% 이상이 expert에 있고, 한 번에 3.5%만 움직입니다. 단, **메모리에는 전부 올라와 있어야** 합니다. MoE는 계산을 아끼는 기술이지 메모리를 아끼는 기술이 아닙니다.

### 왜 잘게 쪼갤까

Mixtral은 큰 expert 8개 중 2개를, DeepSeekMoE는 작은 expert 여러 개 중 여러 개를 고릅니다. 고를 수 있는 **조합의 수**가 다릅니다. 8개 중 2개는 28가지지만, 256개 중 8개는 약 400조 가지입니다. token마다 훨씬 세밀하게 맞춤 조합을 만들 수 있습니다.

## 4. 가장 어려운 문제: load balancing

그냥 학습시키면 router는 초반에 조금 잘한 expert 몇 개에 token을 몰아줍니다. 그 expert만 더 학습되고, 더 많이 뽑히고, 나머지는 놀게 됩니다. 이것을 **routing collapse**라고 합니다.

1. **Auxiliary loss**: 쏠림이 심하면 벌점을 줍니다. 효과는 있지만 "정답 맞히기"와 "골고루 나누기"라는 두 목표가 충돌해서 성능을 해칩니다.
2. **Auxiliary-loss-free (DeepSeek-V3)**: loss는 건드리지 않고, expert마다 **bias** 하나를 둡니다. 바쁜 expert는 bias를 조금 내리고, 한가한 expert는 올립니다.

{{< eq tex="g'_{i,t} = \begin{cases} s_{i,t}, & s_{i,t} + b_i \in \mathrm{Topk}(\{s_{j,t}+b_j\}, K_r)\\ 0, & \text{otherwise}\end{cases}" caption="DeepSeek-V3 식 (16)" >}}
s_{i,t} | token과 expert의 affinity 점수 (V3는 sigmoid).
b_i | load balancing bias. step마다 γ만큼 올리거나 내립니다. V3의 γ는 학습 대부분에서 0.001입니다.
{{< /eq >}}

묘미는 **고를 때는 bias를 더한 점수를, 섞을 때는 원래 점수를** 쓴다는 점입니다. 선택은 공평하게, 출력은 정직하게 하는 것입니다.

{{< codenote repo="deepseek-ai/DeepSeek-V3" path="inference/model.py" fn="Gate.forward" line="535" branch="9b4e9788e4a3a731f7567338ed15d3ec549ce03b" >}}
`original_scores`를 따로 보관해 두는 줄이 바로 이 "묘미"입니다.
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

## 5. 2026년 모델에서는

| 모델 | 전체 / 활성 | expert 수 | 고르는 수 | 특징 |
|---|---|---|---|---|
| Mixtral 8x7B | 47B / 13B | 8 | 2 | 공개 MoE의 시작 |
| Qwen4-35B-A3B | 35B / 3B | 256 | 8 + shared 1 | shared expert에도 gate |
| MiniMax-M3 | 428B / 23B | 128 | 4 + shared 1 | 처음 3 layer는 dense |
| GLM-5.3 | 약 753B | 256 | 8 + shared 1 | 처음 3 layer는 dense |
| DeepSeek-V4-Pro | 1.6T / 49B | 384 | 6 + shared 1 | 처음 3 layer는 **hash routing** |
| Kimi K3 | 2.8T / 104B | 896 | 16 + shared 2 | 줄인 차원(3584)에서 expert를 계산하는 LatentMoE |

**Hash routing**은 token id만 보고 미리 정해진 규칙으로 expert를 배정합니다. 앞쪽 layer에서는 아직 문맥이 없어서 똑똑하게 고를 근거가 부족하기 때문에, 단순한 규칙으로도 충분하다는 발상입니다.

{{< callout type="attack" title="Router는 새로운 공격 표면이다" >}}
router가 token을 **나눠 보낸다**는 사실 자체가 정보를 흘릴 수 있습니다. expert의 용량이 정해져 있어서 batch 안의 다른 사람 token 때문에 내 결과가 달라진다면, 그 차이로 **남의 prompt를 알아낼 수** 있습니다. [Stealing User Prompts from Mixture of Experts](/papers/moe-prompt-stealing/)가 이 공격입니다. 위 위젯에서 Expert-choice로 바꾸고 공격자를 켜 보세요.
{{< /callout >}}

```python
import numpy as np
z = np.array([2.0, .5, 1.5, -1.0]); p = np.exp(z) / np.exp(z).sum()
top = np.argsort(-p)[:2]
print(p.round(3), top, (p[top] / p[top].sum()).round(3))   # [0.532 0.119 0.323 0.026] [0 2] [0.622 0.378]
```

## 정리: 다음에 볼 것

- expert의 정체, FFN: [Transformer Block](/foundations/transformer-block/)
- 여러 목표를 함께 학습하는 다른 방법: [MTL · MTP](/foundations/mtl-mtp/)
- 모델별 expert 구성 비교: [모델 도감](/models/)
