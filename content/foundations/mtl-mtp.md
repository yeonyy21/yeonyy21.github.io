---
title: "Multi-Task Learning과 Multi-Token Prediction"
linkTitle: "MTL · MTP"
description: "여러 목표를 한 모델로 학습할 때 gradient가 충돌하는 이유와 해결법(PCGrad), 그리고 다음 token 여러 개를 함께 맞히는 MTP."
weight: 51
stage: 5
icon: "🎯"
components: [pretraining]
widgets: [mtl-gradients]
models: [deepseek-v3, deepseek-v4-pro, qwen4-35b-a3b, minimax-m3, glm-5.3]
refs:
  papers:
    - { t: "Gradient Surgery for Multi-Task Learning", who: "Yu et al.", y: 2020, arxiv: "2001.06782", note: "PCGrad. 충돌하는 gradient를 잘라내는 간단한 방법." }
    - { t: "Better & Faster Large Language Models via Multi-token Prediction", who: "Gloeckle et al.", y: 2024, arxiv: "2404.19737", note: "MTP. 한 번에 4 token을 예측하도록 학습." }
    - { t: "DeepSeek-V3 Technical Report", who: "DeepSeek-AI", y: 2024, arxiv: "2412.19437", note: "Section 2.2. 순서를 지키는 MTP module." }
  code:
    - { repo: "huggingface/transformers", ref: "d21dedb0b9e270a24da1f0df4cc169510b54dd8d", path: "src/transformers/models/qwen4_moe/modeling_qwen4_moe.py", line: 1542, fn: "Qwen4MoeTextDecoderLayer", what: "MTP module 안에도 이런 block이 하나 들어갑니다." }
---

**MTL(Multi-Task Learning)은 모델 하나를 여러 목표로 동시에 학습하는 것이고, MTP(Multi-Token Prediction)는 그 아이디어를 LLM에 적용해 "다음 token 하나"가 아니라 "앞으로 나올 token 여러 개"를 함께 맞히게 하는 것입니다.** 이름이 비슷해서 헷갈리기 쉽지만, MTP는 MTL의 특별한 경우라고 보면 됩니다.

## 1. 쉬운 비유: 운동을 두 종목 하기

{{< analogy title="서로 돕는 종목, 서로 방해하는 종목" >}}
축구 선수가 달리기 훈련을 하면 둘 다 좋아집니다. **서로 돕는** 목표입니다. 하지만 마라톤과 역도를 동시에 훈련하면 한쪽은 몸을 가볍게, 다른 쪽은 무겁게 만들라고 요구합니다. **충돌하는** 목표입니다.

모델도 똑같습니다. 여러 과제가 같은 weight를 공유하는데, 각 과제의 gradient가 서로 다른 방향을 가리킬 수 있습니다.
{{< /analogy >}}

가장 단순한 MTL은 loss를 더하는 것입니다.

{{< eq tex="\mathcal{L}(\theta) = \sum_i \lambda_i\, \mathcal{L}_i(\theta)" >}}
\mathcal{L}_i | i번째 과제의 loss.
\lambda_i | 과제별 weight. 이것을 정하는 일이 MTL의 가장 골치 아픈 부분입니다.
\theta | 모든 과제가 **공유하는** parameter.
{{< /eq >}}

## 2. Gradient가 충돌한다는 것

두 과제의 gradient가 g₁ = [1, 0], g₂ = [−2, 1]이라고 하겠습니다. 두 vector의 cosine은 −0.89로, 거의 반대 방향입니다.

- **그냥 더하면** [−1, 1]. 과제 1 입장에서 이 방향은 내적이 −1, 즉 **오히려 나빠지는** 방향입니다. 목소리가 큰 g₂가 이긴 것입니다.
- **PCGrad**는 충돌하는 성분만 잘라냅니다.

{{< eq tex="\mathbf{g}_i \leftarrow \mathbf{g}_i - \frac{\mathbf{g}_i\cdot\mathbf{g}_j}{\|\mathbf{g}_j\|^2}\,\mathbf{g}_j \qquad \text{if } \mathbf{g}_i\cdot\mathbf{g}_j < 0" caption="PCGrad: Projecting Conflicting Gradients" >}}
\mathbf{g}_i\cdot\mathbf{g}_j < 0 | 두 gradient가 반대쪽을 볼 때만 고칩니다.
\frac{\mathbf{g}_i\cdot\mathbf{g}_j}{\|\mathbf{g}_j\|^2}\mathbf{g}_j | g_i 중에서 g_j와 정면으로 부딪히는 성분.
{{< /eq >}}

계산하면 g₁은 [0.2, 0.4], g₂는 [0, 1]이 되고 합은 **[0.2, 1.4]** 입니다. 이제 과제 1에는 +0.2, 과제 2에는 +1.0으로 **둘 다 좋아지는** 방향입니다.

{{< widget name="mtl-gradients" >}}

```python
import numpy as np
g1, g2 = np.array([1., 0]), np.array([-2., 1])
proj = lambda a, b: a - min(0, a @ b) / (b @ b) * b
naive, pc = g1 + g2, proj(g1, g2) + proj(g2, g1)
print(naive @ g1, naive @ g2)     # -1.0 3.0  ← 과제 1이 손해
print(pc, pc @ g1, pc @ g2)       # [0.2 1.4] 0.2 1.0
```

{{< callout type="insight" title="LLM에서 MTL은 어디에 있나" >}}
사실 LLM의 pretraining 자체가 거대한 MTL입니다. 번역, 코딩, 상식, 수학을 "다음 token 맞히기"라는 목표 하나로 동시에 배웁니다. alignment 단계에서는 충돌이 뚜렷해집니다. **도움이 되기(helpful)** 와 **해롭지 않기(harmless)** 는 어떤 질문에서 정반대를 요구합니다. 이 긴장 관계가 jailbreak가 파고드는 틈입니다.
{{< /callout >}}

## 3. MTP: 한 수 앞이 아니라 몇 수 앞을

보통 LLM은 위치 t에서 t+1번째 token만 맞힙니다. MTP는 t+2, t+3번째도 함께 맞히게 합니다. 목적은 두 가지입니다.

1. **더 나은 학습 신호**: 바로 다음 글자만 보지 않고 앞으로의 전개를 미리 계획하게 만듭니다. 위치 하나에서 나오는 학습 신호도 늘어납니다.
2. **빠른 추론**: 미리 예측한 token을 초안으로 써서 [speculative decoding](/foundations/speculative-decoding/)을 할 수 있습니다.

### 두 가지 설계

| | Gloeckle et al. (Meta) | DeepSeek-V3 |
|---|---|---|
| 구조 | 마지막 hidden state에 head를 n개 붙여 **독립적으로** 예측 | block을 하나 더 두고 **순서대로** 예측 |
| t+2를 맞힐 때 | t+1이 무엇이었는지 모름 | t+1의 embedding을 입력으로 받음 |
| 비유 | 네 명이 각자 한 칸씩 추측 | 한 명이 앞 칸을 보고 다음 칸을 추측 |

{{< diagram caption="DeepSeek-V3의 MTP module. 기술 보고서 Section 2.2의 설명을 바탕으로 새로 그렸습니다." >}}<svg viewBox="0 0 720 230" role="img" aria-label="MTP module 구조">
<defs><marker id="mtA" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L8 4L0 8z" style="fill:var(--secondary)"/></marker></defs>
<g style="stroke:var(--secondary);stroke-width:1.6;fill:none" marker-end="url(#mtA)"><path d="M130 176V146"/><path d="M130 98V72"/><path d="M212 122H326"/><path d="M420 176V160"/><path d="M420 104V72"/><path d="M510 130H560"/></g>
<rect x="48" y="98" width="164" height="48" rx="9" style="fill:var(--c-model);opacity:.22;stroke:var(--c-model)"/><rect x="330" y="104" width="180" height="54" rx="9" style="fill:var(--c-attn);opacity:.2;stroke:var(--c-attn)"/>
<rect x="70" y="30" width="120" height="40" rx="8" style="fill:none;stroke:var(--c-defense);stroke-width:1.8"/><rect x="360" y="30" width="120" height="40" rx="8" style="fill:none;stroke:var(--c-defense);stroke-width:1.8"/>
<g style="fill:var(--primary);font-size:13px;font-weight:700;text-anchor:middle"><text x="130" y="127">본 모델 (61 layer)</text><text x="420" y="127">MTP module (block 1개)</text><text x="130" y="55">t+1 예측</text><text x="420" y="55">t+2 예측</text></g>
<g style="fill:var(--secondary);font-size:12px;text-anchor:middle"><text x="130" y="194">token 1 … t</text><text x="420" y="194">token t+1의 embedding</text><text x="270" y="113">hidden state h</text><text x="420" y="147">h와 embedding을 합쳐 입력</text><text x="275" y="55">같은 LM head를 공유</text></g>
<text x="566" y="126" style="fill:var(--secondary);font-size:12px">학습: 보조 loss</text><text x="566" y="144" style="fill:var(--secondary);font-size:12px">추론: 초안 생성기</text></svg>{{< /diagram >}}

DeepSeek-V3는 MTP loss의 weight λ를 처음 10T token 동안 0.3, 나머지 4.8T 동안 0.1로 두었습니다. 본업인 "다음 token 맞히기"를 방해하지 않는 선에서 돕게 한 것입니다. 2절에서 본 $\lambda_i$ 정하기 문제가 그대로 나타납니다.

추론에서는 어떨까요? 보고서는 두 번째 token 예측이 **85~90%** 확률로 받아들여지고, 생성 속도가 **1.8배**가 되었다고 밝힙니다.

## 4. 2026년 모델에서는

- **Qwen4**: 약 2B 크기의 MTP module 1개. model card는 "trained with multi-steps"라고 적습니다.
- **DeepSeek-V4, GLM-5.3**: MTP module 1개. V4 보고서는 V3의 설계를 "without modification"으로 가져왔다고 합니다.
- **MiniMax-M3**: MTP module 7개.

{{< callout type="question" title="생각해 볼 질문" >}}
MTP로 만든 초안은 본 모델이 검증하므로 이론적으로 출력이 달라지지 않습니다. 하지만 초안이 받아들여지는 비율은 **입력 내용에 따라** 달라지고, 그만큼 응답 속도도 달라집니다. 속도를 관찰하는 것만으로 내용을 추측할 수 있을까요?
{{< /callout >}}

## 정리: 다음에 볼 것

- MTP의 초안을 검증하는 방법: [Speculative Decoding](/foundations/speculative-decoding/)
- helpful과 harmless의 충돌: [학습 pipeline](/foundations/training-pipeline/)
