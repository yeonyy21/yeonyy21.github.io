---
title: "Multi-task learning과 multi-token prediction, 한 번에 여러 가지 배우기"
linkTitle: "MTL과 MTP"
description: "목표가 여럿이면 배우는 방향이 서로 부딪힙니다. 부딪힘을 줄이는 방법과, 다음 단어 여러 개를 함께 맞히게 하는 MTP를 봅니다."
terms: [loss, gradient, token, parameter, speculative]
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

축구 선수가 달리기를 연습하면 둘 다 좋아집니다. 마라톤과 역도를 같이 연습하면 한쪽은 몸을 가볍게, 다른 쪽은 무겁게 만들라고 합니다. 모델에게 여러 일을 한꺼번에 가르칠 때도 같은 일이 생깁니다.

이렇게 모델 하나에 여러 목표를 주는 학습이 multi-task learning(MTL)입니다. 다음 단어 하나만 맞히던 LLM에게 그다음 단어들까지 맞히게 하는 multi-token prediction(MTP)도 MTL의 한 종류입니다. 최신 모델은 거의 다 MTP를 씁니다.

모델은 틀린 정도를 숫자로 재고, 그 숫자를 줄이는 쪽으로 자신을 고치며 배웁니다. 이 숫자가 loss입니다. 과제가 여럿이면 loss도 여러 개가 나옵니다. 가장 단순한 MTL은 과제마다 중요한 정도를 곱해 loss를 모두 더합니다.

{{< eq tex="\mathcal{L}(\theta) = \sum_i \lambda_i\, \mathcal{L}_i(\theta)" >}}
\mathcal{L}_i | i번째 과제의 loss.
\lambda_i | 과제별 weight. 이것을 정하는 일이 MTL의 가장 골치 아픈 부분입니다.
\theta | 모든 과제가 공유하는 parameter.
{{< /eq >}}

## 배우는 방향이 부딪힐 때

gradient는 모델의 숫자를 어느 쪽으로 옮길지 가리키는 화살표입니다. 두 과제의 gradient가 g₁ = [1, 0], g₂ = [−2, 1]이라고 합시다. 과제 1은 오른쪽으로 가자고 하고, 과제 2는 왼쪽 위로 가자고 합니다. 그냥 더하면 [−1, 1]이 되는데, 왼쪽으로 가는 것이라 과제 1에는 오히려 나빠지는 방향입니다. 목소리가 큰 과제 2가 이겼습니다.

PCGrad는 부딪히는 성분만 잘라 낸 다음 더합니다. 두 사람이 줄다리기를 할 때 서로 반대로 당기는 힘만 빼고, 각자 원하는 나머지 움직임은 살려 두는 방법입니다. 두 화살표의 내적이 음수이면 서로 반대쪽을 본다는 뜻이라, 이때만 고칩니다.

{{< eq tex="\mathbf{g}_i \leftarrow \mathbf{g}_i - \frac{\mathbf{g}_i\cdot\mathbf{g}_j}{\|\mathbf{g}_j\|^2}\,\mathbf{g}_j \qquad \text{if } \mathbf{g}_i\cdot\mathbf{g}_j < 0" caption="PCGrad: Projecting Conflicting Gradients" >}}
\mathbf{g}_i\cdot\mathbf{g}_j < 0 | 두 gradient가 반대쪽을 볼 때만 고칩니다.
\frac{\mathbf{g}_i\cdot\mathbf{g}_j}{\|\mathbf{g}_j\|^2}\mathbf{g}_j | g_i 중에서 g_j와 정면으로 부딪히는 성분.
{{< /eq >}}

계산하면 g₁은 [0.2, 0.4], g₂는 [0, 1]이 되고 합은 [0.2, 1.4]입니다. 이제 두 과제가 모두 좋아지는 방향입니다.

{{< widget name="mtl-gradients" >}}

```python
import numpy as np
g1, g2 = np.array([1., 0]), np.array([-2., 1])
proj = lambda a, b: a - min(0, a @ b) / (b @ b) * b
naive, pc = g1 + g2, proj(g1, g2) + proj(g2, g1)
print(naive @ g1, naive @ g2)     # -1.0 3.0  ← 과제 1이 손해
print(pc, pc @ g1, pc @ g2)       # [0.2 1.4] 0.2 1.0
```

LLM의 학습에서도 이런 충돌이 보입니다. 도움이 되는 답을 하라는 목표와 해로운 답을 하지 말라는 목표는 어떤 질문에서 정반대를 요구합니다. jailbreak는 이 틈을 파고듭니다.

## 몇 수 앞까지 맞히기

보통 LLM은 바로 다음 단어만 맞힙니다. MTP는 그다음, 다다음 단어까지 맞히게 합니다. "오늘 날씨가"를 보고 "정말"만 맞히는 대신 "정말 좋네요"까지 맞혀 보는 식입니다. 앞으로 쓸 내용을 미리 짜 보게 되어 학습에 도움이 되고, 미리 맞힌 단어를 초안으로 쓰면 글 쓰는 속도도 빨라집니다. 뒤의 방법이 [speculative decoding](/foundations/speculative-decoding/)입니다.

설계는 크게 두 가지입니다. 표에 나오는 hidden state는 모델이 지금까지 읽은 내용을 담은 숫자 묶음이고, head는 그 숫자를 단어 점수로 바꾸는 마지막 계산입니다. t는 지금 자리, t+1은 다음 단어의 자리입니다.

| | Gloeckle et al. (Meta) | DeepSeek-V3 |
|---|---|---|
| 구조 | 마지막 hidden state에 head를 n개 붙여 독립적으로 예측 | block을 하나 더 두고 순서대로 예측 |
| t+2를 맞힐 때 | t+1이 무엇이었는지 모름 | t+1의 embedding을 입력으로 받음 |
| 비유 | 네 명이 각자 한 칸씩 추측 | 한 명이 앞 칸을 보고 다음 칸을 추측 |

{{< diagram caption="DeepSeek-V3의 MTP module. 기술 보고서 Section 2.2의 설명을 바탕으로 새로 그렸습니다." >}}<svg viewBox="0 0 720 230" role="img" aria-label="MTP module 구조">
<defs><marker id="mtA" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L8 4L0 8z" style="fill:var(--secondary)"/></marker></defs>
<g style="stroke:var(--secondary);stroke-width:1.6;fill:none" marker-end="url(#mtA)"><path d="M130 176V146"/><path d="M130 98V72"/><path d="M212 122H326"/><path d="M420 176V160"/><path d="M420 104V72"/><path d="M510 130H560"/></g>
<rect x="48" y="98" width="164" height="48" rx="9" style="fill:var(--c-model);opacity:.22;stroke:var(--c-model)"/><rect x="330" y="104" width="180" height="54" rx="9" style="fill:var(--c-attn);opacity:.2;stroke:var(--c-attn)"/>
<rect x="70" y="30" width="120" height="40" rx="8" style="fill:none;stroke:var(--c-defense);stroke-width:1.8"/><rect x="360" y="30" width="120" height="40" rx="8" style="fill:none;stroke:var(--c-defense);stroke-width:1.8"/>
<g style="fill:var(--primary);font-size:13px;font-weight:700;text-anchor:middle"><text x="130" y="127">본 모델 (61 layer)</text><text x="420" y="127">MTP module (block 1개)</text><text x="130" y="55">t+1 예측</text><text x="420" y="55">t+2 예측</text></g>
<g style="fill:var(--secondary);font-size:12px;text-anchor:middle"><text x="130" y="194">token 1 … t</text><text x="420" y="194">token t+1의 embedding</text><text x="270" y="113">hidden state h</text><text x="420" y="147">h와 embedding을 합쳐 입력</text><text x="275" y="55">같은 LM head를 공유</text></g>
<text x="566" y="126" style="fill:var(--secondary);font-size:12px">학습에서는 보조 loss</text><text x="566" y="144" style="fill:var(--secondary);font-size:12px">추론에서는 초안 생성기</text></svg>{{< /diagram >}}

DeepSeek-V3는 MTP의 loss에 처음 10T(10조) token 동안 0.3, 나머지 4.8T 동안 0.1을 곱했습니다. 다음 단어 맞히기라는 본업을 방해하지 않게 비중을 낮췄습니다. 보고서에 따르면 미리 맞힌 두 번째 단어가 85~90% 확률로 통과했고 글 쓰는 속도가 1.8배가 됐습니다. 한 번 계산할 때마다 단어가 거의 두 개씩 나온다고 보면 됩니다.

Qwen4는 약 2B 크기의 MTP module을 하나 붙였고, DeepSeek-V4와 GLM-5.3도 하나씩 둡니다. MiniMax-M3는 일곱 개를 둡니다. Mistral 5는 MTP를 pretraining 처음부터 같이 학습했습니다.

초안은 본 모델이 다시 검사하기 때문에 답의 내용은 달라지지 않습니다. 하지만 초안이 통과하는 비율은 글의 내용에 따라 다르고, 응답 속도도 따라서 달라집니다. 속도만 지켜봐도 내용을 짐작하게 되는 문제는 [Speculative Decoding](/foundations/speculative-decoding/)에서 다시 나옵니다.
