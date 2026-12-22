---
title: "Scaling Laws — 모델은 얼마나 크게, 데이터는 얼마나 많이"
linkTitle: "Scaling Laws"
description: "Loss는 놀랄 만큼 매끄러운 power law를 따릅니다. Kaplan과 Chinchilla의 결론이 왜 달랐는지, 지금 모델은 왜 둘 다 따르지 않는지."
weight: 52
stage: 5
icon: "📈"
components: [pretraining, training-data]
widgets: [scaling]
models: [llama-3.1-8b, llama-3.1-405b, deepseek-v4-pro]
refs:
  papers:
    - { t: "Scaling Laws for Neural Language Models", who: "Kaplan et al.", y: 2020, arxiv: "2001.08361", note: "loss가 크기·데이터·계산량의 power law를 따른다는 발견." }
    - { t: "Training Compute-Optimal Large Language Models", who: "Hoffmann et al.", y: 2022, arxiv: "2203.15556", note: "Chinchilla. 같은 계산량이면 더 작은 모델을 더 오래." }
    - { t: "The Llama 3 Herd of Models", who: "Grattafiori et al.", y: 2024, arxiv: "2407.21783", note: "작은 모델을 compute-optimal보다 훨씬 오래 학습하는 이유." }
  code:
    - { repo: "karpathy/nanoGPT", ref: "3adf61e154c3fe3fca428ad6bc3818b27a3b8291", path: "scaling_laws.ipynb", line: 1, fn: "scaling_laws.ipynb", what: "Chinchilla의 식과 그림을 재현하는 notebook. 상수를 바꿔 가며 실험하기 좋습니다." }
---

**Scaling law는 모델 크기, 데이터 양, 계산량을 늘릴 때 loss가 얼마나 줄어들지를 예측하는 경험 법칙입니다.** 수백억 원이 드는 학습을 시작하기 전에 결과를 미리 짐작할 수 있게 해 주기 때문에, 대형 모델의 크기는 전부 이 계산에서 나옵니다.

## 1. 쉬운 비유: 공부 계획 세우기

{{< analogy title="뇌를 키울까, 문제집을 더 풀까" >}}
시험까지 쓸 수 있는 에너지가 정해져 있다고 합시다.

- 머리(parameter)가 아주 큰데 문제집을 한 권만 풀면 잠재력이 남습니다.
- 머리가 작은데 문제집을 천 권 풀면 어느 순간 더 늘지 않습니다.

에너지는 (머리 크기) × (문제집 양)만큼 듭니다. **어떻게 나누는 것이 가장 효율적일까?** 이것이 scaling law의 질문입니다.
{{< /analogy >}}

계산량은 이렇게 어림합니다.

{{< eq tex="C \approx 6ND" >}}
C | 학습에 드는 총 계산량(FLOPs).
N | parameter 수. MoE라면 **활성** parameter로 계산합니다.
D | 학습 token 수.
6 | token 하나에 parameter마다 forward 2번, backward 4번 정도의 연산이 듭니다.
{{< /eq >}}

## 2. 논문의 언어로: 두 논문의 다른 결론

**Kaplan et al. (2020)** 은 loss가 N, D, C에 대해 power law, 즉 log-log 그래프에서 **직선**을 따른다는 것을 보였습니다. 그리고 계산량이 늘면 주로 **모델을 키우라**고 권했습니다. 이 결론을 따라 GPT-3(175B), Gopher(280B) 같은 모델은 커졌지만, 학습 데이터는 300B token 근처에 머물렀습니다.

**Hoffmann et al. (2022)**, 이른바 Chinchilla 논문은 이것을 뒤집었습니다. 모델 크기가 두 배가 되면 **데이터도 두 배**로 늘려야 한다는 것입니다.

{{< eq tex="L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}" caption="Chinchilla 논문 식 (10)" >}}
E = 1.69 | 아무리 키워도 줄일 수 없는 loss. 언어 자체의 불확실성입니다.
A/N^{\alpha} | 모델이 **작아서** 생기는 오차. A = 406.4, α = 0.34.
B/D^{\beta} | 데이터가 **적어서** 생기는 오차. B = 410.7, β = 0.28.
{{< /eq >}}

Gopher와 Chinchilla에 직접 넣어 보면 차이가 보입니다.

| 모델 | N | D | 계산량 (6ND) | 식으로 예측한 loss |
|---|---|---|---|---|
| Gopher | 280B | 300B | 5.0 × 10²³ | 1.993 |
| **Chinchilla** | **70B** | **1.4T** | 5.9 × 10²³ | **1.937** |

비슷한 계산량으로 네 배 **작은** 모델이 더 낫습니다. 여기서 "parameter 하나당 token 20개"라는 유명한 어림값(1.4T / 70B)이 나왔습니다.

{{< widget name="scaling" >}}

{{< callout type="note" title="식과 어림값은 정확히 일치하지 않는다" >}}
위젯에서 확인할 수 있듯이, 공개된 상수로 최적점을 계산하면 20보다 큰 비율이 나옵니다. 이 식은 논문이 쓴 세 가지 추정 방법 중 하나일 뿐이고 상수도 반올림되어 있습니다. scaling law는 정밀한 자가 아니라 **방향을 알려주는 나침반**으로 보는 편이 안전합니다.
{{< /callout >}}

## 3. 지금 모델은 왜 Chinchilla를 따르지 않을까

Llama 3.1 8B는 약 15T token으로 학습했습니다. parameter당 **1,900개**가 넘습니다. "최적"의 거의 백 배입니다. 낭비일까요?

아닙니다. Chinchilla가 최소화한 것은 **학습 비용**뿐입니다. 모델은 한 번 학습하고 수억 번 사용합니다. 작은 모델을 "너무 오래" 학습하면 학습은 비효율적이지만, 쓸 때마다 싸고 빠릅니다. **학습 비용 + 평생의 추론 비용**을 함께 줄이면 답이 달라집니다.

MoE도 같은 계산 위에 있습니다. DeepSeek-V4-Pro는 전체 1.6T, 활성 49B parameter를 33T token으로 학습했습니다. 저장된 지식은 1.6T만큼, 계산 비용은 49B만큼입니다.

## 4. Pretraining 이후의 scaling

2024년 이후에는 scaling의 축이 늘었습니다.

- **Data quality**: 같은 token 수라도 걸러낸 데이터가 훨씬 낫습니다.
- **RL scaling**: 정답을 확인할 수 있는 문제를 많이 풀게 합니다([Reasoning · RL](/foundations/reasoning-rl/)).
- **Test-time compute**: 답하기 전에 더 오래 생각하게 합니다. 학습이 아니라 **사용할 때** 계산을 늘리는 방법입니다.

{{< callout type="attack" title="작은 모델도 안전하지 않은 이유" >}}
scaling law는 "큰 모델이 더 똑똑하다"고 말하지만 "더 안전하다"고 말하지는 않습니다. 공격에도 scaling이 있습니다. [Many-shot jailbreaking](/papers/many-shot-jailbreaking/)의 성공률은 가짜 대화 수에 대해 **power law**를 따라 올라갑니다. loss 곡선과 똑같은 모양입니다.
{{< /callout >}}

```python
L = lambda N, D: 1.69 + 406.4 / N**.34 + 410.7 / D**.28
print(round(L(280e9, 300e9), 3), round(L(70e9, 1.4e12), 3))   # 1.993 1.937
```

## 정리: 다음에 볼 것

- 활성 parameter라는 개념: [MoE](/foundations/moe/)
- 계산량을 실제로 소화하는 기계: [GPU 구조](/foundations/gpu-architecture/)
