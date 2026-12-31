---
title: "Scaling law, 모델을 얼마나 크게 만들지 미리 계산하기"
linkTitle: "Scaling law"
description: "모델과 데이터를 키우면 실력이 얼마나 느는지 예측하는 규칙입니다. 유명한 두 논문의 결론이 달랐던 이유와, 지금 모델이 둘 다 따르지 않는 이유를 봅니다."
terms: [parameter, token, loss, pretraining, moe]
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

큰 모델 하나를 학습하는 데 수백억 원이 듭니다. 다 만들고 나서 별로라는 사실을 알게 되면 곤란합니다. 그래서 작은 모델 여러 개를 먼저 학습해 보고 큰 모델의 실력을 예측합니다. 이때 쓰는 규칙이 scaling law입니다.

시험공부에 빗대면 이런 문제입니다. 쓸 수 있는 에너지가 정해져 있을 때, 머리를 키우는 데 쓸지 문제집을 더 푸는 데 쓸지 나눠야 합니다. 머리만 크고 문제집을 한 권만 풀면 잠재력이 남고, 머리가 작으면 문제집을 천 권 풀어도 어느 순간 늘지 않습니다.

모델이 배우는 데 드는 계산량은 덧셈과 곱셈을 몇 번 하는지로 셉니다. 이 횟수를 FLOPs라고 부릅니다. 학습에 드는 계산량은 이렇게 어림합니다.

{{< eq tex="C \approx 6ND" >}}
C | 학습에 드는 총 계산량(FLOPs).
N | parameter 수. MoE라면 활성 parameter로 계산합니다.
D | 학습 token 수.
6 | token 하나에 parameter마다 forward 2번, backward 4번 정도의 연산이 듭니다.
{{< /eq >}}

Llama 3.1 8B로 계산해 보겠습니다. parameter가 80억 개이고 학습한 글이 15조 token이니 6 × 80억 × 15조, 약 7 × 10²³번입니다. 0이 23개 붙은 숫자라 감이 오지 않습니다. H100 GPU 한 대가 한순간도 쉬지 않고 최고 속도로 계산한다고 쳐도 23년쯤 걸립니다. 그래서 GPU 수천 대를 한꺼번에 씁니다.

## 결론이 달랐던 두 논문

Kaplan et al. (2020)은 모델이 얼마나 틀리는지를 나타내는 loss가 모델 크기와 데이터 양에 따라 매끄러운 곡선을 그린다는 것을 보였습니다. 곡선이 매끄러우니 작은 모델 몇 개로 앞부분을 그리면 큰 모델의 자리를 짐작할 수 있습니다. 이 논문은 계산할 여유가 생기면 주로 모델을 키우라고 했습니다. GPT-3(175B)와 Gopher(280B)가 이 조언대로 커졌지만 학습 데이터는 3천억 token 근처에 머물렀습니다. B는 10억이라 175B는 1,750억 개입니다.

2년 뒤 Hoffmann et al. (2022)이 이 결론을 뒤집었습니다. 모델을 두 배로 키우면 데이터도 두 배로 늘려야 한다고 했습니다. 논문에 나오는 모델 이름을 따서 Chinchilla 논문이라고 부릅니다.

{{< eq tex="L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}" caption="Chinchilla 논문 식 (10)" >}}
E = 1.69 | 아무리 키워도 줄일 수 없는 loss. 언어 자체의 불확실성입니다.
A/N^{\alpha} | 모델이 작아서 생기는 오차. A = 406.4, α = 0.34.
B/D^{\beta} | 데이터가 적어서 생기는 오차. B = 410.7, β = 0.28.
{{< /eq >}}

식은 틀리는 정도를 세 덩어리로 나눠 놓았습니다. 첫째는 누구도 못 맞히는 부분입니다. "오늘 점심은" 다음에 올 말은 사람도 정확히 맞힐 수 없습니다. 둘째는 모델이 작아서 틀리는 부분이고 N이 커지면 줄어듭니다. 셋째는 공부를 덜 해서 틀리는 부분이고 D가 커지면 줄어듭니다. 한쪽만 키우면 다른 쪽 덩어리가 그대로 남습니다.

두 모델의 숫자를 식에 넣어 보면 차이가 보입니다.

| 모델 | N | D | 계산량 (6ND) | 식으로 예측한 loss |
|---|---|---|---|---|
| Gopher | 280B | 300B | 5.0 × 10²³ | 1.993 |
| Chinchilla | 70B | 1.4T | 5.9 × 10²³ | 1.937 |

비슷한 계산량을 썼는데 네 배 작은 모델의 loss가 더 낮습니다. loss는 낮을수록 좋습니다. parameter 하나에 token 20개라는 유명한 어림값이 여기서 나왔습니다(1.4T ÷ 70B).

{{< widget name="scaling" >}}

그림에서 가장 좋은 지점을 찾아보면 20보다 큰 비율이 나옵니다. 위 식은 논문이 쓴 세 가지 방법 가운데 하나이고 상수도 반올림한 값이라 어림값과 정확히 맞지 않습니다. 정밀한 자로 쓰기보다 방향을 정하는 나침반으로 쓰는 편이 좋습니다.

## 지금 모델이 Chinchilla를 따르지 않는 이유

Llama 3.1 8B는 약 15조 token으로 학습했습니다. parameter 하나에 1,900개꼴이라 권장량의 거의 백 배입니다.

Chinchilla가 줄이려고 한 것은 학습 비용뿐입니다. 모델은 한 번 학습하고 수억 번 씁니다. 작은 모델을 오래 학습하면 학습할 때는 손해지만 쓸 때마다 싸고 빠릅니다. 평생 쓰는 비용까지 더하면 답이 달라집니다.

MoE도 같은 계산에서 나왔습니다. DeepSeek-V4-Pro는 지식을 1.6조 개의 parameter에 담지만 단어마다 490억 개만 계산합니다.

최근에는 다른 곳도 키웁니다. 같은 양이라도 잘 고른 데이터를 쓰고, 정답을 확인할 수 있는 문제를 많이 풀게 하고([Reasoning과 RL](/foundations/reasoning-rl/)), 답하기 전에 더 오래 생각하게 합니다. 마지막 방법은 학습할 때가 아니라 쓸 때 계산을 늘립니다.

## 공격도 규모를 탄다

모델이 커지면 똑똑해지지만 그만큼 안전해지지는 않습니다. [Many-shot jailbreaking](/papers/many-shot-jailbreaking/)은 모델이 위험한 질문에 답하는 가짜 대화를 잔뜩 붙여 거절을 무너뜨리는 공격입니다. 성공률이 가짜 대화의 수를 늘릴수록 loss 곡선과 똑같은 모양으로 올라갑니다. 공격하는 쪽도 규모를 키우면 결과를 예측합니다.

위 표의 숫자는 아래 코드로 확인됩니다.

```python
L = lambda N, D: 1.69 + 406.4 / N**.34 + 410.7 / D**.28
print(round(L(280e9, 300e9), 3), round(L(70e9, 1.4e12), 3))   # 1.993 1.937
```

이 많은 계산을 실제로 해내는 기계가 궁금하다면 [GPU 구조](/foundations/gpu-architecture/)로 넘어가세요.

자료를 늘릴 때 모델이 언제 외우기를 멈추고 이해하기 시작하는지는 [모델이 외우는 양 노트](/papers/model-memorization/)에서 다룹니다.
