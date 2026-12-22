---
title: "Flow Matching for Generative Modeling"
title_ko: "모르는 평균을 배우는 법 — Flow Matching"
date: 2026-12-22
kind: theory
field: "Generative models"
arxiv: "2210.02747"
authors: "Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, Matt Le"
venue: "ICLR 2023"
year: 2022
status: done
difficulty: 4
targets: []
keywords: ["flow matching", "continuous normalizing flow", "conditional probability path", "optimal transport", "ODE"]
contribution: "계산할 수 없는 marginal velocity 대신 sample 하나에 대한 간단한 정답으로 학습해도 gradient가 똑같다는 것을 증명했습니다. ODE를 풀지 않고 continuous normalizing flow를 학습할 수 있게 되었습니다."
models: []
foundations: [flow-matching, diffusion, meanflow]
concepts: []
description: "Flow Matching 논문의 정리 세 개를 숫자 예시로 풀고, diffusion path와 optimal transport path의 차이를 직접 계산합니다."
tldr: "noise를 데이터로 옮기는 velocity field를 배우고 싶지만 정답을 계산할 수 없습니다. 이 논문은 **데이터 하나만 고정한 쉬운 문제**로 바꿔도 gradient가 똑같다는 것을 증명했습니다. 직선 경로(OT path)를 쓰면 CIFAR-10에서 diffusion보다 적은 계산으로 더 좋은 FID를 얻었습니다."
links:
  - { name: "공식 라이브러리", url: "https://github.com/facebookresearch/flow_matching" }
code:
  repo: "facebookresearch/flow_matching"
  license: "CC BY-NC 4.0"
  branch: "8305e05f91af59c13147f9401ac633eb2c043137"
  files:
    - { path: "flow_matching/path/affine.py", fn: "AffineProbPath", line: 74, what: "x_t = α_t x_1 + σ_t x_0 꼴의 모든 경로를 다루는 부모 class." }
    - { path: "flow_matching/path/affine.py", fn: "CondOTProbPath", line: 309, what: "논문의 optimal transport path. 직선입니다." }
    - { path: "flow_matching/solver/ode_solver.py", fn: "ODESolver.sample", line: 285, what: "학습한 velocity를 따라 sample을 만드는 부분." }
  reimpl: true
tags: [generative, flow-matching, ode]
---

{{< pass >}}

## 세 줄 요약
{{< tldr >}}
1. **문제**: noise를 데이터로 흘려보내는 모델(CNF)은 강력하지만, 학습할 때마다 미분방정식을 풀어야 해서 크게 키울 수 없었다.
2. **방법**: velocity field를 **직접 회귀**한다. 데이터 하나를 고정한 conditional velocity를 정답으로 써도 원래 문제와 gradient가 같다.
3. **결과**: 직선에 가까운 OT path가 diffusion path보다 학습도 생성도 빠르다. CIFAR-10에서 FID 6.35를 142번 계산으로 얻었다(DDPM은 7.48, 274번).
{{< /tldr >}}

## 이 논문 이전에는

**Continuous Normalizing Flow(CNF)** 는 "각 지점의 화살표를 따라 점을 옮긴다"는 우아한 모델입니다. 하지만 학습하려면 점을 끝까지 흘려보낸 뒤 결과를 비교해야 했습니다. 매 학습 step마다 미분방정식을 푸는 것이라 너무 느렸습니다.

Diffusion은 이 문제를 피했습니다. noise를 섞는 과정을 먼저 정하고, 섞인 noise를 맞히게 했습니다. 대신 **경로가 diffusion 과정이 정한 곡선으로 고정**되었습니다.

이 논문의 질문은 이것입니다. 경로를 마음대로 고르면서도 diffusion처럼 쉽게 학습할 수는 없을까?

{{< callout type="note" title="시간 방향에 주의" >}}
이 논문은 **t = 0이 noise, t = 1이 데이터**이고 데이터를 x₁로 씁니다. [기초 페이지](/foundations/flow-matching/)와 MeanFlow는 반대입니다. 이 노트에서는 논문의 표기를 따릅니다.
{{< /callout >}}

## 핵심 아이디어

{{< analogy title="반 평균을 몰라도 평균을 맞힐 수 있다" >}}
선생님이 "우리 반 평균 키를 맞혀 봐"라고 합니다. 평균은 모릅니다. 대신 매번 학생 한 명을 무작위로 데려와 키를 재고, 내 추측을 그쪽으로 조금씩 옮깁니다. 수없이 반복하면 내 추측은 **저절로 평균에 도착**합니다.

Flow matching도 같습니다. 평균 velocity는 계산할 수 없지만, 데이터 하나하나의 velocity는 쉽습니다. 그것만 보여줘도 모델은 평균을 배웁니다.
{{< /analogy >}}

## 방법 — 논문 따라 읽기

### Theorem 1 — 쉬운 조각을 모으면 전체가 된다

데이터 하나 x₁로 향하는 경로 p_t(x|x₁)과 그 velocity u_t(x|x₁)을 정합니다. 이것들을 모든 데이터에 대해 **확률로 가중 평균**하면, 그 결과가 정확히 전체 분포를 옮기는 velocity가 됩니다.

{{< eq tex="u_t(x) = \int u_t(x|x_1)\,\frac{p_t(x|x_1)\,q(x_1)}{p_t(x)}\,dx_1" caption="논문 식 (8)" >}}
u_t(x|x_1) | 데이터 x₁만 있는 세계에서의 velocity. 식으로 바로 구할 수 있습니다.
\frac{p_t(x|x_1)q(x_1)}{p_t(x)} | "지금 x에 있다면 x₁로 가는 중일 확률". 가까운 데이터일수록 큽니다.
{{< /eq >}}

### Theorem 2 — 두 loss의 gradient가 같다

{{< eq tex="\nabla_\theta \mathcal{L}_{\mathrm{FM}}(\theta) = \nabla_\theta \mathcal{L}_{\mathrm{CFM}}(\theta)" >}}
\mathcal{L}_{\mathrm{FM}} | 진짜 목표. 평균 velocity와의 차이. 계산할 수 없습니다.
\mathcal{L}_{\mathrm{CFM}} | 쉬운 목표. sample 하나의 velocity와의 차이. 뺄셈이면 됩니다.
{{< /eq >}}

두 loss의 **값**은 다릅니다. CFM은 아무리 잘 배워도 0이 되지 않습니다. 정답이 매번 다르기 때문입니다. 하지만 θ와 관계없는 상수만큼만 다르므로 **배우는 방향**은 완전히 같습니다. 학습 중에 loss가 0으로 가지 않는다고 걱정하지 않아도 되는 이유입니다.

### Theorem 3 — 경로 고르기

Gaussian 경로 $p_t(x|x_1) = \mathcal{N}(\mu_t, \sigma_t^2 I)$라면 velocity가 식으로 바로 나옵니다. 논문은 두 가지를 비교합니다.

| | Diffusion path | **Optimal Transport path** |
|---|---|---|
| 평균과 표준편차 | 곡선으로 변함 | **직선**: μ = t·x₁, σ = 1 − (1−σ_min)t |
| 방향 | 시간에 따라 바뀜 | 시간이 지나도 **일정** |
| 학습할 함수 | 더 복잡함 | 더 단순함 |

{{< widget name="flow-field" mode="forward" >}}

{{< callout type="note" title="'Optimal Transport'라는 이름" >}}
OT는 **데이터 하나에 대한** 경로가 최적이라는 뜻입니다. 전체를 평균한 marginal 경로까지 최적이라는 뜻은 아닙니다. 실제로 평균을 내면 길이 휘어집니다. 이 휘어짐을 다루는 것이 rectified flow와 [MeanFlow](/papers/meanflow/)입니다.
{{< /callout >}}

## 실험 결과

Table 1의 CIFAR-10 결과입니다. NFE는 sample 하나를 만들 때 모델을 부른 횟수입니다.

| 방법 | NLL ↓ | FID ↓ | NFE ↓ |
|---|---|---|---|
| DDPM | 3.12 | 7.48 | 274 |
| Score matching | 3.16 | 19.94 | 242 |
| ScoreFlow | 3.09 | 20.78 | 428 |
| Flow matching + diffusion path | 3.10 | 8.06 | 183 |
| **Flow matching + OT path** | **2.99** | **6.35** | **142** |

네 번째 줄이 흥미롭습니다. **경로는 diffusion과 같은데 학습 방법만** flow matching으로 바꿔도 필요한 계산이 줄었습니다. 마지막 줄은 경로까지 직선으로 바꾼 결과입니다.

## 코드로 읽기

{{< codenote repo="facebookresearch/flow_matching" path="flow_matching/path/affine.py" fn="AffineProbPath" line="74" branch="8305e05f91af59c13147f9401ac633eb2c043137" >}}
`sample`(L128)이 x_t와 정답 velocity를 함께 돌려줍니다. 경로를 바꾸고 싶으면 scheduler만 바꾸면 되도록 설계했습니다. 논문의 "경로와 학습 방법을 분리한다"는 생각이 class 구조에 그대로 드러납니다.
{{< /codenote >}}

Theorem 2를 눈으로 확인하는 실험입니다. 정답이 +3과 −1로 엇갈려도 평균인 +1을 배웁니다.

```python
import numpy as np
rng = np.random.default_rng(0)
theta = 0.0
for _ in range(20000):
    target = rng.choice([3., -1.])          # 매번 다른 conditional velocity
    theta -= 0.01 * 2 * (theta - target)    # 제곱 오차의 gradient
print(round(theta, 1))                      # 1.0 근처를 오감 → marginal velocity
```

## 한계와 이후 연구

- **여전히 여러 번 불러야 합니다.** 142번은 274번보다 낫지만 실시간에는 멉니다.
- **Rectified Flow**가 거의 같은 시기에 같은 직선 경로를 제안했고, 길을 다시 펴는 reflow를 더했습니다.
- **Stable Diffusion 3, FLUX** 같은 이미지 모델과 여러 영상·음성 모델이 이 방식을 채택했습니다.

## 2026년 모델에서의 흔적

이미지, 영상, 음성, 로봇의 행동 생성까지 flow matching이 기본 선택이 되었습니다. 다음 단계의 관심은 "더 적은 step"이고, 그 대표가 [MeanFlow](/papers/meanflow/)입니다.

## 남은 질문

{{< callout type="question" title="평균을 배운다는 것의 의미" >}}
모델이 배우는 것은 데이터 하나하나가 아니라 **평균 velocity**입니다. 그렇다면 특정 학습 이미지를 외우는 일은 왜 생길까요? 어떤 데이터가 다른 데이터와 멀리 떨어져 홀로 있을 때, 그 주변의 "평균"은 무엇일지 생각해 보세요.
{{< /callout >}}
