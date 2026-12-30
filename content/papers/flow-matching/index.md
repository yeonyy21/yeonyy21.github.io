---
title: "Flow Matching for Generative Modeling"
title_ko: "Flow Matching, 모르는 평균을 배우는 방법"
nav: "Flow Matching"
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
description: "정답을 계산할 수 없는 문제를 뺄셈 한 번으로 바꾼 논문입니다. 정리 세 개를 숫자로 풀고 직선 경로의 효과를 봅니다."
terms: [flow-matching, velocity-field, diffusion, loss, gradient]
tldr: "noise를 데이터로 옮기는 물살을 배우고 싶은데 정답을 계산할 수 없습니다. 데이터 하나만 고정한 쉬운 문제로 바꿔도 배우는 방향이 똑같다는 것을 증명했습니다."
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

선생님이 반 평균 키를 맞혀 보라고 합니다. 평균은 모릅니다. 대신 매번 학생 한 명을 아무나 데려와 키를 재고, 내 추측을 그쪽으로 조금 옮깁니다. 수없이 되풀이하면 추측이 저절로 평균에 가 있습니다.

Flow Matching 논문의 증명이 이 이야기와 같습니다. 그림을 만드는 모델은 아무 뜻 없는 noise에서 출발해 조금씩 움직여 그림에 도착합니다. 지점마다 어느 쪽으로 가야 하는지 알려 주는 화살표가 물살입니다. 이 물살을 배우고 싶은데, 정답인 평균 속도는 데이터 전체를 훑어야 나와서 계산할 수 없습니다. 데이터 하나하나로 향하는 속도는 쉽습니다. 그것만 보여 줘도 모델은 평균을 배웁니다.

그전에도 화살표를 따라 점을 옮기는 모델(CNF)이 있었지만, 학습할 때마다 미분방정식을 풀어야 해서 크게 키울 수 없었습니다. diffusion은 이 문제를 피하는 대신 길의 모양이 정해져 있었습니다. 이 논문 덕분에 길을 마음대로 고르면서도 쉽게 학습하게 됐습니다.

이 논문은 t = 0이 noise, t = 1이 데이터이고 데이터를 x₁로 적습니다. [기초 글](/foundations/flow-matching/)과 MeanFlow는 반대이니 부호를 볼 때 주의하세요. 여기서는 논문의 표기를 따릅니다.

## 쉬운 조각을 모으면 전체가 된다

첫 번째 정리입니다. 데이터 하나로 향하는 물살을 정하고, 모든 데이터에 대해 확률로 무게를 둬서 평균 내면 정확히 전체를 옮기는 물살이 됩니다.

{{< eq tex="u_t(x) = \int u_t(x|x_1)\,\frac{p_t(x|x_1)\,q(x_1)}{p_t(x)}\,dx_1" caption="논문 식 (8)" >}}
u_t(x|x_1) | 데이터 x₁만 있는 세계에서의 velocity. 식으로 바로 구할 수 있습니다.
\frac{p_t(x|x_1)q(x_1)}{p_t(x)} | "지금 x에 있다면 x₁로 가는 중일 확률". 가까운 데이터일수록 큽니다.
{{< /eq >}}

∫은 모든 데이터에 대해 더하라는 기호입니다. 지금 있는 자리에서 가까운 그림이 고양이 80%, 강아지 20%라면 고양이 쪽 화살표에 0.8, 강아지 쪽 화살표에 0.2를 곱해 더한다는 뜻입니다.

## 배우는 방향이 똑같다

두 번째 정리가 이 논문의 중심입니다.

{{< eq tex="\nabla_\theta \mathcal{L}_{\mathrm{FM}}(\theta) = \nabla_\theta \mathcal{L}_{\mathrm{CFM}}(\theta)" >}}
\mathcal{L}_{\mathrm{FM}} | 진짜 목표. 평균 velocity와의 차이. 계산할 수 없습니다.
\mathcal{L}_{\mathrm{CFM}} | 쉬운 목표. sample 하나의 velocity와의 차이. 뺄셈이면 됩니다.
{{< /eq >}}

∇는 gradient를 뜻합니다. 모델의 숫자를 어느 쪽으로 고칠지 가리키는 방향입니다. 식은 왼쪽의 어려운 목표로 배우든 오른쪽의 쉬운 목표로 배우든 고치는 방향이 같다고 말합니다. 그러니 쉬운 쪽으로 배우면 됩니다.

두 loss의 값은 다릅니다. 쉬운 쪽(CFM)은 정답이 매번 달라서 아무리 잘 배워도 0이 되지 않습니다. 하지만 그 차이는 모델과 관계없는 상수라서 배우는 방향은 완전히 같습니다. 학습 중에 loss가 0으로 가지 않아도 걱정하지 않아도 됩니다.

## 어떤 길로 갈까

길의 모양을 정하면 속도가 식으로 나옵니다. 논문은 두 가지를 비교했습니다.

| | Diffusion path | Optimal Transport path |
|---|---|---|
| 평균과 표준편차 | 곡선으로 변함 | 직선: μ = t·x₁, σ = 1 − (1−σ_min)t |
| 방향 | 시간에 따라 바뀜 | 시간이 지나도 일정 |
| 학습할 함수 | 더 복잡함 | 더 단순함 |

{{< widget name="flow-field" mode="forward" >}}

Optimal Transport라는 이름은 데이터 하나로 가는 길이 최적이라는 뜻입니다. 모든 길을 평균 내면 다시 휘어집니다. 이 휘어짐을 다루는 방법이 rectified flow와 [MeanFlow](/papers/meanflow/)입니다.

## 결과

CIFAR-10이라는 작은 사진 모음에서 나온 값입니다. NLL은 진짜 사진을 얼마나 있을 법하다고 보는지, FID는 만든 이미지가 진짜 이미지와 얼마나 다른지, NFE는 이미지 한 장을 만들 때 모델을 부른 횟수를 뜻합니다. 셋 다 낮을수록 좋습니다.

| 방법 | NLL ↓ | FID ↓ | NFE ↓ |
|---|---|---|---|
| DDPM | 3.12 | 7.48 | 274 |
| Score matching | 3.16 | 19.94 | 242 |
| ScoreFlow | 3.09 | 20.78 | 428 |
| Flow matching + diffusion path | 3.10 | 8.06 | 183 |
| Flow matching + OT path | 2.99 | 6.35 | 142 |

네 번째 줄을 보세요. 길은 diffusion과 같은데 학습 방법만 바꿔도 필요한 계산이 줄었습니다. 마지막 줄은 길까지 직선으로 바꾼 결과입니다.

## 코드로 읽기

{{< codenote repo="facebookresearch/flow_matching" path="flow_matching/path/affine.py" fn="AffineProbPath" line="74" branch="8305e05f91af59c13147f9401ac633eb2c043137" >}}
`sample`(L128)이 x_t와 정답 velocity를 함께 돌려줍니다. 경로를 바꾸고 싶으면 scheduler만 바꾸면 되도록 설계했습니다. 논문의 "경로와 학습 방법을 분리한다"는 생각이 class 구조에 그대로 드러납니다.
{{< /codenote >}}

두 번째 정리는 직접 돌려 보면 바로 믿게 됩니다. 정답이 +3과 −1로 엇갈려도 가운데인 +1을 배웁니다.

```python
import numpy as np
rng = np.random.default_rng(0)
theta = 0.0
for _ in range(20000):
    target = rng.choice([3., -1.])          # 매번 다른 conditional velocity
    theta -= 0.01 * 2 * (theta - target)    # 제곱 오차의 gradient
print(round(theta, 1))                      # 1.0 근처를 오감 → marginal velocity
```

## 그 뒤로

142번은 274번보다 낫지만 실시간으로 쓰기에는 아직 느립니다. 같은 시기에 나온 Rectified Flow가 길을 다시 펴는 방법을 더했고, Stable Diffusion 3와 FLUX가 이 방식을 받아들였습니다. 이제 관심은 걸음 수를 줄이는 쪽으로 옮겨 갔습니다. 한 걸음까지 줄인 논문이 [MeanFlow](/papers/meanflow/)입니다.

모델이 배우는 것이 평균이라면 학습 이미지를 그대로 외우는 일은 왜 생길까요? 다른 데이터와 멀리 떨어져 홀로 있는 이미지를 떠올려 보세요. 그 근처에서는 평균을 내도 그 이미지 하나뿐입니다. 드문 데이터일수록 외우기 쉽고, 그만큼 유출되기도 쉽습니다.
