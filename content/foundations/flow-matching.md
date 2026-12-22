---
title: "Flow Matching — noise에서 데이터로 가는 바람의 지도"
linkTitle: "Flow Matching"
description: "Velocity field를 배우는 생성 모델. 'noise에서 데이터를 뺀 방향'이라는 한 줄짜리 정답이 왜 통하는지 직접 확인합니다."
weight: 91
stage: 9
icon: "🌊"
components: []
widgets: [flow-field]
models: []
refs:
  papers:
    - { t: "Flow Matching for Generative Modeling", who: "Lipman et al.", y: 2022, arxiv: "2210.02747", note: "conditional flow matching을 정립한 논문." }
    - { t: "Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow", who: "Liu et al.", y: 2022, arxiv: "2209.03003", note: "길을 곧게 펴는 reflow까지." }
    - { t: "Mean Flows for One-step Generative Modeling", who: "Geng et al.", y: 2025, arxiv: "2505.13447", note: "이 페이지의 그림과 표기를 가져온 논문." }
  code:
    - { repo: "facebookresearch/flow_matching", ref: "8305e05f91af59c13147f9401ac633eb2c043137", path: "flow_matching/path/affine.py", line: 309, fn: "CondOTProbPath", what: "Meta의 공식 라이브러리. 직선 경로를 만드는 class." }
---

**Flow matching은 공간의 모든 지점에 "여기서는 이쪽으로 흘러가라"는 화살표를 그려 두고, noise를 그 흐름에 띄워 데이터까지 보내는 생성 모델입니다.** 이 화살표의 지도를 **velocity field**라고 합니다. diffusion보다 수식이 간단하고 길이 곧아서, Stable Diffusion 3와 FLUX를 비롯한 최신 이미지 생성 모델의 기본이 되었습니다.

## 1. 쉬운 비유: 강물에 띄운 나뭇잎

{{< analogy title="나뭇잎은 물살만 따라간다" >}}
산꼭대기(noise)에 나뭇잎을 아무 데나 뿌립니다. 각 지점의 물살을 알고 있다면, 나뭇잎은 물살만 따라가도 마을(데이터)에 도착합니다. 어디로 가야 하는지 나뭇잎이 알 필요는 없습니다.

우리가 배울 것은 **각 지점, 각 시각의 물살** 하나뿐입니다.
{{< /analogy >}}

## 2. 길을 정하고, 속도를 구하기

데이터 x와 noise ε을 하나씩 뽑아 **직선**으로 잇습니다.

{{< eq tex="z_t = (1-t)\,x + t\,\epsilon, \qquad v_t = \frac{dz_t}{dt} = \epsilon - x" >}}
z_t | 시각 t의 위치. t = 0이면 데이터, t = 1이면 noise입니다.
v_t | **conditional velocity**. 직선이므로 어디서나 똑같습니다.
{{< /eq >}}

숫자를 넣어 보겠습니다. x = 2, ε = −1, t = 0.25라면

- 위치: z = 0.75 × 2 + 0.25 × (−1) = **1.25**
- 속도: v = −1 − 2 = **−3**
- 되돌아가기: 1.25 − 0.25 × (−3) = **2**. 정확히 데이터로 돌아옵니다.

{{< callout type="note" title="논문마다 시간의 방향이 다르다" >}}
이 블로그는 MeanFlow 논문처럼 **t = 0이 데이터, t = 1이 noise**입니다. Lipman et al.과 Meta의 `flow_matching` 라이브러리는 반대로 t = 0이 noise입니다. 코드를 읽을 때 부호가 뒤집혀 보이면 이것부터 확인하세요.
{{< /callout >}}

## 3. 핵심 질문: 길이 서로 교차하면?

어떤 지점 z를 지나는 직선은 하나가 아닙니다. 서로 다른 (x, ε) 쌍의 길이 같은 자리에서 만납니다. 하나는 왼쪽으로, 하나는 오른쪽으로 가라고 합니다. 모델은 무엇을 배워야 할까요?

{{< fig src="/img/papers/meanflow-flows.webp" cite="Geng et al., Mean Flows for One-step Generative Modeling (2025)" paper="2505.13447" n="Figure 2" license="CC BY 4.0" >}}
왼쪽은 conditional flow입니다. 같은 z_t가 여러 (x, ε)에서 나올 수 있어서 속도가 제각각입니다. 오른쪽은 이것을 평균한 marginal flow이고, 모델이 실제로 배우는 대상입니다.
{{< /fig >}}

답은 **평균**입니다. 그 지점을 지나는 모든 길의 속도를 평균한 것을 **marginal velocity**라고 합니다.

{{< eq tex="v(z_t, t) \triangleq \mathbb{E}_{p_t(v_t|z_t)}[v_t]" caption="MeanFlow 논문의 표기" >}}
v(z_t, t) | 지점과 시각만으로 정해지는 하나의 화살표. 물살의 지도입니다.
\mathbb{E}[\cdot] | z_t를 지나는 모든 길에 대한 평균.
{{< /eq >}}

문제는 이 평균을 직접 계산할 수 없다는 것입니다. 이미지 데이터 전체를 매번 훑어야 합니다. Flow matching의 가장 중요한 결과가 여기서 나옵니다. **평균을 몰라도, 하나하나의 정답 ε − x로 학습하면 저절로 평균을 배운다.**

{{< eq tex="\mathcal{L}_{\mathrm{CFM}}(\theta) = \mathbb{E}_{t,\,x,\,\epsilon}\,\big\|v_\theta(z_t, t) - (\epsilon - x)\big\|^2" >}}
\epsilon - x | 정답. 뺄셈 한 번이면 됩니다.
v_\theta(z_t, t) | 모델의 예측.
{{< /eq >}}

이유는 제곱 오차의 성질입니다. 정답이 어떤 때는 +3, 어떤 때는 −1이라면, 제곱 오차를 가장 작게 만드는 하나의 답은 **평균 +1**입니다. 모델은 애쓰지 않아도 평균을 배웁니다.

## 4. 생성: 물살을 따라가기

noise에서 시작해 화살표 방향으로 조금씩 움직입니다. 이것을 **Euler method**라고 합니다.

{{< eq tex="z_{t-\Delta t} = z_t - \Delta t\cdot v_\theta(z_t, t)" >}}
\Delta t | 한 걸음의 크기. 10번에 나눠 간다면 0.1.
{{< /eq >}}

{{< widget name="flow-field" mode="fm" >}}

위젯에서 꼭 볼 것이 있습니다. 데이터로 가는 길 하나하나는 직선이지만, **평균을 낸 물살을 따라간 길은 휘어집니다**. 그래서 걸음이 크면 길을 벗어나고, step이 1이면 모든 점이 데이터의 평균으로 모입니다. [Diffusion](/foundations/diffusion/)에서 본 "뿌연 회색"의 정체입니다.

**Rectified flow**는 이 길을 펴는 방법입니다. 한 번 학습한 모델로 (noise, 생성된 데이터) 쌍을 만들고 그 쌍으로 **다시 학습**합니다. 이 쌍들의 길은 서로 덜 교차하므로 더 곧아지고, 더 적은 step으로 갈 수 있습니다.

## 5. Diffusion과의 관계

| | Diffusion (DDPM) | Flow matching |
|---|---|---|
| 맞히는 것 | 섞인 noise ε | 속도 ε − x |
| 섞는 비율 | √ᾱ, √(1−ᾱ) | 1−t, t |
| 생성 과정 | 매번 noise를 조금 다시 섞음 | 정해진 물살을 따라감 (ODE) |
| step 수 | 원래 1,000 | 보통 수십 |

사실 둘은 친척입니다. z_t와 t를 알면 ε, x, v 중 하나에서 나머지를 계산할 수 있습니다. 섞는 비율과 loss의 weight가 다를 뿐, 같은 종류의 모델로 볼 수 있습니다.

{{< codenote repo="facebookresearch/flow_matching" path="flow_matching/path/affine.py" fn="CondOTProbPath" line="309" branch="8305e05f91af59c13147f9401ac633eb2c043137" >}}
부모 class인 `AffineProbPath`(L74)에는 `target_to_velocity`, `epsilon_to_velocity`, `velocity_to_target` 같은 변환 함수가 모여 있습니다. 위에서 말한 "하나를 알면 나머지를 안다"가 코드로 정리된 곳입니다.
{{< /codenote >}}

데이터가 −1과 1, 두 점뿐인 1차원 세계에서 직접 확인해 보겠습니다. 정확한 velocity를 식으로 구할 수 있습니다.

```python
import numpy as np
X = np.array([-1., 1.])
def v(z, t):                                    # 정확한 marginal velocity
    w = np.exp(-(z - (1 - t) * X)**2 / (2 * t * t)); w /= w.sum()
    return (z - (w * X).sum()) / t
for n in (1, 2, 4, 8):
    z = 0.3                                     # noise에서 출발
    for i in range(n): z -= v(z, 1 - i / n) / n
    print(n, round(z, 3))                       # 1 → 0.0,  2 → 0.291,  4 → 0.997,  8 → 1.0
```

step이 1이면 **0**에 도착합니다. 데이터가 하나도 없는 자리입니다. 4번만 나눠 가도 1에 거의 닿습니다.

{{< callout type="question" title="생각해 볼 질문" >}}
생성 과정이 정해진 물살(ODE)을 따라간다면, 완성된 그림에서 **거꾸로** 흘려보내 시작 noise를 복원할 수 있습니다. 이 성질은 watermark 확인에 쓰이지만, 반대로 "이 그림을 이 모델이 만들었는가"를 추적하는 데에도 쓰일 수 있습니다. 여러분이라면 어떻게 이용하고, 어떻게 막겠습니까?
{{< /callout >}}

## 정리: 다음에 볼 것

- 한 걸음에 정확히 도착하기: [MeanFlow](/foundations/meanflow/)
- noise를 맞히는 원래 방법: [Diffusion](/foundations/diffusion/)
