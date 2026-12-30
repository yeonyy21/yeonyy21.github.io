---
title: "Flow matching, 물살을 따라 noise에서 그림으로"
linkTitle: "Flow matching"
description: "지점마다 어느 쪽으로 흘러갈지를 배우는 생성 모델입니다. 뺄셈 한 번으로 만든 정답이 왜 통하는지 숫자로 확인합니다."
terms: [diffusion, vector, loss, distillation]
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

산꼭대기에 나뭇잎을 아무 데나 뿌려도 물살을 타면 마을까지 내려옵니다. 나뭇잎은 목적지를 몰라도 됩니다. 지점마다 물이 어느 쪽으로 흐르는지만 정해져 있으면 됩니다.

flow matching은 noise를 나뭇잎처럼 띄워 데이터까지 흘려보내는 생성 모델입니다. 모델이 배우는 것은 각 지점, 각 시각의 물살(velocity)입니다. [diffusion](/foundations/diffusion/)보다 식이 간단하고 길이 곧아서 Stable Diffusion 3와 FLUX가 이 방법을 씁니다.

velocity는 속도입니다. 얼마나 빠른지와 어느 쪽으로 가는지를 함께 담은 화살표라고 생각하면 됩니다. 지도 위의 모든 지점에 화살표가 하나씩 그려져 있고, 나뭇잎은 그때그때 발밑의 화살표를 따라갑니다.

## 길을 정하고 속도 구하기

데이터 x와 noise ε을 하나씩 뽑아 직선으로 잇습니다.

{{< eq tex="z_t = (1-t)\,x + t\,\epsilon, \qquad v_t = \frac{dz_t}{dt} = \epsilon - x" >}}
z_t | 시각 t의 위치. t = 0이면 데이터, t = 1이면 noise입니다.
v_t | conditional velocity. 직선이므로 어디서나 똑같습니다.
{{< /eq >}}

t는 0에서 1까지 가는 시계입니다. t = 0.25라면 데이터를 75%, noise를 25% 섞은 자리에 있습니다. 두 번째 식의 $dz_t/dt$는 시계가 흐를 때 위치가 얼마나 빨리 바뀌는지, 곧 속도입니다. 직선 위를 일정하게 움직이니 속도는 도착점에서 출발점을 뺀 값이고 언제나 같습니다.

x = 2, ε = −1, t = 0.25를 넣어 보면 위치는 0.75 × 2 + 0.25 × (−1) = 1.25이고 속도는 −1 − 2 = −3입니다. 1.25에서 0.25만큼 거슬러 가면 1.25 − 0.25 × (−3) = 2, 정확히 데이터로 돌아옵니다.

논문마다 시간의 방향이 다르니 주의하세요. 이 블로그는 MeanFlow 논문처럼 t = 0이 데이터이고 t = 1이 noise입니다. Lipman et al.과 Meta의 `flow_matching` 라이브러리는 반대입니다. 코드를 읽다가 부호가 뒤집혀 보이면 이것부터 확인하면 됩니다.

## 길이 서로 엇갈릴 때

한 지점을 지나는 직선은 여럿입니다. 어떤 길은 왼쪽으로, 어떤 길은 오른쪽으로 가라고 합니다.

{{< fig src="/img/papers/meanflow-flows.webp" cite="Geng et al., Mean Flows for One-step Generative Modeling (2025)" paper="2505.13447" n="Figure 2" license="CC BY 4.0" >}}
왼쪽은 conditional flow입니다. 같은 z_t가 여러 (x, ε)에서 나올 수 있어서 속도가 제각각입니다. 오른쪽은 이것을 평균한 marginal flow이고, 모델이 실제로 배우는 대상입니다.
{{< /fig >}}

갈림길에 선 사람에게 열 명이 저마다 다른 방향을 가리키는 상황입니다. 이럴 때 모델이 배워야 할 답은 그 지점을 지나는 모든 길의 평균입니다. 아래 식의 $\mathbb{E}$가 평균을 뜻합니다.

{{< eq tex="v(z_t, t) \triangleq \mathbb{E}_{p_t(v_t|z_t)}[v_t]" caption="MeanFlow 논문의 표기" >}}
v(z_t, t) | 지점과 시각만으로 정해지는 하나의 화살표. 물살의 지도입니다.
\mathbb{E}[\cdot] | z_t를 지나는 모든 길에 대한 평균.
{{< /eq >}}

이 평균을 직접 구하려면 데이터 전체를 매번 훑어야 해서 불가능합니다. 다행히 평균을 몰라도 됩니다. 길 하나하나의 정답 ε − x로 학습하면 모델이 저절로 평균을 배웁니다.

{{< eq tex="\mathcal{L}_{\mathrm{CFM}}(\theta) = \mathbb{E}_{t,\,x,\,\epsilon}\,\big\|v_\theta(z_t, t) - (\epsilon - x)\big\|^2" >}}
\epsilon - x | 정답. 뺄셈 한 번이면 됩니다.
v_\theta(z_t, t) | 모델의 예측.
{{< /eq >}}

제곱 오차의 성질 때문입니다. 정답이 어떤 때는 +3이고 어떤 때는 −1이라고 합시다. 언제나 3이라고 답하면 한 번은 맞지만 다른 한 번은 4만큼 틀려서 벌점이 16입니다. 가운데인 +1이라고 답하면 두 번 모두 2만큼 틀려서 벌점이 4 + 4 = 8입니다. 벌점을 가장 작게 만들다 보면 저절로 평균을 답하게 됩니다.

## 물살을 따라가기

만들 때는 noise에서 시작해 물살 방향으로 조금씩 움직입니다. 발밑의 화살표를 보고 한 걸음, 다시 보고 한 걸음 가는 방법입니다. Euler method라고 부르는 가장 단순한 계산법입니다.

{{< eq tex="z_{t-\Delta t} = z_t - \Delta t\cdot v_\theta(z_t, t)" >}}
\Delta t | 한 걸음의 크기. 10번에 나눠 간다면 0.1.
{{< /eq >}}

{{< widget name="flow-field" mode="fm" >}}

그림에서 step을 1로 바꿔 보세요. 모든 점이 데이터의 평균으로 모입니다. 길 하나하나는 직선이지만 평균을 낸 물살을 따라간 길은 휘어 있어서, 걸음이 크면 길을 벗어납니다. diffusion에서 본 뿌연 회색이 이렇게 생깁니다.

Rectified flow는 이 길을 폅니다. 한 번 학습한 모델로 noise와 결과의 쌍을 만들고, 그 쌍으로 다시 학습합니다. 이 쌍들의 길은 덜 엇갈려서 더 곧아집니다.

## Diffusion과 비교하면

| | Diffusion (DDPM) | Flow matching |
|---|---|---|
| 맞히는 것 | 섞인 noise ε | 속도 ε − x |
| 섞는 비율 | √ᾱ, √(1−ᾱ) | 1−t, t |
| 생성 과정 | 매번 noise를 조금 다시 섞음. 같은 출발점에서도 결과가 달라짐 | 정해진 물살을 따라감(ODE). 출발점이 같으면 결과도 같음 |
| step 수 | 원래 1,000 | 보통 수십 |

둘은 친척입니다. 위치와 시각을 알면 noise, 데이터, 속도 가운데 하나에서 나머지를 계산할 수 있습니다. 섞는 비율과 loss의 비중이 다를 뿐입니다.

{{< codenote repo="facebookresearch/flow_matching" path="flow_matching/path/affine.py" fn="CondOTProbPath" line="309" branch="8305e05f91af59c13147f9401ac633eb2c043137" >}}
부모 class인 `AffineProbPath`(L74)에는 `target_to_velocity`, `epsilon_to_velocity`, `velocity_to_target` 같은 변환 함수가 모여 있습니다. 위에서 말한 "하나를 알면 나머지를 안다"가 코드로 정리된 곳입니다.
{{< /codenote >}}

데이터가 −1과 1, 두 점뿐인 1차원 세계에서는 정확한 물살을 식으로 구할 수 있습니다.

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

한 번에 가면 0에 도착합니다. 데이터가 하나도 없는 자리입니다. 네 번만 나눠 가도 1에 거의 닿습니다.

이렇게 길이 정해져 있으면 거꾸로도 갈 수 있습니다. 완성된 그림을 되돌려 시작 noise를 찾아내는 방법이 watermark를 확인하고 어느 모델이 만든 그림인지 추적하는 데 쓰입니다.

한 걸음에 정확히 도착하는 방법은 [MeanFlow](/foundations/meanflow/)에서 이어집니다.
