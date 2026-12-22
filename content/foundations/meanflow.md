---
title: "MeanFlow — 단 한 걸음으로 그림을 완성하기"
linkTitle: "MeanFlow"
description: "순간 속도 대신 평균 속도를 배웁니다. MeanFlow identity를 고등학교 수준의 미분으로 유도하고 공식 코드의 JVP까지 읽습니다."
weight: 92
stage: 9
icon: "🎯"
components: []
widgets: [flow-field]
models: []
refs:
  papers:
    - { t: "Mean Flows for One-step Generative Modeling", who: "Geng et al.", y: 2025, arxiv: "2505.13447", note: "MeanFlow. 이 페이지의 기준 논문." }
    - { t: "Improved Mean Flows: On the Challenges of Fastforward Generative Models", who: "Geng et al.", y: 2025, arxiv: "2512.02012", note: "학습 목표와 guidance를 개선한 후속 논문." }
    - { t: "Flow Matching for Generative Modeling", who: "Lipman et al.", y: 2022, arxiv: "2210.02747", note: "먼저 읽으면 좋은 논문." }
  code:
    - { repo: "Gsunshine/py-meanflow", ref: "1f6d72d94247c8fdeb89489acca1a8007a6baf6c", path: "meanflow/models/meanflow.py", line: 36, fn: "forward_with_loss", what: "저자의 PyTorch 구현. 논문의 algorithm이 20줄로." }
    - { repo: "Gsunshine/meanflow", ref: "d70cb55d298ee03c53bf6da67bec281082e4e2d9", path: "meanflow.py", line: 1, fn: "MeanFlow (JAX)", what: "ImageNet 실험에 쓴 원본 JAX 코드." }
---

**MeanFlow는 "지금 어느 방향으로 가야 하나"가 아니라 "도착할 때까지 평균적으로 어느 방향으로 가야 하나"를 배웁니다. 평균 속도를 알면 한 걸음에 도착할 수 있습니다.** 모델을 수십 번 돌리던 이미지 생성을 **한 번**으로 줄인 방법입니다.

## 1. 쉬운 비유: 내비게이션의 두 가지 안내

{{< analogy title="순간 속도와 평균 속도" >}}
서울에서 부산까지 굽은 길로 갑니다.

- **순간 속도 v** = "지금 이 순간 차가 향한 방향". 출발할 때 동쪽을 보고 있다고 해서 계속 동쪽으로만 가면 바다에 빠집니다. 자주 확인하며 방향을 바꿔야 합니다.
- **평균 속도 u** = "부산까지의 **직선 방향**과 거리 ÷ 시간". 중간에 길이 어떻게 굽어 있든, 이것 하나만 알면 헬리콥터로 한 번에 갑니다.

Flow matching은 v를 배우고, MeanFlow는 u를 배웁니다.
{{< /analogy >}}

## 2. 평균 속도의 정의

{{< eq tex="u(z_t, r, t) \triangleq \frac{1}{t-r}\int_{r}^{t} v(z_\tau, \tau)\,d\tau" caption="MeanFlow 논문의 average velocity" >}}
u(z_t, r, t) | 시각 t에서 r까지 가는 동안의 **평균** 속도.
v(z_\tau, \tau) | [Flow matching](/foundations/flow-matching/)의 순간 속도.
(t-r)\,u | 실제로 이동한 거리(displacement).
{{< /eq >}}

{{< fig src="/img/papers/meanflow-meanflows.webp" cite="Geng et al., Mean Flows for One-step Generative Modeling (2025)" paper="2505.13447" n="Figure 3" license="CC BY 4.0" >}}
맨 왼쪽 그림이 핵심입니다. 순간 속도 v는 경로에 **접하는** 방향이고, 평균 속도 u는 출발점과 도착점을 **잇는** 방향입니다. 둘은 보통 다릅니다.
{{< /fig >}}

u를 완벽히 안다면 생성은 뺄셈 한 번입니다.

{{< eq tex="z_0 = z_1 - u(z_1, 0, 1), \qquad z_1 = \epsilon" >}}
z_1 | 순수한 noise.
u(z_1, 0, 1) | 시각 1에서 0까지, 전체 구간의 평균 속도.
{{< /eq >}}

{{< widget name="flow-field" mode="compare" >}}

[앞 페이지](/foundations/flow-matching/)의 1차원 예로도 확인해 보겠습니다. 데이터가 −1과 1이고 0.3에서 출발하면

| | 방향 | 한 걸음 뒤 |
|---|---|---|
| Flow matching, v(0.3, 1) | 0.3 | 0.3 − 0.3 = **0** (데이터가 없는 곳) |
| MeanFlow, u(0.3, 0, 1) | −0.7 | 0.3 + 0.7 = **1** (데이터) |

부호까지 반대입니다. 출발할 때의 물살은 가운데로 향하지만, 결국 도착하는 곳은 오른쪽이기 때문입니다.

## 3. 어떻게 배울까: MeanFlow identity

정의에는 적분이 있습니다. 학습할 때마다 적분을 계산하려면 모델을 여러 번 돌려야 하니 의미가 없습니다. 논문의 아이디어는 **적분을 미분으로 없애는 것**입니다.

**1단계.** 양변에 (t − r)을 곱합니다.

$$(t-r)\,u(z_t, r, t) = \int_r^t v(z_\tau, \tau)\,d\tau$$

**2단계.** t로 미분합니다. 왼쪽은 곱의 미분, 오른쪽은 적분을 미분했으니 안의 함수가 그대로 나옵니다.

$$u(z_t, r, t) + (t-r)\,\frac{d}{dt}u(z_t, r, t) = v(z_t, t)$$

**3단계.** 정리하면 끝입니다.

{{< eq tex="\boxed{\,u(z_t, r, t) = v(z_t, t) - (t-r)\,\frac{d}{dt}u(z_t, r, t)\,}" caption="MeanFlow identity" >}}
v(z_t, t) | 순간 속도. 학습할 때는 flow matching처럼 ε − x로 대신합니다.
(t-r)\,\frac{d}{dt}u | 휘어진 길에 대한 **보정**. r = t이면 사라지고 flow matching과 똑같아집니다.
{{< /eq >}}

적분이 사라졌습니다. 이 식의 오른쪽을 **정답**으로 삼아 왼쪽을 맞히게 하면 됩니다.

### d/dt는 어떻게 구하나: JVP

t가 변하면 z_t도 함께 움직입니다. 그래서 전체 변화는 두 가지의 합입니다.

{{< eq tex="\frac{d}{dt}u(z_t, r, t) = v(z_t, t)\,\partial_z u + \partial_t u" >}}
v\,\partial_z u | 위치가 v만큼 움직여서 생기는 변화.
\partial_t u | 시각이 흘러서 생기는 변화.
{{< /eq >}}

이것은 "입력을 (v, 0, 1) 방향으로 살짝 밀었을 때 출력이 얼마나 변하는가"와 같습니다. 이런 계산을 **JVP(Jacobian-Vector Product)** 라고 하고, forward 한 번과 비슷한 비용으로 구할 수 있습니다.

{{< codenote repo="Gsunshine/py-meanflow" path="meanflow/models/meanflow.py" fn="forward_with_loss" line="36" branch="1f6d72d94247c8fdeb89489acca1a8007a6baf6c" >}}
`(v, dtdt, drdt)`가 바로 미는 방향입니다. `dtdt`는 1, `drdt`는 0입니다. `.detach()`는 정답 쪽으로 gradient가 흐르지 않게 막습니다. 정답이 모델 자신을 포함하고 있으므로 꼭 필요합니다.
{{< /codenote >}}

```python
z = (1 - t) * x + t * e
v = e - x
# …
u_pred, dudt = torch.func.jvp(u_func, (z, t, r), (v, dtdt, drdt))

u_tgt = (v - (t - r) * dudt).detach()

loss = (u_pred - u_tgt)**2
```

생성 코드는 더 짧습니다. 정말로 모델을 한 번만 부릅니다.

```python
u = net(z_1, (t, t - r), aug_cond=None)
z_0 = z_1 - u
```

## 4. 얼마나 잘 될까

FID는 생성된 이미지와 진짜 이미지의 분포 차이로, **낮을수록** 좋습니다. ImageNet 256 × 256에서의 결과입니다. NFE는 모델을 부른 횟수입니다.

| 방법 | NFE | FID |
|---|---|---|
| IMM (이전의 one-step 방법) | 1 | 7.77 |
| **MeanFlow-XL/2** | **1** | **3.43** |
| MeanFlow-XL/2+ (더 오래 학습) | 2 | 2.20 |
| **improved MeanFlow (iMF)** | **1** | **1.72** |

{{< fig src="/img/papers/meanflow-fid.webp" cite="Geng et al., Mean Flows for One-step Generative Modeling (2025)" paper="2505.13447" n="Figure 1" license="CC BY 4.0" size="mid" >}}
한 번에 만드는 방법들의 비교. 처음부터 학습했고, 이미 학습된 큰 모델을 따라 하는 distillation을 쓰지 않았다는 점이 중요합니다.
{{< /fig >}}

학습할 때의 작은 요령도 있습니다. 전체 sample 중 일부만 r ≠ t로 두고 나머지는 r = t, 즉 **평범한 flow matching**으로 학습합니다. 작은 모델(B/4)로 한 ablation을 보면 이 비율이 얼마나 중요한지 드러납니다.

| r ≠ t의 비율 | 1-NFE FID |
|---|---|
| 0% (= 평범한 flow matching) | 328.91 |
| **25%** | **61.06** |
| 50% | 63.14 |
| 100% | 67.32 |

순간 속도만 배운 모델에게 한 걸음에 가라고 하면 그림이 완전히 무너집니다(328.91). 반대로 평균 속도만 가르쳐도 조금 손해입니다. 정확한 순간 속도를 알아야 평균 속도도 잘 배울 수 있기 때문입니다.

{{< callout type="insight" title="같은 목표, 다른 길" >}}
한 걸음 생성을 노리는 방법은 여럿입니다. 큰 모델의 여러 걸음을 흉내 내게 하는 **distillation**, 같은 길 위의 점은 모두 같은 답을 내야 한다는 **consistency model**이 대표적입니다. MeanFlow의 차이는 **평균 속도라는 분명한 정답**이 수학적으로 정의되어 있다는 점입니다.
{{< /callout >}}

{{< callout type="question" title="보안의 눈으로 보면" >}}
생성이 50번에서 1번으로 줄면 비용도 그만큼 줄어듭니다. 실시간 딥페이크처럼 **속도가 장벽이던 악용**이 쉬워집니다. 또한 중간 과정이 없으므로, 여러 step 사이에 개입하던 안전 필터나 watermark 방법은 다시 설계해야 합니다. 어디에 넣을 수 있을까요?
{{< /callout >}}

identity가 정말 성립하는지 숫자로 확인할 수 있습니다. 양쪽 모두 −0.530이 나옵니다.

```python
import numpy as np
X = np.array([-1., 1.])
def v(z, t):
    w = np.exp(-(z - (1 - t) * X)**2 / (2 * t * t)); w /= w.sum()
    return (z - (w * X).sum()) / t
def flow(z, t, r, n=20000):                      # ODE를 잘게 나눠 정밀하게 풀기
    for i in range(n): z -= (t - r) / n * v(z, t - (t - r) * i / n)
    return z
u = lambda z, r, t: (z - flow(z, t, r)) / (t - r)
z, r, t, h = .3, .2, .9, 1e-3
dudt = (u(z + h * v(z, t), r, t + h) - u(z - h * v(z, t), r, t - h)) / (2 * h)
print(u(z, r, t), v(z, t) - (t - r) * dudt)
```

## 정리: 다음에 볼 것

- 순간 속도를 배우는 원래 방법: [Flow Matching](/foundations/flow-matching/)
- 언어 모델에서 step을 줄이는 방법: [Speculative Decoding](/foundations/speculative-decoding/)
