---
title: "MeanFlow, 한 걸음으로 그림 완성하기"
linkTitle: "MeanFlow"
description: "순간 속도 대신 평균 속도를 배우면 모델을 한 번만 돌려도 그림이 나옵니다. 식을 고등학교 미분으로 유도하고 공식 코드를 읽습니다."
terms: [flow-matching, velocity-field, diffusion, gradient, distillation]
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

서울에서 부산까지 굽은 길로 간다고 합시다. 출발할 때 차가 동쪽을 보고 있다고 계속 동쪽으로만 달리면 바다에 빠집니다. 자주 방향을 확인해야 합니다. 그런데 부산이 어느 방향으로 얼마나 떨어져 있는지 안다면 헬리콥터로 한 번에 갑니다.

[Flow matching](/foundations/flow-matching/)은 지금 이 순간의 방향을 배웁니다. MeanFlow는 도착할 때까지의 평균 방향을 배웁니다. 그래서 수십 번 돌리던 모델을 한 번만 돌려도 그림이 나옵니다.

자동차로 치면 순간 속도는 계기판의 바늘이고, 평균 속도는 전체 거리를 걸린 시간으로 나눈 값입니다. 100 km를 두 시간에 갔다면 평균은 시속 50 km입니다. 평균 속도를 알면 중간에 얼마나 막혔는지 몰라도 두 시간 뒤의 위치를 바로 압니다.

## 평균 속도

아래 식의 ∫ 기호는 적분입니다. 아주 짧은 시간마다 움직인 거리를 처음부터 끝까지 모두 더한다는 뜻입니다. 순간 속도를 모두 더해 이동한 거리를 구하고, 걸린 시간 (t − r)로 나누면 평균 속도 u가 됩니다.

{{< eq tex="u(z_t, r, t) \triangleq \frac{1}{t-r}\int_{r}^{t} v(z_\tau, \tau)\,d\tau" caption="MeanFlow 논문의 average velocity" >}}
u(z_t, r, t) | 시각 t에서 r까지 가는 동안의 평균 속도.
v(z_\tau, \tau) | [Flow matching](/foundations/flow-matching/)의 순간 속도.
(t-r)\,u | 실제로 이동한 거리(displacement).
{{< /eq >}}

{{< fig src="/img/papers/meanflow-meanflows.webp" cite="Geng et al., Mean Flows for One-step Generative Modeling (2025)" paper="2505.13447" n="Figure 3" license="CC BY 4.0" >}}
맨 왼쪽 그림부터 보세요. 순간 속도 v는 경로에 접하는 방향이고, 평균 속도 u는 출발점과 도착점을 잇는 방향입니다. 둘은 보통 다릅니다.
{{< /fig >}}

u를 정확히 안다면 그림을 만드는 일은 뺄셈 한 번입니다.

{{< eq tex="z_0 = z_1 - u(z_1, 0, 1), \qquad z_1 = \epsilon" >}}
z_1 | 순수한 noise.
u(z_1, 0, 1) | 시각 1에서 0까지, 전체 구간의 평균 속도.
{{< /eq >}}

{{< widget name="flow-field" mode="compare" >}}

앞 글의 1차원 예로 확인해 보겠습니다. 데이터는 −1과 1이고 0.3에서 출발합니다.

| | 방향 | 한 걸음 뒤 |
|---|---|---|
| Flow matching, v(0.3, 1) | 0.3 | 0.3 − 0.3 = 0 (데이터가 없는 곳) |
| MeanFlow, u(0.3, 0, 1) | −0.7 | 0.3 + 0.7 = 1 (데이터) |

부호까지 반대입니다. 출발할 때의 물살은 가운데로 향하지만 결국 도착하는 곳은 오른쪽이기 때문입니다.

## 적분을 없애는 요령

평균 속도의 정의에는 적분이 들어 있습니다. 학습할 때마다 적분을 계산하려면 길을 따라가며 모델을 여러 번 돌려야 합니다. 논문은 미분으로 적분을 지웠습니다. 적분은 모두 더하기이고 미분은 순간의 변화를 보는 일이라, 적분한 것을 미분하면 원래 값으로 돌아옵니다. 이 유도는 세 줄이면 끝나지만, 수식이 부담스럽다면 아래 상자 친 식의 설명으로 바로 넘어가도 됩니다.

먼저 양변에 (t − r)을 곱합니다.

$$(t-r)\,u(z_t, r, t) = \int_r^t v(z_\tau, \tau)\,d\tau$$

이것을 t로 미분합니다. 왼쪽은 곱의 미분이고, 오른쪽은 적분을 미분했으니 안의 함수가 그대로 나옵니다.

$$u(z_t, r, t) + (t-r)\,\frac{d}{dt}u(z_t, r, t) = v(z_t, t)$$

정리하면 이렇게 됩니다.

{{< eq tex="\boxed{\,u(z_t, r, t) = v(z_t, t) - (t-r)\,\frac{d}{dt}u(z_t, r, t)\,}" caption="MeanFlow identity" >}}
v(z_t, t) | 순간 속도. 학습할 때는 flow matching처럼 ε − x로 대신합니다.
(t-r)\,\frac{d}{dt}u | 휘어진 길에 대한 보정. r = t이면 사라지고 flow matching과 똑같아집니다.
{{< /eq >}}

적분이 사라졌습니다. 이 식은 "평균 속도는 지금의 순간 속도에서 길이 휜 만큼을 뺀 값"이라고 말합니다. 오른쪽을 정답으로 삼아 왼쪽을 맞히게 하면 됩니다.

남은 것은 u를 t로 미분한 값입니다. t가 변하면 위치도 같이 움직이므로 두 변화를 더해야 합니다.

{{< eq tex="\frac{d}{dt}u(z_t, r, t) = v(z_t, t)\,\partial_z u + \partial_t u" >}}
v\,\partial_z u | 위치가 v만큼 움직여서 생기는 변화.
\partial_t u | 시각이 흘러서 생기는 변화.
{{< /eq >}}

입력을 (v, 0, 1) 방향으로 살짝 밀었을 때 출력이 얼마나 변하는지를 묻는 계산과 같습니다. 세 숫자는 위치 z를 v만큼, 도착 시각 r은 그대로, 지금 시각 t를 1만큼 민다는 뜻입니다. JVP(Jacobian-Vector Product)라고 하고, PyTorch나 JAX에 이미 들어 있는 기능이라 모델을 한 번 돌리는 것과 비슷한 비용으로 구합니다.

{{< codenote repo="Gsunshine/py-meanflow" path="meanflow/models/meanflow.py" fn="forward_with_loss" line="36" branch="1f6d72d94247c8fdeb89489acca1a8007a6baf6c" >}}
`(v, dtdt, drdt)`가 앞에서 말한 미는 방향입니다. `dtdt`는 1, `drdt`는 0입니다. `.detach()`는 정답 쪽으로 gradient가 흐르지 않게 막습니다. 정답이 모델 자신을 포함하고 있으므로 꼭 필요합니다. 막지 않으면 답을 정답에 맞추는 대신 정답을 답에 맞추려고 합니다.
{{< /codenote >}}

```python
z = (1 - t) * x + t * e
v = e - x
# …
u_pred, dudt = torch.func.jvp(u_func, (z, t, r), (v, dtdt, drdt))

u_tgt = (v - (t - r) * dudt).detach()

loss = (u_pred - u_tgt)**2
```

그림을 만드는 코드는 더 짧습니다. 정말로 모델을 한 번만 부릅니다.

```python
u = net(z_1, (t, t - r), aug_cond=None)
z_0 = z_1 - u
```

## 결과

FID는 만든 이미지와 진짜 이미지가 얼마나 다른지를 재는 값이라 낮을수록 좋습니다. NFE는 모델을 부른 횟수입니다. ImageNet 256 × 256에서 이렇게 나왔습니다.

| 방법 | NFE | FID |
|---|---|---|
| IMM (이전의 one-step 방법) | 1 | 7.77 |
| MeanFlow-XL/2 | 1 | 3.43 |
| MeanFlow-XL/2+ (더 오래 학습) | 2 | 2.20 |
| improved MeanFlow (iMF) | 1 | 1.72 |

{{< fig src="/img/papers/meanflow-fid.webp" cite="Geng et al., Mean Flows for One-step Generative Modeling (2025)" paper="2505.13447" n="Figure 1" license="CC BY 4.0" size="mid" >}}
한 번에 만드는 방법들의 비교. 처음부터 학습했고, 이미 학습된 큰 모델을 따라 하는 distillation을 쓰지 않았다는 점이 중요합니다.
{{< /fig >}}

학습 비율에도 요령이 있습니다. 전체의 일부만 평균 속도(r ≠ t)로 배우고 나머지는 평범한 flow matching으로 배웁니다. 작은 모델로 실험한 결과입니다.

| r ≠ t의 비율 | 1-NFE FID |
|---|---|
| 0% (= 평범한 flow matching) | 328.91 |
| 25% | 61.06 |
| 50% | 63.14 |
| 100% | 67.32 |

순간 속도만 배운 모델에게 한 걸음에 가라고 하면 그림이 완전히 무너집니다. FID 328.91은 알아볼 수 없는 그림이 나왔다는 뜻입니다. 평균 속도만 가르쳐도 조금 손해입니다. 순간 속도를 정확히 알아야 평균도 잘 배웁니다.

한 걸음 생성을 노리는 방법은 더 있습니다. 큰 모델의 여러 걸음을 흉내 내게 하는 distillation, 같은 길 위의 점은 같은 답을 내야 한다는 consistency model이 대표적입니다. MeanFlow는 배워야 할 정답을 평균 속도라는 식으로 정해 두었다는 점이 다릅니다.

## 빨라지면 악용도 쉬워진다

생성이 50번에서 1번으로 줄면 비용도 그만큼 줄어듭니다. 실시간 딥페이크처럼 속도가 걸림돌이던 악용이 쉬워집니다. 중간 과정이 사라지기 때문에 여러 걸음 사이에 끼어들던 안전 필터나 watermark도 새로 설계해야 합니다.

앞에서 유도한 식이 정말 맞는지 숫자로 확인해 보세요. 양쪽 모두 −0.530이 나옵니다.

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
