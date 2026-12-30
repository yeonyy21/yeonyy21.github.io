---
title: "Mean Flows for One-step Generative Modeling"
title_ko: "MeanFlow, 순간 속도 대신 평균 속도를 배우다"
nav: "MeanFlow"
date: 2026-12-22
kind: theory
field: "Generative models"
arxiv: "2505.13447"
authors: "Zhengyang Geng, Mingyang Deng, Xingjian Bai, J. Zico Kolter, Kaiming He"
venue: "NeurIPS 2025"
year: 2025
status: done
difficulty: 4
targets: []
keywords: ["average velocity", "MeanFlow identity", "one-step generation", "JVP", "classifier-free guidance"]
contribution: "평균 속도와 순간 속도 사이의 정확한 관계식을 유도하고, 이를 정답으로 삼아 distillation 없이 처음부터 학습하는 one-step 생성 모델을 만들었습니다."
models: []
foundations: [meanflow, flow-matching, diffusion]
concepts: []
description: "모델을 한 번만 불러 이미지를 만드는 MeanFlow 논문을 식의 유도, 학습 목표, 실험 순서로 읽습니다. 공식 코드와 숫자 검증도 있습니다."
terms: [meanflow, velocity-field, diffusion, jvp, distillation, cfg]
tldr: "지금 방향이 아니라 도착할 때까지의 평균 속도를 배워 한 걸음에 그림을 만듭니다. ImageNet 256에서 모델을 한 번만 불러 FID 3.43을 얻었습니다."
links:
  - { name: "공식 코드 (PyTorch)", url: "https://github.com/Gsunshine/py-meanflow" }
  - { name: "공식 코드 (JAX)", url: "https://github.com/Gsunshine/meanflow" }
  - { name: "후속 논문 iMF", url: "https://arxiv.org/abs/2512.02012" }
code:
  repo: "Gsunshine/py-meanflow"
  license: "CC BY-NC-SA 4.0"
  branch: "1f6d72d94247c8fdeb89489acca1a8007a6baf6c"
  files:
    - { path: "meanflow/models/meanflow.py", fn: "forward_with_loss", line: 36, what: "논문 Algorithm 1. JVP 한 줄이 핵심." }
    - { path: "meanflow/models/meanflow.py", fn: "sample", line: 70, what: "논문 Algorithm 2. 모델을 한 번만 부릅니다." }
    - { path: "meanflow/models/time_sampler.py", fn: "sample_two_timesteps", line: 11, what: "t와 r을 뽑고 일부를 r = t로 만드는 부분." }
  reimpl: true
tags: [generative, one-step, flow-matching]
---

이미지 한 장을 만들려고 큰 모델을 수십 번 돌리는 일을 한 번으로 줄이려는 시도는 전에도 있었습니다. 느린 모델을 선생님으로 두고 여러 걸음을 한 걸음에 흉내 내게 하거나(distillation), 같은 길 위의 점은 같은 도착지를 말해야 한다는 규칙으로 학습했습니다(consistency model). 앞의 방법은 모델을 두 번 학습해야 하고, 뒤의 방법은 무엇이 정답인지 분명하지 않아 학습이 불안정했습니다.

MeanFlow는 정답부터 정했습니다. 도착할 때까지의 평균 속도라는, 모델과 상관없이 존재하는 값입니다. 처음이라면 [MeanFlow 기초](/foundations/meanflow/)에서 비유와 유도를 먼저 보세요. 여기서는 논문에만 있는 내용을 봅니다.

{{< fig src="/img/papers/meanflow-meanflows.webp" cite="Geng et al., Mean Flows for One-step Generative Modeling (2025)" paper="2505.13447" n="Figure 3" license="CC BY 4.0" >}}
순간 속도는 길에 접하는 방향, 평균 속도는 두 지점을 잇는 방향입니다. r이 t에 가까워지면 둘은 같아집니다.
{{< /fig >}}

{{< widget name="flow-field" mode="compare" >}}

## 평균과 순간을 잇는 식

{{< eq tex="\underbrace{u(z_t, r, t)}_{\text{average vel.}} = \underbrace{v(z_t, t)}_{\text{instant. vel.}} - (t-r)\underbrace{\frac{d}{dt}u(z_t, r, t)}_{\text{time derivative}}" >}}
u(z_t, r, t) | 배우려는 것. t에서 r까지의 평균 속도.
v(z_t, t) | flow matching의 순간 속도.
\frac{d}{dt}u | 길을 따라 움직일 때 u의 변화. JVP로 계산합니다.
{{< /eq >}}

식을 말로 읽으면 "평균 속도는 지금의 순간 속도에서, 남은 시간 동안 길이 휜 만큼을 뺀 값"입니다. 길이 곧게 뻗어 있으면 오른쪽 끝의 항이 0이 되어 평균 속도와 순간 속도가 같아집니다.

어림한 식이 아닙니다. 평균 속도의 정의를 미분했을 뿐입니다. 부록에서는 거꾸로 이 식을 만족하면 정의도 만족한다는 것까지 보였습니다.

{{< eq tex="\mathcal{L}(\theta) = \mathbb{E}\,\big\|u_\theta(z_t, r, t) - \mathrm{sg}(u_{\mathrm{tgt}})\big\|_2^2, \qquad u_{\mathrm{tgt}} = v_t - (t-r)\big(v_t\,\partial_z u_\theta + \partial_t u_\theta\big)" >}}
v_t = \epsilon - x | 진짜 marginal velocity 대신 쓰는 conditional velocity.
\mathrm{sg}(\cdot) | stop-gradient. 정답을 고정된 숫자로 취급합니다.
\partial_z u_\theta,\ \partial_t u_\theta | 모델 자신의 미분. 정답 안에 모델이 들어 있습니다.
{{< /eq >}}

정답 안에 모델 자신이 들어 있으니 처음에는 정답이 부정확합니다. 아직 서툰 학생이 자기 답을 참고해 채점 기준을 만드는 모양입니다. r과 t가 같은 데이터에서는 뒤의 항이 사라져 순간 속도만 맞히면 됩니다. 이 데이터가 흔들리지 않는 기준점이 되고, 거기서부터 먼 구간으로 배운 내용이 퍼져 나갑니다.

prompt를 더 잘 따르게 하는 [CFG](/foundations/diffusion/)를 쓰려면 보통 모델을 매번 두 번 불러야 합니다. 이 논문은 CFG가 적용된 물살 자체를 새 정답으로 정하고 그 평균을 배웁니다. 그래서 만들 때는 여전히 한 번이면 됩니다.

## 결과

{{< fig src="/img/papers/meanflow-fid.webp" cite="Geng et al., Mean Flows for One-step Generative Modeling (2025)" paper="2505.13447" n="Figure 1" license="CC BY 4.0" size="mid" >}}
ImageNet 256×256에서 처음부터 학습한 one-step 방법들의 비교.
{{< /fig >}}

모델이 커질수록 꾸준히 좋아집니다. FID는 만든 이미지들이 진짜 사진들과 얼마나 다른지를 잰 점수이고 낮을수록 좋습니다. 모두 모델을 한 번만 부른 결과입니다.

| 모델 | parameter | FID |
|---|---|---|
| MeanFlow-B/2 | 131M | 6.17 |
| MeanFlow-M/2 | 308M | 5.01 |
| MeanFlow-L/2 | 459M | 3.84 |
| MeanFlow-XL/2 | 676M | 3.43 |

두 번 부르면 2.93, 더 오래 학습한 XL/2+는 2.20입니다. 수백 번 부르는 diffusion 모델에 가까운 수준입니다.

일부러 망가뜨려 본 실험도 읽을 만합니다. 평균 속도를 배우는 비율을 0%로 두면 FID가 328.91까지 나빠지고, 25%만 섞어도 61.06으로 돌아옵니다. 미분하는 방향을 일부러 틀리게 넣어 보며 식이 정말 필요한지도 확인했습니다.

## 코드로 읽기

{{< codenote repo="Gsunshine/py-meanflow" path="meanflow/models/meanflow.py" fn="forward_with_loss" line="36" branch="1f6d72d94247c8fdeb89489acca1a8007a6baf6c" >}}
`torch.func.jvp`는 출력(`u_pred`)과 그 방향의 미분(`dudt`)을 한 번에 돌려줍니다. 네트워크는 t와 함께 r이 아니라 간격 `h = t - r`을 입력으로 받습니다. 마지막의 `adp_wt`는 큰 오차가 학습을 휘두르지 못하게 하는 weight입니다.
{{< /codenote >}}

```python
# define network function
def u_func(z, t, r):
    h = t - r
    return self.net(z, (t.view(-1), h.view(-1)), aug_cond)

dtdt = torch.ones_like(t)
drdt = torch.zeros_like(r)

with torch.amp.autocast("cuda", enabled=False):
    u_pred, dudt = torch.func.jvp(u_func, (z, t, r), (v, dtdt, drdt))

    u_tgt = (v - (t - r) * dudt).detach()
```

`autocast`를 끈 부분을 눈여겨보세요. 미분값은 작은 반올림에도 흔들려서 이곳만 높은 정밀도로 계산합니다.

JVP가 무엇인지는 작은 함수로 확인하면 쉽습니다. 입력을 살짝 밀어서 잰 값과 식으로 구한 값이 같습니다.

```python
f = lambda z, t: z**2 * t                       # u 대신 쓸 간단한 함수
z, t, v, h = 1.5, 0.4, 2.0, 1e-6
jvp = v * (2 * z * t) + 1 * z**2                # v·∂z f + 1·∂t f
num = (f(z + h * v, t + h) - f(z, t)) / h       # (v, 1) 방향으로 살짝 밀기
print(jvp, round(num, 4))                       # 4.65 4.65
```

## 남은 문제와 다음 논문

정답이 모델 자신에게 기대고 있고, guidance의 세기를 학습하기 전에 정해 둬야 한다는 점이 약점이었습니다. 같은 저자들의 [Improved Mean Flows](https://arxiv.org/abs/2512.02012)가 두 가지를 모두 고쳐서 FID를 1.72까지 낮췄습니다. 공부할 때는 PyTorch로 만든 [비공식 구현](https://github.com/haidog-yaqub/MeanFlow)도 구조가 간단해 읽기 좋습니다.

여러 걸음을 거치는 모델에서는 중간 결과를 보고 멈추거나 방향을 바꿀 기회가 있습니다. 한 걸음 모델에는 그 기회가 없어서 유해 이미지를 거르는 장치를 입력과 출력, 두 곳에만 둘 수 있습니다. 생성이 빨라지면 안전장치를 놓을 자리도 줄어듭니다.
