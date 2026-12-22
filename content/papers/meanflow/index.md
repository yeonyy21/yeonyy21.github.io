---
title: "Mean Flows for One-step Generative Modeling"
title_ko: "MeanFlow — 순간 속도 대신 평균 속도를 배우다"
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
description: "MeanFlow 논문을 identity 유도, JVP, guidance, ablation 순서로 따라 읽습니다. 공식 코드와 숫자 검증 포함."
tldr: "Flow matching은 '지금 방향'을 배우므로 여러 걸음이 필요합니다. MeanFlow는 '도착할 때까지의 **평균 속도**'를 배워 한 걸음에 갑니다. ImageNet 256에서 모델을 **한 번만** 불러 FID 3.43을 얻었고, 이전 one-step 방법의 7.77을 절반 이하로 줄였습니다."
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

{{< pass >}}

## 세 줄 요약
{{< tldr >}}
1. **문제**: flow matching과 diffusion은 좋은 그림을 만들지만 모델을 수십 번 불러야 한다. 한 번에 만드는 방법들은 불안정하거나 이미 학습된 모델이 필요했다.
2. **방법**: **average velocity** u를 정의하고, u와 순간 속도 v 사이의 항등식을 유도해 학습 목표로 쓴다.
3. **결과**: ImageNet 256×256에서 1-NFE FID **3.43**, 2-NFE FID 2.20. 처음부터 학습했고 distillation은 없다.
{{< /tldr >}}

## 이 논문 이전에는

한 걸음 생성을 향한 길은 크게 둘이었습니다.

- **Distillation**: 잘 학습된 느린 모델을 선생님으로 두고, 학생이 여러 걸음을 한 걸음에 흉내 냅니다. 모델을 두 번 학습해야 합니다.
- **Consistency model**: 같은 길 위의 모든 점은 같은 도착지를 말해야 한다는 규칙으로 학습합니다. 이 규칙은 네트워크의 **행동에 대한 제약**이라 정답이 무엇인지 분명하지 않았고, 학습이 불안정해서 시간 간격을 조심스럽게 조절해야 했습니다.

MeanFlow의 출발점은 다릅니다. 네트워크와 상관없이 **존재하는 정답**(ground-truth field)을 먼저 정의합니다.

## 핵심 아이디어

{{< fig src="/img/papers/meanflow-meanflows.webp" cite="Geng et al., Mean Flows for One-step Generative Modeling (2025)" paper="2505.13447" n="Figure 3" license="CC BY 4.0" >}}
순간 속도는 길에 접하는 방향, 평균 속도는 두 지점을 잇는 방향입니다. r이 t에 가까워지면 둘은 같아집니다.
{{< /fig >}}

비유와 쉬운 유도는 [MeanFlow 기초](/foundations/meanflow/)에 있습니다. 여기서는 논문에만 있는 내용을 중심으로 봅니다.

{{< widget name="flow-field" mode="compare" >}}

## 방법 — 논문 따라 읽기

### Section 4.1 — MeanFlow Identity

{{< eq tex="\underbrace{u(z_t, r, t)}_{\text{average vel.}} = \underbrace{v(z_t, t)}_{\text{instant. vel.}} - (t-r)\underbrace{\frac{d}{dt}u(z_t, r, t)}_{\text{time derivative}}" >}}
u(z_t, r, t) | 배우려는 것. t에서 r까지의 평균 속도.
v(z_t, t) | flow matching의 순간 속도.
\frac{d}{dt}u | 길을 따라 움직일 때 u의 변화. JVP로 계산합니다.
{{< /eq >}}

이 식은 **근사가 아닙니다**. 정의를 미분했을 뿐이고, 부록에서는 반대로 이 식을 만족하면 정의도 만족한다는 것까지 보입니다. 적분할 때 생기는 상수는 r = t에서 양쪽이 모두 0이므로 자동으로 사라집니다.

### 학습 목표

{{< eq tex="\mathcal{L}(\theta) = \mathbb{E}\,\big\|u_\theta(z_t, r, t) - \mathrm{sg}(u_{\mathrm{tgt}})\big\|_2^2, \qquad u_{\mathrm{tgt}} = v_t - (t-r)\big(v_t\,\partial_z u_\theta + \partial_t u_\theta\big)" >}}
v_t = \epsilon - x | 진짜 marginal velocity 대신 쓰는 conditional velocity.
\mathrm{sg}(\cdot) | stop-gradient. 정답을 고정된 숫자로 취급합니다.
\partial_z u_\theta,\ \partial_t u_\theta | 모델 자신의 미분. 정답 안에 모델이 들어 있습니다.
{{< /eq >}}

정답이 모델 자신에게 기대고 있으므로 처음에는 부정확합니다. 하지만 r = t인 sample이 **흔들리지 않는 기준점**이 되고, 거기서부터 먼 구간으로 지식이 퍼져 나갑니다.

### Section 4.2 — Guidance까지 한 번에

보통 [CFG](/foundations/diffusion/)를 쓰면 모델을 매번 **두 번** 불러야 합니다. MeanFlow는 guidance가 적용된 velocity field 자체를 **새로운 정답**으로 정의하고 그것의 평균 속도를 배웁니다. 생성할 때는 여전히 한 번이면 됩니다.

## 실험 결과

{{< fig src="/img/papers/meanflow-fid.webp" cite="Geng et al., Mean Flows for One-step Generative Modeling (2025)" paper="2505.13447" n="Figure 1" license="CC BY 4.0" size="mid" >}}
ImageNet 256×256에서 처음부터 학습한 one-step 방법들의 비교.
{{< /fig >}}

모델이 커질수록 꾸준히 좋아집니다. 모두 1-NFE입니다.

| 모델 | parameter | FID |
|---|---|---|
| MeanFlow-B/2 | 131M | 6.17 |
| MeanFlow-M/2 | 308M | 5.01 |
| MeanFlow-L/2 | 459M | 3.84 |
| MeanFlow-XL/2 | 676M | **3.43** |

2번 부르면 2.93, 더 오래 학습한 XL/2+는 **2.20**입니다. 수백 번 부르는 diffusion 모델에 가까운 수준입니다.

### Ablation에서 배울 것

{{< callout type="insight" title="한 군데만 틀려도 무너진다" >}}
- **r ≠ t의 비율**: 0%(순수한 flow matching)로 두면 한 걸음 FID가 **328.91**입니다. 25%로 바꾸면 **61.06**이 됩니다. (작은 B/4 모델 기준)
- **JVP의 방향**: 올바른 방향은 (v, 0, 1)입니다. 논문은 일부러 틀린 방향도 시험해 이 식이 정말로 중요한지 확인했습니다.

"왜 되는가"를 보여 주는 좋은 ablation의 예입니다.
{{< /callout >}}

## 코드로 읽기

{{< codenote repo="Gsunshine/py-meanflow" path="meanflow/models/meanflow.py" fn="forward_with_loss" line="36" branch="1f6d72d94247c8fdeb89489acca1a8007a6baf6c" >}}
`torch.func.jvp`는 출력(`u_pred`)과 그 방향의 미분(`dudt`)을 **한 번에** 돌려줍니다. 네트워크는 t와 함께 r이 아니라 간격 `h = t - r`을 입력으로 받습니다. 마지막의 `adp_wt`는 큰 오차가 학습을 휘두르지 못하게 하는 weight입니다.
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

`autocast`를 끈 것도 눈여겨보세요. 미분값은 작은 반올림에도 민감해서 이 부분만 높은 정밀도로 계산합니다.

JVP가 무엇인지 작은 함수로 확인할 수 있습니다.

```python
f = lambda z, t: z**2 * t                       # u 대신 쓸 간단한 함수
z, t, v, h = 1.5, 0.4, 2.0, 1e-6
jvp = v * (2 * z * t) + 1 * z**2                # v·∂z f + 1·∂t f
num = (f(z + h * v, t + h) - f(z, t)) / h       # (v, 1) 방향으로 살짝 밀기
print(jvp, round(num, 4))                       # 4.65 4.65
```

## 한계와 이후 연구

- **정답이 모델에 의존한다**는 점과 **guidance 세기를 학습 전에 고정해야 한다**는 점이 약점이었습니다.
- 같은 저자들의 [Improved Mean Flows](https://arxiv.org/abs/2512.02012)는 loss를 순간 속도에 대한 회귀로 다시 쓰고 guidance를 입력 조건으로 바꿔, 1-NFE FID를 **1.72**까지 낮췄습니다.
- PyTorch로 만든 [비공식 구현](https://github.com/haidog-yaqub/MeanFlow)도 구조가 간단해 공부하기 좋습니다.

## 2026년 모델에서의 흔적

"여러 번의 작은 걸음을 한 번의 큰 걸음으로"라는 목표는 언어 모델의 [speculative decoding](/papers/speculative-decoding/)과 닮았습니다. 방법은 다릅니다. 언어 모델은 **검증**으로 정확성을 지키고, MeanFlow는 **정확한 항등식**으로 정답을 정의합니다.

## 남은 질문

{{< callout type="question" title="중간이 사라진 생성" >}}
여러 step을 거치는 모델에서는 중간 결과를 보고 멈추거나 방향을 바꿀 수 있습니다. 한 걸음 모델에는 그 기회가 없습니다. 유해 이미지 필터는 이제 입력과 출력 두 곳에만 둘 수 있습니다. 충분할까요?
{{< /callout >}}
