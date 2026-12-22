---
title: "Optimization — gradient에서 AdamW, 그리고 Muon까지"
linkTitle: "Optimization · Muon"
description: "Loss, backpropagation, momentum, Adam을 작은 숫자로 직접 계산하고, 2026년 대형 모델이 쓰는 Muon optimizer를 이해합니다."
weight: 12
stage: 1
icon: "⛰️"
components: [pretraining, weights]
widgets: [optimizer]
models: [deepseek-v4-pro]
refs:
  papers:
    - { t: "Adam: A Method for Stochastic Optimization", who: "Kingma, Ba", y: 2014, arxiv: "1412.6980", note: "1차·2차 moment와 bias correction." }
    - { t: "Decoupled Weight Decay Regularization", who: "Loshchilov, Hutter", y: 2017, arxiv: "1711.05101", note: "AdamW. weight decay를 gradient에서 분리합니다." }
    - { t: "Muon is Scalable for LLM Training", who: "Liu et al. (Moonshot AI)", y: 2025, arxiv: "2502.16982", note: "Muon을 대규모 LLM 학습에 맞게 고친 논문." }
    - { t: "DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence", who: "DeepSeek-AI", y: 2026, arxiv: "2606.19348", notepage: "/papers/deepseek-v4/", note: "Section 2.4와 Algorithm 1이 Muon 설명입니다." }
  code:
    - { repo: "KellerJordan/Muon", ref: "f98f1cacc0263b04290753e32be8d498c1efc806", path: "muon.py", line: 5, fn: "zeropower_via_newtonschulz5", what: "Muon의 핵심. gradient 행렬을 orthogonal하게 만드는 Newton-Schulz iteration." }
    - { repo: "karpathy/nanoGPT", ref: "3adf61e154c3fe3fca428ad6bc3818b27a3b8291", path: "model.py", line: 263, fn: "configure_optimizers", what: "AdamW에서 어떤 parameter에 weight decay를 걸고 어떤 것은 뺄지." }
---

**학습은 "틀린 정도(loss)를 줄이는 방향으로 weight를 조금씩 옮기는 일"의 반복입니다.** 방향은 gradient가 알려주고, 얼마나 어떻게 옮길지는 optimizer가 정합니다. 10년 가까이 Adam 계열이 표준이었는데, DeepSeek-V4 같은 2026년 모델은 **Muon**으로 옮겨가고 있습니다.

## 1. 쉬운 비유: 안개 낀 산에서 내려가기

{{< analogy title="발밑의 기울기만 보인다" >}}
짙은 안개 속에서 골짜기를 찾아 내려간다고 합시다. 전체 지형은 안 보이고 **발밑의 기울기**만 느껴집니다.

- **SGD**: 가장 가파른 쪽으로 한 걸음. 좁은 골짜기에서는 양쪽 벽을 오가며 지그재그로 움직입니다.
- **Momentum**: 공을 굴립니다. 지그재그는 서로 상쇄되고 꾸준한 방향으로 속도가 붙습니다.
- **Adam**: 신발 바닥이 방향마다 다릅니다. 기울기가 늘 큰 방향은 보폭을 줄이고, 늘 작은 방향은 키웁니다.
{{< /analogy >}}

## 2. Gradient는 어디서 오나: backpropagation

weight 두 개짜리 모델 `p = w₂ · (w₁ · x)`로 직접 계산해 보겠습니다. `x = 2, w₁ = 0.5, w₂ = 3`, 정답 `y = 5`입니다.

1. **Forward**: h = 0.5 × 2 = 1, p = 3 × 1 = 3, loss = (3 − 5)² = **4**
2. **Backward**, 뒤에서부터 chain rule을 곱해 옵니다.
   - ∂L/∂p = 2(3 − 5) = −4
   - ∂L/∂w₂ = −4 × h = **−4**
   - ∂L/∂w₁ = −4 × w₂ × x = −4 × 3 × 2 = **−24**
3. **Update** (learning rate 0.01): w₁ = 0.5 + 0.24 = 0.74, w₂ = 3 + 0.04 = 3.04
4. 다시 계산하면 loss = **0.25**. 한 걸음에 4에서 0.25로 줄었습니다.

PyTorch의 `loss.backward()`는 이 계산을 수십억 개 weight에 대해 자동으로 합니다. LLM에서 loss는 "정답 token의 확률이 얼마나 낮았는가"를 재는 cross-entropy입니다([학습 pipeline](/foundations/training-pipeline/) 참고).

## 3. SGD → Momentum → Adam

{{< eq tex="m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2" caption="Adam 논문의 notation" >}}
g_t | 이번 step의 gradient.
m_t | 1st moment. gradient의 이동 평균, 즉 **momentum**입니다.
v_t | 2nd moment. gradient **제곱**의 이동 평균, 즉 이 weight의 gradient가 평소 얼마나 큰지입니다.
\beta_1, \beta_2 | 과거를 기억하는 비율. 논문 기본값은 0.9와 0.999입니다.
{{< /eq >}}

{{< eq tex="\hat m_t = \frac{m_t}{1-\beta_1^t},\quad \hat v_t = \frac{v_t}{1-\beta_2^t},\quad \theta_t = \theta_{t-1} - \alpha\,\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}" >}}
\hat m_t, \hat v_t | bias correction. m과 v가 0에서 출발해 초반에 너무 작은 것을 보정합니다.
\alpha | learning rate.
\frac{\hat m_t}{\sqrt{\hat v_t}} | 방향은 m, 크기는 √v로 나눔. gradient가 100인 weight와 0.01인 weight가 **비슷한 보폭**으로 움직입니다.
{{< /eq >}}

마지막 줄이 Adam의 핵심입니다. 첫 step에서 gradient가 `[100, 0.01]`이어도 실제 update는 `[1, 1] × α`입니다. 크기가 제각각인 weight를 한 learning rate로 다룰 수 있는 이유입니다.

**AdamW**는 여기에 weight decay를 더합니다. weight를 매 step 조금씩 0쪽으로 당기는데, 이것을 gradient에 섞지 않고 **따로** 적용합니다. gradient에 섞으면 √v로 나눠지면서 효과가 왜곡되기 때문입니다.

{{< widget name="optimizer" >}}

**해 볼 것.** "좁은 골짜기"에서 learning rate를 올리면 SGD가 가장 먼저 튕겨 나갑니다. β를 0으로 내리면 Momentum은 SGD와 같아집니다.

## 4. Learning rate schedule

실제 학습에서 learning rate는 고정값이 아닙니다.

- **Warmup**: 처음 수천 step 동안 0에서 서서히 올립니다. 초반에는 m과 v 추정이 부정확하기 때문입니다.
- **Decay**: 끝으로 갈수록 cosine 모양 등으로 줄여 골짜기 바닥에 안착시킵니다.
- **Gradient clipping**: gradient 전체의 크기가 기준을 넘으면 비율대로 줄여, 한 번의 이상한 batch가 모델을 망가뜨리지 못하게 합니다.

## 5. Muon: 행렬을 행렬로 다루기

Adam은 weight를 **낱개 숫자**로 봅니다. 하지만 LLM weight의 대부분은 **행렬**입니다. 행렬 gradient를 SVD로 분해해 보면 보통 몇 개의 큰 방향이 update를 독점하고, 나머지 방향은 거의 배우지 못합니다.

{{< analogy title="목소리 큰 사람만 말하는 회의" >}}
gradient 행렬이 회의라면, singular value는 각 의견의 목소리 크기입니다. `[10, 1, 0.1]`이면 첫 번째 의견만 들립니다. **Muon은 모든 목소리를 1로 맞춥니다.** 의견의 방향은 유지하고 크기만 평등하게 만듭니다.
{{< /analogy >}}

{{< eq tex="M = U\Sigma V^\top \;\longrightarrow\; UV^\top" >}}
M | momentum이 쌓인 gradient 행렬.
\Sigma | singular value들. 이것을 전부 1로 바꾸는 것이 **orthogonalization**입니다.
{{< /eq >}}

SVD는 GPU에서 느려서, 행렬 곱만으로 같은 결과에 다가가는 **Newton-Schulz iteration**을 씁니다. DeepSeek-V4 보고서의 식 (28)입니다.

{{< eq tex="M_k = aM_{k-1} + b(M_{k-1}M_{k-1}^\top)M_{k-1} + c(M_{k-1}M_{k-1}^\top)^2 M_{k-1}" >}}
M_0 = M / \|M\|_F | 먼저 크기를 줄여 가장 큰 singular value가 1을 넘지 않게 합니다.
(a, b, c) | V4는 처음 8번은 (3.4445, −4.7750, 2.0315)로 빠르게, 마지막 2번은 (2, −1.5, 0.5)로 정확하게 1에 맞춥니다.
{{< /eq >}}

직접 돌려 보면 singular value가 이렇게 모입니다.

| iteration | singular values |
|---|---|
| 시작 (normalize 전) | 10, 1, 0.1 |
| 1 | 0.705, 0.338, 0.034 |
| 4 | 1.103, 1.097, 1.090 |
| 10 | **1.000, 1.000, 1.000** |

```python
import numpy as np
G = np.diag([10., 1., .1]) @ np.linalg.qr(np.random.randn(3, 3))[0]
Z = G / np.linalg.norm(G)
for k in range(10):
    a, b, c = (3.4445, -4.7750, 2.0315) if k < 8 else (2, -1.5, .5)
    A = Z @ Z.T
    Z = a*Z + b*A@Z + c*A@A@Z
print(np.linalg.svd(Z)[1])      # [1. 1. 1.]
```

{{< codenote repo="KellerJordan/Muon" path="muon.py" fn="zeropower_via_newtonschulz5" line="5" branch="f98f1cacc0263b04290753e32be8d498c1efc806" >}}
Muon을 처음 만든 Keller Jordan의 구현입니다. 같은 파일의 `MuonWithAuxAdam`은 실전 구성, 즉 행렬은 Muon으로, 나머지는 Adam으로 학습하는 방식을 보여줍니다.
{{< /codenote >}}

DeepSeek-V4도 전부 Muon은 아닙니다. 보고서에 따르면 embedding, prediction head, mHC의 bias와 gating factor, RMSNorm weight는 **AdamW**로, 나머지 모듈은 **Muon**으로 학습합니다. "행렬로서 의미가 있는 것만 Muon"이라고 기억하면 됩니다.

## 정리: 다음에 볼 것

- 여러 목적의 gradient가 충돌할 때: [MTL · MTP](/foundations/mtl-mtp/)
- 얼마나 크게, 얼마나 오래 학습할까: [Scaling Laws](/foundations/scaling-laws/)
- gradient를 weight가 아니라 **입력 token**에 쓰는 공격: [GCG](/papers/gcg/)
