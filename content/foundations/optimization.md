---
title: "Gradient부터 Muon까지, 모델은 어떻게 배우나"
linkTitle: "Optimization과 Muon"
description: "틀린 만큼 숫자를 고치는 과정을 작은 예시로 직접 계산합니다. Adam이 하는 일과 최신 모델이 Muon으로 옮겨 간 이유까지 봅니다."
terms: [parameter, loss, gradient, d-model, embedding]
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

모델이 배운다는 말은 답을 맞혀 보고, 틀린 만큼 weight를 조금씩 고치는 일을 수백만 번 되풀이한다는 뜻입니다. 얼마나 틀렸는지 재는 숫자가 loss이고, 어느 쪽으로 고칠지 알려 주는 것이 gradient입니다. 얼마나 움직일지는 optimizer가 정합니다.

활쏘기를 배우는 과정과 닮았습니다. 한 발 쏘고(예측), 과녁 가운데에서 얼마나 벗어났는지 보고(loss), 어느 쪽으로 조준을 옮겨야 할지 알아내고(gradient), 조금 옮깁니다(optimizer). 한 번에 많이 옮기면 반대쪽으로 벗어나니 조금씩 옮깁니다.

optimizer는 10년 가까이 Adam 계열이 자리를 지켰습니다. 그런데 DeepSeek-V4를 비롯한 최근 모델들이 Muon으로 갈아타고 있습니다. 왜 바꿨는지 알려면 Adam이 무엇을 하는지부터 봐야 합니다.

## 안개 낀 산을 내려가는 세 사람

짙은 안개 속에서 골짜기를 찾아 내려간다고 해 봅시다. 멀리는 안 보이고 발밑의 기울기만 느껴집니다. 산의 높이가 loss, 내가 서 있는 자리가 지금의 weight, 발밑의 기울기가 gradient, 한 걸음의 크기가 learning rate입니다. 가장 낮은 골짜기에 닿으면 가장 적게 틀리는 모델이 됩니다.

첫 번째 사람은 늘 가장 가파른 쪽으로 한 걸음 내딛습니다(SGD). 골짜기가 좁으면 양쪽 벽을 오가며 지그재그로 내려갑니다. 두 번째 사람은 공을 굴립니다(Momentum). 좌우로 흔들리는 힘은 서로 지워지고 아래로 내려가는 힘만 쌓입니다. 세 번째 사람은 방향마다 보폭을 달리합니다(Adam). 늘 가파르던 방향은 조금만, 늘 완만하던 방향은 크게 움직입니다.

## gradient를 손으로 구해 보기

weight가 두 개뿐인 모델 `p = w₂ · (w₁ · x)`를 써 보겠습니다. 입력 x에 w₁을 곱하고 다시 w₂를 곱해 예측 p를 내놓는 모델입니다. `x = 2`, `w₁ = 0.5`, `w₂ = 3`이고 정답은 `y = 5`입니다.

아래에 나오는 ∂L/∂w₂는 "w₂를 아주 조금 늘리면 loss가 얼마나 바뀌나"라는 뜻입니다. 이 값이 −4라면 w₂를 0.01 늘릴 때 loss가 0.04쯤 줄어듭니다. 음수가 나오면 늘려야 하고 양수가 나오면 줄여야 합니다.

1. 앞으로 계산합니다. h = 0.5 × 2 = 1, p = 3 × 1 = 3이고 loss는 (3 − 5)² = 4입니다.
2. 뒤에서부터 거슬러 오며 각 weight가 loss에 끼친 영향을 구합니다.
   - ∂L/∂p = 2(3 − 5) = −4
   - ∂L/∂w₂ = −4 × h = −4
   - ∂L/∂w₁ = −4 × w₂ × x = −4 × 3 × 2 = −24
3. learning rate 0.01을 곱해 고칩니다. w₁ = 0.5 + 0.24 = 0.74, w₂ = 3 + 0.04 = 3.04가 됩니다.
4. 다시 계산하면 loss가 0.25입니다. 한 걸음 만에 4에서 0.25로 줄었습니다.

2번처럼 뒤에서 앞으로 계산하는 방법을 backpropagation이라고 합니다. 앞에서 구한 값(−4)을 뒤에서 다시 쓰기 때문에 weight가 아무리 많아도 한 번 거슬러 오면 모두 구해집니다. PyTorch의 `loss.backward()`가 weight 수십억 개에 대해 이 일을 대신해 줍니다.

LLM의 loss로는 cross-entropy를 씁니다. 정답 단어에 준 확률이 낮을수록 벌점이 커집니다. 정답에 90%를 줬다면 벌점이 0.1 정도이고, 10%밖에 주지 않았다면 2.3입니다.

## Adam이 기억하는 두 가지

Adam은 weight마다 숫자 두 개를 기억합니다. 하나는 gradient가 요즘 어느 쪽을 향했는지, 다른 하나는 평소 크기가 얼마였는지입니다. 둘 다 최근 값을 더 무겁게 치는 평균입니다. 어제까지의 평균에 0.9를 곱하고 오늘 값에 0.1을 곱해 더하는 식으로 매번 갱신합니다. 이런 평균을 이동 평균이라고 합니다.

{{< eq tex="m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2" caption="Adam 논문의 notation" >}}
g_t | 이번 step의 gradient.
m_t | 1st moment. gradient의 이동 평균, 즉 momentum입니다.
v_t | 2nd moment. gradient 제곱의 이동 평균, 즉 이 weight의 gradient가 평소 얼마나 큰지입니다.
\beta_1, \beta_2 | 과거를 기억하는 비율. 논문 기본값은 0.9와 0.999입니다.
{{< /eq >}}

{{< eq tex="\hat m_t = \frac{m_t}{1-\beta_1^t},\quad \hat v_t = \frac{v_t}{1-\beta_2^t},\quad \theta_t = \theta_{t-1} - \alpha\,\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}" >}}
\hat m_t, \hat v_t | bias correction. m과 v가 0에서 출발해 초반에 너무 작은 것을 보정합니다.
\alpha | learning rate.
\frac{\hat m_t}{\sqrt{\hat v_t}} | 방향은 m, 크기는 √v로 나눔. gradient가 100인 weight와 0.01인 weight가 비슷한 보폭으로 움직입니다.
{{< /eq >}}

마지막 식에서 방향을 크기로 나눕니다. 첫 step의 gradient가 `[100, 0.01]`처럼 만 배 차이가 나도 실제로 움직이는 양은 둘 다 learning rate만큼입니다. 크기가 제각각인 weight를 learning rate 하나로 다룰 수 있는 비결이 이 나눗셈입니다.

AdamW는 여기에 weight decay를 더합니다. 매번 weight를 0 쪽으로 살짝 당겨서 숫자가 멋대로 커지지 않게 하는 장치입니다. gradient에 섞어 넣으면 앞의 나눗셈 때문에 효과가 틀어져서 따로 적용합니다.

{{< widget name="optimizer" >}}

좁은 골짜기를 고르고 learning rate를 올려 보세요. SGD가 가장 먼저 튕겨 나갑니다. β를 0으로 내리면 Momentum이 SGD와 똑같이 움직입니다.

## 학습하는 동안 보폭도 바뀐다

learning rate는 처음부터 끝까지 같은 값을 쓰지 않습니다. 처음 수천 step은 0에서 천천히 올립니다(warmup). Adam이 기억하는 두 숫자가 아직 부정확한 때라서 크게 움직이면 위험합니다. 뒤로 갈수록 보폭을 줄여 골짜기 바닥에 자리를 잡게 합니다(decay).

gradient가 유난히 큰 batch가 섞여 있으면 정해 둔 크기로 줄입니다(gradient clipping). 이상한 데이터 한 묶음이 모델을 망치지 못하게 막는 안전띠입니다.

## Muon은 행렬을 행렬로 본다

Adam은 weight를 낱개 숫자로 봅니다. 그런데 LLM의 weight는 대부분 행렬입니다. 행렬 하나는 여러 방향의 움직임을 겹쳐 놓은 것으로 볼 수 있고, 방향마다 세기가 있습니다. 이 세기를 singular value라고 합니다. gradient 행렬을 이렇게 나눠 보면 몇 개의 큰 방향이 움직임을 거의 독차지하고, 나머지 방향은 배울 기회를 얻지 못합니다.

회의에서 목소리 큰 한 명만 말하는 상황과 비슷합니다. 목소리 크기가 `[10, 1, 0.1]`이면 첫 번째 사람 말만 들립니다. Muon은 의견의 내용은 그대로 두고 목소리 크기를 모두 1로 맞춥니다.

{{< eq tex="M = U\Sigma V^\top \;\longrightarrow\; UV^\top" >}}
M | momentum이 쌓인 gradient 행렬.
\Sigma | singular value들. 이것을 전부 1로 바꾸는 것이 orthogonalization입니다.
{{< /eq >}}

화살표 왼쪽은 행렬을 방향($U$, $V$)과 세기($\Sigma$)로 나눈 모습이고, 오른쪽은 세기를 모두 1로 바꿔 방향만 남긴 모습입니다. 이렇게 하면 작은 목소리도 큰 목소리만큼 weight를 움직입니다.

이 분해(SVD)를 그대로 하면 GPU에서 느립니다. 그래서 행렬 곱만 되풀이해 같은 결과에 다가가는 Newton-Schulz iteration을 씁니다. 행렬 곱은 GPU가 가장 잘하는 계산입니다. DeepSeek-V4 보고서의 식 (28)에 이 방법이 나옵니다. 식을 외울 필요는 없고, 같은 계산을 열 번쯤 되풀이하면 세기가 모두 1로 모인다는 것만 알면 됩니다.

{{< eq tex="M_k = aM_{k-1} + b(M_{k-1}M_{k-1}^\top)M_{k-1} + c(M_{k-1}M_{k-1}^\top)^2 M_{k-1}" >}}
M_0 = M / \|M\|_F | 먼저 크기를 줄여 가장 큰 singular value가 1을 넘지 않게 합니다.
(a, b, c) | V4는 처음 8번은 (3.4445, −4.7750, 2.0315)로 빠르게, 마지막 2번은 (2, −1.5, 0.5)로 정확하게 1에 맞춥니다.
{{< /eq >}}

숫자를 넣어 보면 세 목소리의 크기가 정말 1로 모입니다.

| iteration | singular values |
|---|---|
| 시작 (normalize 전) | 10, 1, 0.1 |
| 1 | 0.705, 0.338, 0.034 |
| 4 | 1.103, 1.097, 1.090 |
| 10 | 1.000, 1.000, 1.000 |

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

DeepSeek-V4가 모든 weight에 Muon을 쓰지는 않습니다. embedding과 prediction head, mHC의 bias와 gating factor, RMSNorm의 weight는 AdamW로 학습하고 나머지를 Muon으로 학습합니다. 행렬로 볼 이유가 있는 것만 Muon에 맡긴다고 기억하면 됩니다.

gradient는 weight를 고칠 때만 쓰이지 않습니다. 공격자가 입력 문장에 대한 gradient를 구해 문장을 고치면 안전장치를 뚫는 [GCG](/papers/gcg/) 공격이 됩니다.
