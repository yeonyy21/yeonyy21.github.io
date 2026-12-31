---
title: "Residual과 normalization, 수십 층을 쌓아도 무너지지 않는 이유"
linkTitle: "Residual과 normalization"
description: "layer를 깊게 쌓으려면 더하기와 크기 맞추기가 필요합니다. ResNet의 덧셈부터 DeepSeek-V4와 Qwen4가 새로 고친 구조까지 봅니다."
terms: [layer, gradient, vector, ffn, attention, parameter]
weight: 11
stage: 1
icon: "🛣️"
components: [residual]
widgets: [direction-ablation]
models: [deepseek-v4-pro, qwen4-35b-a3b, kimi-k3]
refs:
  papers:
    - { t: "Deep Residual Learning for Image Recognition", who: "He et al.", y: 2015, arxiv: "1512.03385", note: "residual connection의 원 논문(ResNet)." }
    - { t: "Root Mean Square Layer Normalization", who: "Zhang, Sennrich", y: 2019, arxiv: "1910.07467", note: "평균을 빼지 않아도 된다는 관찰. 지금 LLM의 표준." }
    - { t: "On Layer Normalization in the Transformer Architecture", who: "Xiong et al.", y: 2020, arxiv: "2002.04745", note: "Post-Norm과 Pre-Norm의 gradient 크기를 비교 분석." }
    - { t: "Hyper-Connections", who: "Zhu et al.", y: 2024, arxiv: "2409.19606", note: "residual stream을 여러 갈래로 넓히는 아이디어." }
    - { t: "mHC: Manifold-Constrained Hyper-Connections", who: "Xie et al.", y: 2025, arxiv: "2512.24880", note: "DeepSeek-V4가 채택한, 폭주하지 않는 Hyper-Connections." }
  code:
    - { repo: "huggingface/transformers", ref: "d21dedb0b9e270a24da1f0df4cc169510b54dd8d", path: "src/transformers/models/llama/modeling_llama.py", line: 53, fn: "LlamaRMSNorm", what: "RMSNorm의 실제 구현. 계산은 세 줄이 전부입니다." }
    - { repo: "huggingface/transformers", ref: "d21dedb0b9e270a24da1f0df4cc169510b54dd8d", path: "src/transformers/models/qwen4_moe/modeling_qwen4_moe.py", line: 1511, fn: "Qwen4MoeTextGatedResidual", what: "4갈래 residual을 gate로 섞고 다시 주입하는 Qwen4의 구현." }
---

layer를 많이 쌓으면 모델이 똑똑해질 것 같지만, 그냥 쌓으면 학습이 되지 않습니다. 2015년에 나온 ResNet이 덧셈 하나로 이 문제를 풀었고, 지금의 LLM도 모두 그 덧셈을 씁니다. 이 덧셈을 residual connection이라고 합니다. 여기에 숫자의 크기를 맞춰 주는 normalization이 짝으로 붙습니다.

10년 가까이 그대로이던 이 부분이 요즘 다시 바뀌고 있습니다. DeepSeek-V4, Kimi K3, Qwen4가 저마다 다른 방법으로 손을 댔습니다. 먼저 기본 모양을 보고 새 구조로 넘어가겠습니다.

## 지우지 않고 덧붙이는 메모장

80명이 문서 하나를 차례로 고친다고 해 봅시다. 앞사람 글을 지우고 새로 쓰게 하면 한 명만 실수해도 문서가 망가집니다. 원문은 두고 각자 메모를 덧붙이게 하면 그럴 일이 없습니다. 할 말이 없는 사람은 빈 메모를 내면 됩니다.

모델의 layer도 두 번째 방식으로 일합니다. 들어온 값을 새로 만들지 않고, 바꿀 만큼만 계산해서 더합니다. 모든 layer가 함께 읽고 쓰는 이 메모장을 residual stream이라고 부릅니다.

숫자로 보면 이렇습니다. 어떤 단어의 값이 `[2.0, −1.0]`으로 들어왔고 layer가 계산한 메모가 `[0.3, 0.1]`이라면, 다음 layer는 둘을 더한 `[2.3, −0.9]`를 받습니다. 원래 내용이 거의 그대로 남아 있고 바뀐 만큼만 얹혔습니다. 식으로 적으면 아래와 같습니다. $x_l$이 들어온 값, $F_l(x_l)$이 메모입니다.

{{< eq tex="x_{l+1} = x_l + F_l(x_l)" >}}
x_l \in \mathbb{R}^{d} | l번째 layer에 들어온 residual stream (token 하나 기준).
F_l | attention 또는 FFN. 입력 전체를 새로 만드는 대신 바꿀 양(residual) 만 계산합니다.
{{< /eq >}}

덧셈은 학습할 때 더 큰 힘을 냅니다. 모델은 답을 틀리면 어느 숫자를 어느 쪽으로 고쳐야 하는지 계산하는데, 이 신호를 gradient라고 합니다. gradient는 정답과 비교하는 맨 뒤에서 출발해 layer를 거꾸로 지나옵니다. 덧셈이 없으면 지날 때마다 값이 곱해집니다. 한 층에 0.9배씩만 줄어도 80층 뒤에는 0.9⁸⁰, 약 0.0002배가 됩니다. 귓속말을 80명이 이어서 전하면 마지막 사람에게는 거의 들리지 않습니다. 앞쪽 layer는 배울 신호를 거의 받지 못합니다.

덧셈이 있으면 신호가 지나는 길이 하나 더 생깁니다. layer 안을 지나는 길에서 신호가 약해져도, 덧셈으로 건너뛰는 길에서는 줄지 않고 맨 앞까지 내려갑니다. 아래 식의 $I$가 그 건너뛰는 길입니다. ∂ 기호는 "이것을 조금 바꾸면 저것이 얼마나 바뀌나"를 뜻합니다.

{{< eq tex="\frac{\partial x_{l+1}}{\partial x_l} = I + \frac{\partial F_l}{\partial x_l}" >}}
I | 덧셈에서 나온 identity. F의 gradient가 0에 가까워도 이 항은 살아남습니다.
{{< /eq >}}

## 커지는 숫자를 맞추는 RMSNorm

계속 더하기만 하면 값이 점점 커집니다. 값이 커지면 다음 계산이 한쪽으로 쏠리거나 아예 넘쳐 버립니다. 그래서 layer에 넣기 전에 크기를 한 번 맞춥니다. 소리 크기가 제각각인 녹음 파일도 음량부터 맞추고 듣습니다. `x = [2, −1, 4, 3]`에 두 방식을 써 보면 차이가 보입니다.

| 방식 | 하는 일 | 결과 |
|---|---|---|
| LayerNorm | 평균 2.0을 빼고 표준편차 1.87로 나눔 | [0, −1.60, 1.07, 0.53] |
| RMSNorm | RMS 2.74로 나누기만 함 | [0.73, −0.37, 1.46, 1.10] |

LayerNorm은 평균을 빼고 나누고, RMSNorm은 나누기만 합니다. 나누는 값인 RMS는 숫자들의 평균적인 크기입니다. 제곱해서 평균을 내고 다시 루트를 씌웁니다. 예시에서는 (4 + 1 + 16 + 9) ÷ 4 = 7.5이고, 루트를 씌우면 2.74입니다. 평균을 빼지 않아도 성능이 거의 같다는 것이 알려지면서 지금 LLM은 대부분 계산이 적은 RMSNorm을 씁니다.

{{< eq tex="\mathrm{RMSNorm}(x)_i = \frac{x_i}{\sqrt{\frac{1}{d}\sum_{j=1}^{d} x_j^2 + \epsilon}}\; g_i" caption="RMSNorm은 '평균 빼기'를 생략한다. 계산이 줄어들고 성능은 유지된다." >}}
\sqrt{\frac{1}{d}\sum_j x_j^2} | root mean square. vector의 평균적인 크기입니다.
g_i | 학습되는 gain. normalize한 뒤 차원마다 필요한 크기로 다시 조절합니다.
\epsilon | 0으로 나누는 것을 막는 작은 값.
{{< /eq >}}

{{< codenote repo="huggingface/transformers" path="src/transformers/models/llama/modeling_llama.py" fn="LlamaRMSNorm.forward" line="53" branch="d21dedb0b9e270a24da1f0df4cc169510b54dd8d" >}}
수식과 한 줄씩 대응됩니다. 제곱 때문에 overflow가 나기 쉬워서 계산만 FP32로 합니다.
{{< /codenote >}}

```python
hidden_states = hidden_states.to(torch.float32)              # 제곱 전에 정밀도 확보
variance = hidden_states.pow(2).mean(-1, keepdim=True)       # 평균 제곱
hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)  # 1/√ 를 곱함
return self.weight * hidden_states.to(input_dtype)           # gain g
```

### normalization을 어디에 둘까

처음 나온 Transformer는 `Norm(x + F(x))`처럼 더한 다음에 크기를 맞췄습니다(Post-Norm). 이러면 메모장 전체가 layer마다 한 번씩 손을 탑니다. 요즘 모델은 `x + F(Norm(x))`로 씁니다(Pre-Norm). 메모장은 그대로 두고 layer에 넣을 복사본만 맞추는 방식입니다. Xiong et al. (2020)은 Pre-Norm이면 learning rate를 천천히 올리는 준비 단계 없이도 학습이 안정적이라고 보고했습니다.

### attention 안쪽에 한 번 더

attention은 query와 key라는 두 숫자 묶음을 곱해 점수를 냅니다. 학습이 길어지면 둘의 크기가 커지면서 점수가 튑니다. 그래서 둘에도 RMSNorm을 걸고, 이것을 QK-Norm이라고 부릅니다. Qwen4, Gemma 4, MiniMax-M3, DeepSeek-V4가 모두 씁니다. DeepSeek-V4 보고서에는 QK-Norm을 넣은 뒤로 Muon과 같이 쓰던 QK-Clip이 필요 없어졌다고 적혀 있습니다.

## 거절하는 태도도 방향 하나에 적혀 있다

residual stream은 모든 layer가 읽는 곳이라서, 어떤 개념은 특정한 방향의 숫자로 적혀 있습니다. 방향이라는 말은 지도를 떠올리면 쉽습니다. 북쪽으로 간 거리와 동쪽으로 간 거리를 따로 적듯이, 모델도 "이 문장이 얼마나 위험한가" 같은 내용을 어느 한 방향으로 간 거리로 적어 둡니다. 그 방향의 값만 0으로 만들면 모델이 그 개념을 잊은 것처럼 행동합니다.

{{< widget name="direction-ablation" >}}

보안에서 이 성질이 문제가 됩니다. 모델이 위험한 부탁을 거절하는 태도도 거의 한 방향에 적혀 있어서, 뺄셈 한 번으로 거절을 지운 연구가 있습니다. [Refusal Direction](/papers/refusal-direction/) 노트에서 자세히 다룹니다.

## 메모장을 네 권으로 늘린 모델들

여기부터는 2025년 이후에 나온 구조입니다. 처음 읽는다면 메모장을 네 권으로 늘렸다는 것까지만 기억하고 마지막 표로 건너뛰어도 됩니다.

### Hyper-Connections

`x + F(x)`가 메모장 한 권이라면 Hyper-Connections(HC)는 여러 권을 두고 서로 섞는 비율까지 학습합니다. 메모장 한 권을 코드에서는 차선이라고 부르기도 합니다. 도로에 차선이 여러 개면 한 차선이 막혀도 다른 차선으로 가듯이, 정보가 지나갈 길을 늘린 구조입니다.

{{< eq tex="X_{l+1} = B_l X_l + C_l\, \mathcal{F}_l(A_l X_l)" caption="DeepSeek-V4 보고서 식 (1)" >}}
X_l \in \mathbb{R}^{n_{hc} \times d} | 차선이 $n_{hc}$개인 residual state. V4와 Qwen4 모두 4개입니다.
A_l \in \mathbb{R}^{1 \times n_{hc}} | 여러 차선을 섞어 layer에 넣을 입력 하나를 만듭니다. layer 내부 크기는 그대로 d입니다.
C_l \in \mathbb{R}^{n_{hc} \times 1} | layer 출력을 각 차선에 얼마나 쓸지.
B_l \in \mathbb{R}^{n_{hc} \times n_{hc}} | 차선끼리 섞는 행렬. 원래 residual은 이것이 1(identity)인 경우입니다.
{{< /eq >}}

문제는 섞는 행렬 $B_l$입니다. 1.1을 60번 곱하면 300이 넘듯이, 행렬도 수십 번 곱하다 보면 값이 터지기 쉽습니다. 곱해도 아무것도 바뀌지 않는 행렬을 identity라고 하는데, 숫자 1과 같은 역할이고 원래 residual이 여기에 해당합니다. 이 identity에 표준편차 0.2짜리 noise를 조금 섞은 4×4 행렬 60개를 곱해 보면 크기가 15배쯤으로 불어납니다.

### DeepSeek-V4의 mHC

DeepSeek은 $B_l$에 규칙을 걸었습니다. 모든 행의 합과 모든 열의 합이 1이고, 음수가 없어야 합니다. 이런 행렬을 doubly stochastic matrix라고 합니다.

물통 네 개의 물을 서로 옮겨 담는다고 생각하면 쉽습니다. 각 통에서 나간 물을 모두 합치면 100%이고 들어온 비율도 합치면 100%라면, 몇 번을 옮겨도 물이 늘어나지 않습니다.

이런 행렬은 Sinkhorn-Knopp algorithm으로 만듭니다. exp로 모두 양수로 바꾼 다음, 열의 합을 1로 맞추고 행의 합을 1로 맞추는 일을 되풀이합니다. V4는 20번 합니다.

```python
import numpy as np
B = np.array([[2,0,0,-1],[0,1.5,.5,0],[0,0,2,0],[1,0,0,1.]])   # 제약 없는 학습 parameter
M = np.exp(B)                                   # 전부 양수로
for _ in range(20):
    M = M / M.sum(0, keepdims=True)             # 열의 합 = 1
    M = M / M.sum(1, keepdims=True)             # 행의 합 = 1
print(M.sum(0), M.sum(1))                       # [1 1 1 1] [1 1 1 1]
print(np.linalg.norm(M, 2))                     # 1.0  ← 가장 많이 늘려도 1배
```

이런 행렬끼리는 곱해도 같은 규칙을 지킵니다. 그래서 layer를 몇 층 쌓든 값이 터지지 않습니다.

### Qwen4의 Gated Residual

Qwen4도 메모장을 네 권 쓰지만 서로 섞지는 않습니다. 읽을 때와 쓸 때 문(gate)을 달아 얼마나 통과시킬지 조절합니다. gate는 0이면 닫히고 1이면 다 열리는 숫자를 곱하는 장치입니다. 물의 양을 조절하는 수도꼭지라고 보면 됩니다.

{{< codenote repo="huggingface/transformers" path="src/transformers/models/qwen4_moe/modeling_qwen4_moe.py" fn="Qwen4MoeTextGatedResidual" line="1511" branch="d21dedb0b9e270a24da1f0df4cc169510b54dd8d" >}}
읽을 때는 차선과 차원마다 sigmoid gate를 곱해 평균냅니다. gate는 rank 256짜리 병목으로 만들어 parameter를 아낍니다.
쓰기: layer 출력에 차선별 비율(0~2)을 곱해 원래 값에 더합니다.
{{< /codenote >}}

```python
hyper_input_normed = self.hc_norm(hyper_input)                          # 차선별 RMSNorm
w = F.silu(self.input_mix_weight_down(hyper_input_normed) / self.hc_count)   # 4·2048 → 256
w = torch.sigmoid(self.input_mix_weight_up(w))                          # 256 → 4·2048, 읽기 gate
mixed_input = (w.unflatten(-1, (4, 2048)) * hyper_input_normed.unflatten(-1, (4, 2048))).mean(-2)
injection_weights = 2 * torch.sigmoid(self.block_inject_weight(hyper_input_normed) / self.hc_count)
# layer 실행 후: hidden = hyper_input + layer_out[:, None, :] * injection_weights[..., None]
```

읽기 쉽게 변수 이름을 줄였고, `hc_count = 4`와 `hidden_size = 2048`은 숫자로 바꿔 적었습니다.

지금까지 나온 방식을 나란히 놓으면 이렇습니다.

| 방식 | 차선 수 | 차선끼리 섞기 $B_l$ | 쓰는 모델 |
|---|---|---|---|
| Residual | 1 | 없음 | Llama, Qwen3, GLM-5.3 등 |
| HC | n | 자유로운 학습 행렬 | 연구 |
| mHC | 4 | doubly stochastic | DeepSeek-V4 |
| Gated Residual | 4 | identity + 읽기·쓰기 gate | Qwen4 |

Kimi K3의 model card에는 Attention Residuals(AttnRes)라는 방식이 나옵니다. 앞 layer들의 출력을 다 더하지 않고 골라서 읽는 설계입니다. [Attention Residuals 노트](/papers/attention-residuals/)에서 그림과 숫자로 풀었습니다.

메모장에 실제로 무엇을 쓰는지는 [Attention](/foundations/attention/)과 [Transformer Block](/foundations/transformer-block/)에서 이어집니다.
