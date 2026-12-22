---
title: "Residual Stream과 Normalization — 깊은 모델이 무너지지 않는 이유"
linkTitle: "Residual · Normalization"
description: "x + f(x)부터 RMSNorm, Pre-Norm, QK-Norm, Hyper-Connections, DeepSeek-V4의 mHC, Qwen4의 Gated Residual까지."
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
    - { repo: "huggingface/transformers", ref: "d21dedb0b9e270a24da1f0df4cc169510b54dd8d", path: "src/transformers/models/llama/modeling_llama.py", line: 53, fn: "LlamaRMSNorm", what: "RMSNorm의 실제 구현. 핵심은 세 줄입니다." }
    - { repo: "huggingface/transformers", ref: "d21dedb0b9e270a24da1f0df4cc169510b54dd8d", path: "src/transformers/models/qwen4_moe/modeling_qwen4_moe.py", line: 1511, fn: "Qwen4MoeTextGatedResidual", what: "4갈래 residual을 gate로 섞고 다시 주입하는 Qwen4의 구현." }
---

**Residual connection은 layer의 출력을 입력에 "더하는" 연결이고, normalization은 그 값의 크기를 일정하게 맞추는 장치입니다.** 이 둘이 없으면 수십 개 layer를 쌓는 것 자체가 불가능합니다. 2015년에 나온 뒤 거의 그대로였던 이 부분이 2025~2026년에 다시 바뀌고 있습니다. DeepSeek-V4의 mHC, Kimi K3의 Attention Residuals, Qwen4의 Gated Residual이 모두 이 자리를 다시 설계한 것입니다.

## 1. 쉬운 비유: 공용 메모장

{{< analogy title="덮어쓰기 vs 덧붙이기" >}}
80명이 문서 하나를 차례로 고친다고 합시다.

- **덮어쓰기** 방식이면 앞사람의 내용은 뒷사람이 다시 쓰는 순간 사라집니다. 한 명만 실수해도 전부 망가집니다.
- **덧붙이기** 방식이면 원문은 그대로 있고, 각자 메모를 **추가**만 합니다. 할 말이 없으면 0을 더하면 됩니다.

Residual connection은 덧붙이기 방식입니다. 그래서 이 메모장을 **residual stream**이라고 부릅니다. 모든 layer가 여기서 읽고 여기에 씁니다.
{{< /analogy >}}

{{< eq tex="x_{l+1} = x_l + F_l(x_l)" >}}
x_l \in \mathbb{R}^{d} | l번째 layer에 들어온 residual stream (token 하나 기준).
F_l | attention 또는 FFN. 입력 전체를 새로 만드는 대신 **바꿀 양(residual)** 만 계산합니다.
{{< /eq >}}

gradient 입장에서 보면 더 분명합니다. 덧셈이 없으면 gradient는 layer를 지날 때마다 곱해집니다. 매번 0.9배만 되어도 80 layer 뒤에는 0.9⁸⁰ ≈ **0.0002배**입니다. 덧셈이 있으면 미분에 항상 **1**이 더해져서, gradient가 막히지 않고 맨 앞까지 가는 고속도로가 생깁니다.

{{< eq tex="\frac{\partial x_{l+1}}{\partial x_l} = I + \frac{\partial F_l}{\partial x_l}" >}}
I | 덧셈에서 나온 identity. F의 gradient가 0에 가까워도 이 항은 살아남습니다.
{{< /eq >}}

## 2. Normalization: LayerNorm에서 RMSNorm으로

계속 더하기만 하면 값이 점점 커집니다. 그래서 layer에 넣기 전에 크기를 맞춥니다. `x = [2, −1, 4, 3]`으로 두 방식을 비교해 보겠습니다.

| 방식 | 하는 일 | 결과 |
|---|---|---|
| LayerNorm | 평균 2.0을 빼고 표준편차 1.87로 나눔 | [0, −1.60, 1.07, 0.53] |
| **RMSNorm** | RMS 2.74로 나누기만 함 | [0.73, −0.37, 1.46, 1.10] |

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

### 어디에 둘까: Post-Norm vs Pre-Norm

원래 Transformer는 `Norm(x + F(x))`, 즉 더한 **뒤에** normalize했습니다(Post-Norm). 이러면 고속도로 한가운데 매번 요금소가 생깁니다. 지금의 LLM은 대부분 `x + F(Norm(x))`, 즉 **Pre-Norm**입니다. residual stream은 건드리지 않고 F에 들어가는 복사본만 normalize합니다. Xiong et al. (2020)은 Pre-Norm이면 learning rate warmup 없이도 학습이 안정적이라는 것을 보였습니다.

### QK-Norm: attention 안쪽에도

학습이 길어지면 query와 key의 크기가 커져 attention logit이 폭주합니다. 그래서 Q와 K에도 RMSNorm을 겁니다. Qwen4, Gemma 4, MiniMax-M3, DeepSeek-V4가 모두 이렇게 합니다. DeepSeek-V4 보고서는 이 덕분에 Muon과 함께 쓰던 QK-Clip이 필요 없어졌다고 설명합니다.

## 3. Residual stream에는 "방향"이 있다

residual stream은 모두가 읽는 공용 공간이므로, 어떤 개념은 특정 <strong>방향(direction)</strong>으로 적혀 있습니다. 그 방향 성분을 빼면 그 개념이 사라집니다.

{{< widget name="direction-ablation" >}}

이것이 [Refusal Direction](/papers/refusal-direction/) 공격의 원리입니다. 모델의 "거절"이 한 방향으로 적혀 있기 때문에, `x − (x·r̂)r̂` 한 번으로 지워집니다.

## 4. Residual을 다시 설계하다 (2024–2026)

### Hyper-Connections: 1차선을 n차선으로

`x + F(x)`는 1차선 도로입니다. <strong>Hyper-Connections (HC)</strong>는 residual stream을 $n_{hc}$개 차선으로 늘리고, 차선끼리 섞는 비율을 학습합니다.

{{< eq tex="X_{l+1} = B_l X_l + C_l\, \mathcal{F}_l(A_l X_l)" caption="DeepSeek-V4 보고서 식 (1)" >}}
X_l \in \mathbb{R}^{n_{hc} \times d} | 차선이 $n_{hc}$개인 residual state. V4와 Qwen4 모두 4개입니다.
A_l \in \mathbb{R}^{1 \times n_{hc}} | 여러 차선을 섞어 layer에 넣을 입력 하나를 만듭니다. layer 내부 크기는 그대로 d입니다.
C_l \in \mathbb{R}^{n_{hc} \times 1} | layer 출력을 각 차선에 얼마나 쓸지.
B_l \in \mathbb{R}^{n_{hc} \times n_{hc}} | 차선끼리 섞는 행렬. **원래 residual은 이것이 1(identity)인 경우**입니다.
{{< /eq >}}

문제는 $B_l$입니다. identity가 아닌 행렬을 수십 번 곱하면 값이 폭주할 수 있습니다. identity에 작은 noise(표준편차 0.2)를 더한 4×4 행렬 60개를 곱해 보면 크기가 약 15배로 커집니다.

### mHC: 합이 항상 1이 되게 묶기

DeepSeek의 <strong>mHC (Manifold-Constrained Hyper-Connections)</strong>는 $B_l$을 **doubly stochastic matrix**, 즉 모든 행의 합과 모든 열의 합이 1이고 음수가 없는 행렬로 제한합니다.

{{< analogy title="물통 네 개에 물 나누기" >}}
물통 네 개의 물을 서로 옮겨 담습니다. "각 통에서 나간 물의 합 = 100%"(열), "각 통에 들어온 비율의 합 = 100%"(행)라면, 아무리 여러 번 옮겨도 물의 **총량은 늘지 않습니다**. doubly stochastic 조건이 바로 이 규칙입니다.
{{< /analogy >}}

이런 행렬을 만드는 방법이 **Sinkhorn-Knopp algorithm**입니다. exp로 양수를 만든 다음, "열의 합을 1로 → 행의 합을 1로"를 반복합니다. V4는 20번 반복합니다.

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

spectral norm이 1을 넘지 않고, 이런 행렬끼리는 **곱해도 같은 성질이 유지**되므로 layer를 아무리 쌓아도 폭주하지 않습니다.

### Qwen4의 Gated Residual

Qwen4도 4갈래를 쓰지만 방법이 다릅니다. $B_l$은 아예 두지 않고(= identity), **읽을 때와 쓸 때 gate**를 겁니다.

{{< codenote repo="huggingface/transformers" path="src/transformers/models/qwen4_moe/modeling_qwen4_moe.py" fn="Qwen4MoeTextGatedResidual" line="1511" branch="d21dedb0b9e270a24da1f0df4cc169510b54dd8d" >}}
읽기: 차선·차원마다 sigmoid gate를 곱해 평균냅니다. gate는 rank 256짜리 병목으로 만들어 parameter를 아낍니다.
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

(읽기 쉽게 변수명을 줄이고 `hc_count = 4`, `hidden_size = 2048`을 숫자로 적었습니다.)

| 방식 | 차선 수 | 차선끼리 섞기 $B_l$ | 쓰는 모델 |
|---|---|---|---|
| Residual | 1 | 없음 | Llama, Qwen3, GLM-5.3 등 |
| HC | n | 자유로운 학습 행렬 | 연구 |
| **mHC** | 4 | doubly stochastic | DeepSeek-V4 |
| **Gated Residual** | 4 | identity + 읽기·쓰기 gate | Qwen4 |

Kimi K3는 model card에서 <strong>Attention Residuals (AttnRes)</strong>를 쓴다고 밝힙니다. 이전 layer들의 출력을 단순히 더하지 않고 골라서 읽는 방향의 설계입니다.

## 정리: 다음에 볼 것

- 이 stream 위에서 읽고 쓰는 두 주인공: [Attention](/foundations/attention/), [Transformer Block · FFN](/foundations/transformer-block/)
- mHC와 함께 쓰인 optimizer: [Optimization · Muon](/foundations/optimization/)
- 전체 그림: [DeepSeek-V4 노트](/papers/deepseek-v4/), [Qwen4 해부](/papers/qwen4/)
