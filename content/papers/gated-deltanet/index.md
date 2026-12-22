---
title: "Gated Delta Networks: Improving Mamba2 with Delta Rule"
title_ko: "잊기와 고쳐 쓰기를 합치다 — Gated DeltaNet"
date: 2026-12-22
kind: theory
field: "Attention · Architecture"
arxiv: "2412.06464"
authors: "Songlin Yang, Jan Kautz, Ali Hatamizadeh"
venue: "ICLR 2025"
year: 2024
status: done
difficulty: 4
targets: [attention, kv-cache]
keywords: ["linear attention", "delta rule", "gating", "Mamba2", "recurrent state"]
contribution: "Mamba2의 gate(전체를 흐리게)와 DeltaNet의 delta rule(하나만 고치기)이 서로 보완적이라는 것을 보이고, 둘을 합친 식과 병렬 학습 알고리즘을 제시했습니다."
models: [qwen4-35b-a3b, kimi-k3]
foundations: [linear-attention, efficient-attention, kv-cache]
concepts: [attention, kv-cache, qkv]
description: "Gated DeltaNet 논문을 칠판 비유와 숫자 예시로 풀고, S-NIAH 결과가 왜 그렇게 나오는지 설명합니다. Qwen4와 Kimi K3의 뿌리입니다."
tldr: "Linear attention은 고정된 크기의 메모에 모든 것을 적습니다. Mamba2는 메모 **전체를 흐리게** 할 수 있고, DeltaNet은 **한 항목만 고칠** 수 있습니다. Gated DeltaNet은 둘을 합쳤고, 이 아이디어가 2026년의 Qwen4와 Kimi K3로 이어졌습니다."
links:
  - { name: "공식 코드", url: "https://github.com/NVlabs/GatedDeltaNet" }
  - { name: "flash-linear-attention", url: "https://github.com/fla-org/flash-linear-attention" }
code:
  repo: "fla-org/flash-linear-attention"
  license: "MIT"
  branch: "7b7d446077bf1ee715a46f138ba6123e1304802e"
  files:
    - { path: "fla/ops/gated_delta_rule/naive.py", fn: "naive_recurrent_gated_delta_rule", line: 13, what: "식을 그대로 옮긴 for loop. 이해하기 가장 좋은 버전." }
    - { path: "fla/ops/gated_delta_rule/naive.py", fn: "naive_chunk_gated_delta_rule", line: 67, what: "같은 결과를 chunk 단위로 병렬 계산하는 버전." }
  reimpl: true
tags: [linear-attention, architecture, long-context]
---

{{< pass >}}

## 세 줄 요약
{{< tldr >}}
1. **문제**: linear attention은 빠르지만 긴 글에서 정보를 정확히 꺼내는 일에 약하다.
2. **방법**: 빠르게 지우는 **gate**와 정확히 고치는 **delta rule**을 한 식에 합친 gated delta rule. GPU에서 병렬로 학습하는 방법도 함께 제시한다.
3. **결과**: 언어 모델링, 상식 추론, 긴 문맥 검색에서 Mamba2와 DeltaNet을 대부분 앞섰다. 일반 attention과 섞은 hybrid는 Transformer보다도 좋았다.
{{< /tldr >}}

## 이 논문 이전에는

일반 attention은 모든 K, V를 보관합니다. **Linear attention**은 그 대신 고정된 크기의 행렬 하나에 계속 더합니다. 길이가 아무리 길어도 메모리가 늘지 않습니다.

$$\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t\mathbf{k}_t^\top$$

문제는 더하기만 한다는 것입니다. 칠판에 지우개 없이 계속 덧쓰면 결국 아무것도 읽을 수 없습니다. 두 가지 해결책이 나와 있었습니다.

| | 할 수 있는 것 | 못 하는 것 |
|---|---|---|
| **Mamba2** (gate) | 칠판 **전체**를 한꺼번에 흐리게 | 특정 항목만 골라 고치기 |
| **DeltaNet** (delta rule) | **한 항목만** 정확히 고치기 | 주제가 바뀌었을 때 빠르게 전부 지우기 |

## 핵심 아이디어

{{< analogy title="물걸레와 지우개" >}}
회의실 칠판을 떠올려 보세요.

- 다음 회의가 시작되면 **물걸레**로 전체를 닦습니다. (gate)
- 숫자 하나가 바뀌면 **지우개**로 그 부분만 고칩니다. (delta rule)

둘 중 하나만 있으면 불편합니다. 논문의 주장은 단순합니다. **둘 다 두자.**
{{< /analogy >}}

## 방법 — 논문 따라 읽기

### Gated delta rule

{{< eq tex="\mathbf{S}_t = \mathbf{S}_{t-1}\Big(\alpha_t\big(\mathbf{I} - \beta_t\mathbf{k}_t\mathbf{k}_t^\top\big)\Big) + \beta_t\mathbf{v}_t\mathbf{k}_t^\top" >}}
\alpha_t \in (0, 1) | 물걸레. 0에 가까우면 기억을 거의 지웁니다. token마다 모델이 정합니다.
\beta_t \in (0, 1) | 지우개의 세기. 1이면 k_t 자리의 옛 값을 완전히 새 값으로 바꿉니다.
\mathbf{I} - \beta_t\mathbf{k}_t\mathbf{k}_t^\top | k_t 방향의 내용만 덜어 냅니다.
{{< /eq >}}

두 부품을 끄고 켜 보면 이전 방법들이 특수한 경우로 나옵니다.

- α = 1이면 → **DeltaNet**
- (I − βkkᵀ)를 빼면 → **Mamba2**
- 둘 다 없으면 → 처음의 linear attention

아래에서 세 방법을 직접 비교해 보세요. 원리는 [Linear Attention 기초](/foundations/linear-attention/)에서 더 자세히 다룹니다.

{{< widget name="linear-attention" >}}

### 학습하면서 하는 학습

논문은 이 식을 **online learning**으로도 해석합니다. β는 learning rate이고, 식 전체는 "k_t를 넣으면 v_t가 나오도록 S를 한 step 학습"시키는 SGD입니다. 이 관점에서 α는 익숙한 **weight decay**입니다. 모델이 문장을 읽는 동안 작은 모델 하나를 실시간으로 학습시키고 있는 셈입니다.

### 병렬로 계산하기

식을 보면 t번째를 계산하려면 t−1번째가 필요합니다. 그대로 하면 RNN처럼 느립니다. 논문은 여러 token의 update를 한꺼번에 묶는 수학적 표현(WY representation)을 확장해, 문장을 **chunk로 잘라 chunk 안에서는 병렬로** 계산합니다.

## 실험 결과

### 이 표 하나면 충분하다

S-NIAH는 긴 글에 숨긴 정보를 찾는 시험입니다(1.3B 모델, 정확도 %).

| | 비밀번호 찾기 (반복되는 배경 글) | | 진짜 글 속 숫자 찾기 | |
|---|---|---|---|---|
| | 1K | 8K | 1K | 4K |
| Mamba2 | 99.2 | 30.4 | 99.4 | 56.2 |
| DeltaNet | 97.4 | **98.8** | 98.4 | 18.6 |
| **Gated DeltaNet** | 98.4 | 91.8 | **100.0** | **92.2** |

{{< callout type="insight" title="표를 읽는 법" >}}
왼쪽 시험은 배경이 **반복되는** 글이라 지울 것이 별로 없습니다. DeltaNet은 끝까지 기억하지만, Mamba2는 전체를 흐리는 버릇 때문에 비밀번호까지 잊습니다.

오른쪽은 배경이 **진짜 글**이라 버릴 정보가 많습니다. 이번에는 지우지 못하는 DeltaNet이 무너집니다. 두 능력을 모두 가진 Gated DeltaNet만 양쪽에서 버팁니다. "서로 보완한다"는 주장을 이보다 잘 보여주는 표는 없습니다.
{{< /callout >}}

### Hybrid가 더 좋다

실제 글에서 정보를 찾는 시험의 평균입니다.

| 모델 | 평균 정확도 |
|---|---|
| Mamba2 | 29.8 |
| Gated DeltaNet | 30.6 |
| Transformer++ | 37.0 |
| **Gated DeltaNet-H2** (Mamba2, GDN, sliding window attention을 섞음) | **40.1** |

순수한 linear 모델은 아직 Transformer에 못 미칩니다. 하지만 **섞으면** 넘어섭니다. 2026년의 모델들이 모두 hybrid인 이유가 이미 이 표에 있었습니다.

## 코드로 읽기

{{< codenote repo="fla-org/flash-linear-attention" path="fla/ops/gated_delta_rule/naive.py" fn="naive_recurrent_gated_delta_rule" line="13" branch="7b7d446077bf1ee715a46f138ba6123e1304802e" >}}
`h`가 논문의 S입니다(가로세로가 뒤바뀌어 있습니다). `g`는 α의 **log**라서 `exp()`를 합니다. 네 번째 줄에서 "지금 기억된 값"을 빼는 것이 delta rule의 정체입니다. **새 값이 아니라 차이만** 적습니다.
{{< /codenote >}}

```python
h = h.clone() * g[:, :, i].exp()[..., None, None]
b_beta = beta[:, :, i]
b_v = b_v - (h.clone() * b_k[..., None]).sum(-2)
b_v = b_v * b_beta[..., None]
h = h.clone() + b_k.unsqueeze(-1) * b_v.unsqueeze(-2)
```

같은 열쇠(key)에 값을 두 번 적어 보겠습니다. "비밀번호는 5" 다음에 "비밀번호는 3으로 변경"입니다.

```python
import numpy as np
k = np.array([1., 0]); vals = (5., 3.)
def run(alpha, beta, delta):
    S = np.zeros(2)                                        # 값이 1차원인 가장 작은 기억
    for v in vals:
        S = alpha * S
        S = S + beta * (v - (S @ k if delta else 0)) * k
    return S @ k
print(run(1, 1, False), run(.5, 1, False), run(1, 1, True))   # 8.0  5.5  3.0
```

더하기만 하면 8, 흐리게 하면 5.5, **delta rule만 정확히 3**을 답합니다.

## 한계와 이후 연구

- **고정된 크기의 한계**: 서로 다른 key가 state의 차원보다 많아지면 겹칠 수밖에 없습니다.
- **gate가 하나**: α_t는 head마다 숫자 하나입니다. Kimi Linear의 **KDA**는 이것을 channel마다 다른 값으로 넓혔습니다.
- **되돌릴 수 없음**: 이미 섞인 state에서 token 하나를 빼낼 수 없어서 prefix caching과 speculative decoding이 까다롭습니다.

## 2026년 모델에서의 흔적

| 모델 | 비율 | 나머지 |
|---|---|---|
| Qwen4-35B-A3B | 40 layer 중 **30** | Qwen Sparse Attention 10 |
| Kimi K3 | 93 layer 중 **69** (KDA) | Gated MLA 24 |

1.3B 실험 모델에서 시작한 아이디어가 2년 만에 조 단위 parameter 모델의 중심이 되었습니다. [Qwen4 해부](/papers/qwen4/)에서 실제 배치를 볼 수 있습니다.

## 남은 질문

{{< callout type="question" title="잊는 모델과 안전 규칙" >}}
system prompt의 규칙도 결국 이 고정된 크기의 state 안에 있습니다. 긴 대화 끝에서 gate가 state를 크게 흐리면 규칙도 함께 흐려질까요? hybrid 모델에서는 드문드문 있는 full attention layer가 규칙을 다시 읽어 줍니다. 공격자가 그 layer의 attention을 다른 곳으로 끌면 어떻게 될까요? 아직 충분히 연구되지 않은 질문입니다.
{{< /callout >}}
