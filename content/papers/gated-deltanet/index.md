---
title: "Gated Delta Networks: Improving Mamba2 with Delta Rule"
title_ko: "Gated DeltaNet, 물걸레와 지우개를 함께 쓰는 기억"
nav: "Gated DeltaNet"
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
description: "전체를 흐리는 gate와 한 줄만 고치는 delta rule을 합친 논문입니다. 칠판에 빗대어 식을 읽고, 표 하나로 효과를 확인합니다. Qwen4와 Kimi K3의 뿌리입니다."
terms: [linear-attention, delta-rule, qkv, attention, kv-cache]
tldr: "크기가 정해진 기억에 글을 고쳐 적을 때 전체를 닦는 방법과 한 곳만 고치는 방법을 합쳤습니다. 2026년의 Qwen4와 Kimi K3로 이어진 아이디어입니다."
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

회의실 칠판을 떠올려 보세요. 다음 회의가 시작되면 물걸레로 전체를 닦습니다. 숫자 하나가 바뀌면 지우개로 그 부분만 고칩니다. 둘 중 하나만 있으면 불편합니다.

일반 attention은 읽은 단어를 모두 따로 적어 두고 필요할 때 다시 봅니다. 정확하지만 글이 길수록 적어 둘 자리가 늘어납니다. [Linear attention](/foundations/linear-attention/)은 읽은 내용을 크기가 정해진 행렬 하나에 계속 더합니다. 글이 길어져도 메모리가 늘지 않지만, 지우개 없이 덧쓰기만 하면 결국 아무것도 읽지 못하게 됩니다.

$$\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t\mathbf{k}_t^\top$$

S가 칠판이고 t는 몇 번째 단어인지를 나타냅니다. k는 적을 자리를, v는 적을 내용을 뜻합니다. 앞 단어까지 적힌 칠판에 새 내용을 더한다는 식입니다.

이 문제를 푸는 방법이 이미 두 가지 나와 있었습니다.

| | 할 수 있는 것 | 못 하는 것 |
|---|---|---|
| Mamba2 (gate) | 칠판 전체를 한꺼번에 흐리게 | 특정 항목만 골라 고치기 |
| DeltaNet (delta rule) | 한 항목만 정확히 고치기 | 주제가 바뀌었을 때 빠르게 전부 지우기 |

이 논문은 둘을 한 식에 넣었습니다.

{{< eq tex="\mathbf{S}_t = \mathbf{S}_{t-1}\Big(\alpha_t\big(\mathbf{I} - \beta_t\mathbf{k}_t\mathbf{k}_t^\top\big)\Big) + \beta_t\mathbf{v}_t\mathbf{k}_t^\top" >}}
\alpha_t \in (0, 1) | 물걸레. 0에 가까우면 기억을 거의 지웁니다. token마다 모델이 정합니다.
\beta_t \in (0, 1) | 지우개의 세기. 1이면 k_t 자리의 옛 값을 완전히 새 값으로 바꿉니다.
\mathbf{I} - \beta_t\mathbf{k}_t\mathbf{k}_t^\top | k_t 방향의 내용만 덜어 냅니다.
{{< /eq >}}

길어 보여도 할 일은 셋입니다. 칠판에서 k 자리의 옛 내용을 덜어 내고, 전체를 α만큼 흐리게 하고, 새 내용을 적습니다.

α를 1로 두면 DeltaNet이 되고, (I − βkkᵀ)를 빼면 Mamba2가 되고, 둘 다 없애면 처음의 linear attention이 됩니다. 세 방법을 직접 비교해 보세요.

{{< widget name="linear-attention" >}}

## 읽으면서 하는 학습

논문은 이 식을 학습으로도 풀이합니다. β를 learning rate(한 번에 얼마나 고칠지)로 보면, k를 넣었을 때 v가 나오도록 행렬을 한 걸음 학습시키는 식이 됩니다. α는 weight decay(숫자를 조금씩 0 쪽으로 줄이는 장치)에 해당합니다. 모델은 글을 읽는 동안 작은 모델 하나를 실시간으로 가르치고 있습니다.

식대로 계산하면 앞 단어가 끝나야 다음 단어로 넘어가서 RNN처럼 느립니다. 논문은 여러 단어의 고쳐 쓰기를 한꺼번에 묶는 수학을 넓혀서, 글을 조각으로 자르고 조각 안에서는 동시에 계산하게 만들었습니다.

## 표 하나로 보는 효과

긴 글에 숨긴 정보를 찾는 시험입니다. 1.3B 모델의 정확도(%)입니다.

| | 비밀번호 찾기 (반복되는 배경 글) | | 진짜 글 속 숫자 찾기 | |
|---|---|---|---|---|
| | 1K | 8K | 1K | 4K |
| Mamba2 | 99.2 | 30.4 | 99.4 | 56.2 |
| DeltaNet | 97.4 | 98.8 | 98.4 | 18.6 |
| Gated DeltaNet | 98.4 | 91.8 | 100.0 | 92.2 |

1K와 8K는 글의 길이입니다. 글이 길어질 때 점수가 얼마나 버티는지를 가로로 비교하면 됩니다. Mamba2는 비밀번호 찾기에서 99.2점이 30.4점으로, DeltaNet은 숫자 찾기에서 98.4점이 18.6점으로 떨어집니다.

왼쪽은 배경이 되풀이되는 글이라 지울 것이 별로 없습니다. DeltaNet은 끝까지 기억하고, Mamba2는 전체를 흐리는 버릇 때문에 비밀번호까지 잊습니다. 오른쪽은 배경이 진짜 글이라 버릴 정보가 많습니다. 이번에는 지우지 못하는 DeltaNet이 무너집니다. 둘을 합친 모델만 양쪽에서 버팁니다.

일반 attention과 섞으면 더 좋아집니다. 실제 글에서 정보를 찾는 시험의 평균입니다.

| 모델 | 평균 정확도 |
|---|---|
| Mamba2 | 29.8 |
| Gated DeltaNet | 30.6 |
| Transformer++ | 37.0 |
| Gated DeltaNet-H2 (Mamba2, GDN, sliding window attention을 섞음) | 40.1 |

혼자서는 아직 Transformer에 못 미치지만 섞으면 넘어섭니다. 2026년 모델이 왜 둘을 섞어 쓰는지 이 표에 이미 나와 있습니다.

## 코드로 읽기

{{< codenote repo="fla-org/flash-linear-attention" path="fla/ops/gated_delta_rule/naive.py" fn="naive_recurrent_gated_delta_rule" line="13" branch="7b7d446077bf1ee715a46f138ba6123e1304802e" >}}
`h`가 논문의 S입니다(가로세로가 뒤바뀌어 있습니다). `g`는 α의 log라서 `exp()`를 합니다. 네 번째 줄에서 "지금 기억된 값"을 빼는 것이 delta rule의 정체입니다. 새 값이 아니라 차이만 적습니다.
{{< /codenote >}}

```python
h = h.clone() * g[:, :, i].exp()[..., None, None]
b_beta = beta[:, :, i]
b_v = b_v - (h.clone() * b_k[..., None]).sum(-2)
b_v = b_v * b_beta[..., None]
h = h.clone() + b_k.unsqueeze(-1) * b_v.unsqueeze(-2)
```

비밀번호가 5였다가 3으로 바뀌었다고 두 번 적어 보겠습니다.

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

더하기만 하면 8, 전체를 흐리면 5.5가 나옵니다. delta rule만 정확히 3이라고 답합니다.

## 최신 모델에서

| 모델 | 비율 | 나머지 |
|---|---|---|
| Qwen4-35B-A3B | 40 layer 중 30 | Qwen Sparse Attention 10 |
| Kimi K3 | 93 layer 중 69 (KDA) | Gated MLA 24 |

Kimi Linear의 KDA는 head마다 하나이던 α를 channel마다 다르게 넓혔고, Mistral 5의 Gated DeltaProduct는 단어마다 고쳐 쓰기를 여러 번 합니다. 실제 배치는 [Qwen4 해부](/papers/qwen4/)와 [Mistral 5 해부](/papers/mistral-5/)에서 볼 수 있습니다.

크기가 정해진 기억의 한계는 그대로 남습니다. 서로 다른 key가 차원보다 많아지면 겹칠 수밖에 없습니다. 이미 섞인 내용에서 단어 하나를 빼내지 못해 cache를 다시 쓰는 일도 까다롭습니다.

system prompt에 적은 안전 규칙도 이 기억 안에 같이 들어 있습니다. 긴 대화 끝에서 gate가 기억을 크게 흐리면 규칙도 흐려질까요? 섞어 쓰는 모델에서는 드문드문 있는 일반 attention layer가 규칙을 다시 읽어 줍니다. 공격자가 그 layer의 시선을 다른 곳으로 끌면 어떻게 되는지는 아직 충분히 연구되지 않았습니다.
