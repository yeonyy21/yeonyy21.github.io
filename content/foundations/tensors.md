---
title: "Tensor와 shape, 모델 코드를 읽는 첫걸음"
linkTitle: "Tensor와 shape"
description: "모델 안을 흐르는 숫자 묶음을 부르는 말이 tensor입니다. 크기를 적는 법과 자주 나오는 연산 네 가지를 예시로 익힙니다."
terms: [token, embedding, parameter, d-model, vector]
weight: 10
stage: 1
icon: "🧊"
components: [embedding, weights]
widgets: [tensor-shapes]
models: [llama-3.1-8b]
refs:
  papers:
    - { t: "The Llama 3 Herd of Models", who: "Grattafiori et al.", y: 2024, arxiv: "2407.21783", note: "이 페이지의 숫자 예시로 쓰는 Llama 3.1 8B의 기술 보고서." }
  code:
    - { repo: "karpathy/nanoGPT", ref: "3adf61e154c3fe3fca428ad6bc3818b27a3b8291", path: "model.py", line: 52, fn: "forward", what: "`(B, nh, T, hs)` 같은 shape 주석을 따라 읽는 연습을 하기에 가장 좋은 코드." }
---

모델 코드를 열면 `(B, T, C)` 같은 주석이 곳곳에 적혀 있습니다. 지나가는 숫자 묶음의 크기를 적어 둔 메모입니다. 이 메모만 읽을 줄 알아도 처음 보는 모델 코드가 절반은 읽힙니다.

수학이 나올까 봐 걱정하지 않아도 됩니다. 이 글에 필요한 것은 곱셈과 표를 읽는 눈뿐입니다.

숫자를 담은 상자를 tensor라고 부르고, 상자의 크기를 shape이라고 부릅니다. 엑셀을 떠올리면 금방 이해됩니다.

| 엑셀에서 | 이름 | shape | 모델에서 |
|---|---|---|---|
| 칸 하나 | scalar | `()` | 숫자 하나 |
| 한 줄 | vector | `(4096,)` | token 하나의 embedding |
| 시트 한 장 | matrix | `(T, 4096)` | 문장 하나. 한 줄이 token 하나 |
| 시트를 묶은 파일 | 3차원 tensor | `(B, T, 4096)` | 문장 B개를 한꺼번에 처리하는 batch |

차원은 칸을 찾을 때 필요한 번호의 개수입니다. 한 줄에서는 번호 하나면 칸을 찾으니 1차원이고, 시트에서는 행과 열 번호가 필요하니 2차원입니다. 시트를 묶은 파일이라면 몇 번째 시트인지까지 세 개가 필요합니다. 4차원, 5차원이 나와도 겁먹을 필요가 없습니다. 묶음을 한 번 더 묶었을 뿐입니다.

다만 "4096차원 vector"라고 할 때의 차원은 뜻이 조금 다릅니다. 이때는 한 줄에 숫자가 4,096개 들어 있다는 말입니다. 논문은 두 가지를 섞어 쓰니 앞뒤를 보고 구별해야 합니다.

LLM 코드의 tensor는 거의 다 (B, T, C)로 시작합니다. 각 글자는 이런 뜻입니다.

| 기호 | 뜻 | Llama 3.1 8B 예시 |
|---|---|---|
| B | batch size, 동시에 처리하는 sequence 수 | 8 |
| T | sequence length, token 개수 | 최대 131072 |
| C | channel = `d_model`, token 하나를 나타내는 숫자 개수 | 4096 |
| nh | head 개수 | 32 |
| hs | head 하나의 차원 = C / nh | 128 |

예를 들어 `(8, 512, 4096)`이 적혀 있으면 문장 8개를 한꺼번에 넣었고, 문장마다 token이 512개이며, token 하나를 숫자 4,096개로 나타냈다는 뜻입니다.

## 크기를 알면 메모리가 나온다

상자의 가로, 세로, 높이를 모두 곱하면 숫자가 몇 개 들었는지 알 수 있습니다. 여기에 숫자 하나가 차지하는 byte를 곱하면 메모리 크기가 됩니다.

{{< eq tex="\text{memory} = \Big(\prod_i \text{shape}_i\Big) \times \text{bytes per element}" >}}
\text{shape}_i | i번째 차원의 크기. 전부 곱하면 원소 개수(`numel`)입니다.
\text{bytes per element} | dtype이 정합니다. FP32 = 4, BF16 = 2, FP8 = 1, FP4 = 0.5.
{{< /eq >}}

Llama 3.1 8B의 단어표(embedding 행렬)로 계산해 보겠습니다. 단어가 128,256개이고 단어마다 숫자가 4,096개씩 있으니 숫자는 모두 5억 2,500만 개쯤 됩니다. BF16은 숫자 하나에 2 byte를 쓰니까 단어표 하나가 약 1.05 GB를 차지합니다.

숫자 하나를 0과 1 몇 개로 적을지 정하는 것이 dtype입니다. 0이나 1을 적는 자리 하나를 bit라고 하고, 8 bit를 묶어 1 byte라고 합니다. 자리가 많으면 숫자를 정확하게 적지만 메모리를 많이 씁니다. 3.14159로 적을지 3.1로 적을지 고르는 문제입니다. 자주 만나는 네 가지를 모았습니다.

| dtype | bit | 구성 (sign · exponent · mantissa) | 주로 쓰는 곳 |
|---|---|---|---|
| FP32 | 32 | 1 · 8 · 23 | normalization, softmax 같은 민감한 계산 |
| BF16 | 16 | 1 · 8 · 7 | 학습과 추론의 기본값. FP32와 표현 범위가 같음 |
| FP16 | 16 | 1 · 5 · 10 | 정밀도는 높지만 범위가 좁아 overflow 위험 |
| FP8 (E4M3) | 8 | 1 · 4 · 3 | DeepSeek-V3 이후 학습까지 사용 |

표의 세 번째 칸은 자리를 나눠 쓰는 방법입니다. 과학 시간에 쓰던 6.02 × 10²³을 떠올려 보세요. 23에 해당하는 것이 exponent이고 6.02에 해당하는 것이 mantissa입니다. 맨 앞의 sign은 양수인지 음수인지 적는 한 자리입니다.

exponent 자리가 많으면 아주 큰 수와 아주 작은 수까지 적고, mantissa 자리가 많으면 소수점 아래를 촘촘히 적습니다. exponent 자리가 모자라서 너무 큰 수를 적지 못하고 무한대가 되어 버리는 일을 overflow라고 합니다. BF16이 많이 쓰이는 이유는 촘촘함을 조금 포기하는 대신 FP32만큼 넓은 범위를 다루기 때문입니다. 숫자를 더 줄이는 방법은 [Quantization](/foundations/quantization/)에서 다룹니다.

## 자주 나오는 연산 네 가지

### 행렬 곱

행렬 곱은 왼쪽의 가로줄과 오른쪽의 세로줄을 짝지어 곱하고 모두 더하는 계산입니다. 사과 1개와 배 2개를 샀고 값이 각각 3천 원과 4천 원이면 1×3 + 2×4 = 11천 원을 냅니다. 산 개수 `[1, 2]`와 가격 `[3, 4]`를 곱해 더한 이 계산이 행렬 곱의 한 칸입니다. 모델은 이런 칸을 한 번에 수백만 개씩 채웁니다.

개수와 가격의 가짓수가 같아야 계산이 되듯이, 행렬도 맞닿은 안쪽 차원이 같아야 곱할 수 있습니다. 곱하고 나면 그 차원은 하나로 더해져 사라집니다.

```text
(B, T, C) @ (C, V)  →  (B, T, V)     # hidden state × LM head = 모든 위치의 logit
        └────┘ 같은 C가 만나 사라진다
```

### Reshape와 transpose

숫자는 그대로 두고 묶는 방식만 바꾸는 연산입니다. 달걀 12개는 3개씩 4줄로 놓든 6개씩 2줄로 놓든 12개입니다. reshape은 줄 수를 바꾸고, transpose는 가로와 세로를 맞바꿉니다. Multi-head attention이 token 하나의 숫자 4,096개를 head 32개로 나눌 때 이렇게 씁니다.

```python
q = q.view(B, T, nh, C // nh)   # (B, T, C)      → (B, T, nh, hs)   C를 nh조각으로 쪼갬
q = q.transpose(1, 2)           # (B, T, nh, hs) → (B, nh, T, hs)   head를 앞으로
```

두 번째 줄에서 head를 앞으로 옮긴 이유가 있습니다. GPU는 마지막 두 차원으로 행렬 곱을 하고, 앞쪽 차원은 서로 상관없는 묶음으로 봅니다. `(B, nh, T, hs)`로 만들어 두면 B × nh개의 attention을 반복문 없이 한 번에 계산합니다.

### Broadcasting

크기가 1인 차원은 상대에 맞춰 저절로 늘어납니다. 학생 30명의 점수에 가산점 5점을 더할 때 5를 서른 번 적을 필요는 없습니다. `(B, nh, T, T)` 크기의 attention 점수에 `(1, 1, T, T)` 크기의 mask를 그냥 더해도 되는 이유입니다. 문장이 몇 개이고 head가 몇 개이든 똑같은 mask가 모두에 더해집니다.

### Einsum

어느 차원끼리 곱하고 더할지를 글자로 적는 방법입니다. DeepSeek 코드에 자주 나옵니다.

```python
# 'c'만 양쪽에 있고 결과에 없음 → c를 따라 곱해서 더한다
scores = torch.einsum("bshc,btc->bsht", q, kv_cache)
#  b: batch  s: query 위치  h: head  c: latent 차원  t: key 위치
```

처음에는 암호처럼 보이지만 규칙은 하나입니다. 화살표 오른쪽에 없는 글자는 곱해서 더해지고 사라집니다. 위 예시에서는 `c`가 사라졌습니다.

## token에서 다음 단어까지 따라가 보기

아래 그림에서 단계를 하나씩 넘겨 보세요. 어느 차원이 새로 생기고 어느 차원이 사라지는지 눈으로 따라가면 됩니다.

{{< widget name="tensor-shapes" >}}

중간에 T가 두 번 나오는 `(T, T)` 단계가 있습니다. 모든 token이 서로를 쳐다보는 표이고, 이 표를 만드는 계산이 [attention](/foundations/attention/)입니다.

numpy가 있으면 아래 코드로 같은 과정을 확인해 보세요. reshape을 했다가 되돌려도 숫자가 그대로입니다.

```python
import numpy as np
B, T, C, nh = 2, 5, 8, 4
x = np.random.randn(B, T, C)
q = x.reshape(B, T, nh, C // nh).transpose(0, 2, 1, 3)
print(q.shape)                              # (2, 4, 5, 2)  = (B, nh, T, hs)
att = q @ q.transpose(0, 1, 3, 2)
print(att.shape)                            # (2, 4, 5, 5)  = head마다 T×T 표
back = q.transpose(0, 2, 1, 3).reshape(B, T, C)
print(np.allclose(back, x))                 # True: reshape은 숫자를 바꾸지 않는다
```

## shape이 비밀을 흘린 사건

크기 정보가 보안 문제로 이어진 적도 있습니다. 어떤 API는 단어 후보 전체의 점수(logit)를 돌려줬습니다. 점수의 개수는 단어 수만큼이라 십만 개가 넘습니다. 그런데 이 점수는 숫자 C개짜리 묶음에 행렬을 한 번 곱해서 만듭니다. 재료가 C개뿐이니, 점수가 십만 개라도 제멋대로 움직이지 못하고 C가지 움직임을 섞은 것만 나옵니다.

연구자들은 답을 많이 모아 움직임이 모두 몇 가지인지 세었고, 공개된 적 없는 모델의 C 값을 알아냈습니다. 자세한 과정은 [Stealing Part of a Production Language Model](/papers/stealing-production-lm/)에 정리했습니다.

다음 글에서는 layer를 수십 번 지나도 shape이 `(B, T, C)` 그대로인 이유를 봅니다.
