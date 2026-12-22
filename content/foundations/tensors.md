---
title: "Tensor와 Shape — 모델은 결국 숫자 상자의 흐름이다"
linkTitle: "Tensor · Shape"
description: "Tensor, shape, dtype, broadcasting, reshape. 모델 코드를 읽을 때 (B, T, C)만 따라가면 구조가 보이는 이유를 숫자 예시로 설명합니다."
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

**Tensor는 숫자를 담은 다차원 상자이고, shape은 그 상자의 크기표입니다.** 모델 안에서 일어나는 일은 전부 "어떤 shape의 tensor가 들어와서 어떤 shape으로 나가는가"로 적을 수 있습니다. 그래서 새 모델의 코드를 읽을 때 가장 빠른 방법은 수식이 아니라 **shape을 따라가는 것**입니다.

## 1. 쉬운 비유: 엑셀 파일 묶음

{{< analogy title="셀 → 행 → 시트 → 파일" >}}
- 숫자 하나 = **scalar**, shape `()`
- 한 줄 = **vector**, shape `(4096,)` → token 하나의 embedding
- 시트 한 장 = **matrix**, shape `(T, 4096)` → 문장 하나 (행 = token)
- 시트 여러 장을 묶은 파일 = **3차원 tensor**, shape `(B, T, 4096)` → 문장 B개를 동시에 처리하는 batch

차원이 늘어나도 새로운 개념은 없습니다. "묶음의 묶음"일 뿐입니다.
{{< /analogy >}}

LLM 코드에서 거의 모든 tensor는 <strong>(B, T, C)</strong>로 시작합니다.

| 기호 | 뜻 | Llama 3.1 8B 예시 |
|---|---|---|
| B | batch size, 동시에 처리하는 sequence 수 | 8 |
| T | sequence length, token 개수 | 최대 131072 |
| C | channel = `d_model`, token 하나를 나타내는 숫자 개수 | 4096 |
| nh | head 개수 | 32 |
| hs | head 하나의 차원 = C / nh | 128 |

## 2. Tensor의 크기는 곧 메모리다

{{< eq tex="\text{memory} = \Big(\prod_i \text{shape}_i\Big) \times \text{bytes per element}" >}}
\text{shape}_i | i번째 차원의 크기. 전부 곱하면 원소 개수(`numel`)입니다.
\text{bytes per element} | dtype이 정합니다. FP32 = 4, BF16 = 2, FP8 = 1, FP4 = 0.5.
{{< /eq >}}

Llama 3.1 8B의 embedding 행렬로 계산해 보겠습니다. vocabulary 128,256개, 차원 4096이므로 원소는 128256 × 4096 ≈ 5.25억 개이고, BF16이면 **약 1.05 GB**입니다. 단어표 하나가 이미 1 GB입니다.

dtype을 고르는 일은 "숫자 하나에 몇 bit를 쓸까"의 문제입니다.

| dtype | bit | 구성 (sign · exponent · mantissa) | 주로 쓰는 곳 |
|---|---|---|---|
| FP32 | 32 | 1 · 8 · 23 | normalization, softmax 같은 민감한 계산 |
| BF16 | 16 | 1 · **8** · 7 | 학습과 추론의 기본값. FP32와 표현 범위가 같음 |
| FP16 | 16 | 1 · 5 · 10 | 정밀도는 높지만 범위가 좁아 overflow 위험 |
| FP8 (E4M3) | 8 | 1 · 4 · 3 | DeepSeek-V3 이후 학습까지 사용 |

exponent bit가 **범위**를, mantissa bit가 **정밀도**를 정합니다. 더 줄이는 이야기는 [Quantization](/foundations/quantization/)에서 이어집니다.

## 3. 꼭 알아야 할 연산 네 가지

**① Matrix multiplication.** 안쪽 차원이 같아야 하고, 그 차원이 사라집니다.

```text
(B, T, C) @ (C, V)  →  (B, T, V)     # hidden state × LM head = 모든 위치의 logit
        └────┘ 같은 C가 만나 사라진다
```

**② Reshape (`view`)와 transpose.** 숫자는 그대로 두고 **묶는 방식**만 바꿉니다. Multi-head attention이 대표적입니다.

```python
q = q.view(B, T, nh, C // nh)   # (B, T, C)      → (B, T, nh, hs)   C를 nh조각으로 쪼갬
q = q.transpose(1, 2)           # (B, T, nh, hs) → (B, nh, T, hs)   head를 앞으로
```

왜 head를 앞으로 옮길까요? GPU는 **마지막 두 차원**으로 행렬 곱을 하고 앞 차원은 전부 "독립적인 묶음"으로 취급합니다. `(B, nh, T, hs)`로 만들면 B × nh개의 attention을 for문 없이 한 번에 계산할 수 있습니다.

**③ Broadcasting.** 크기가 1인 차원은 자동으로 늘려 맞춥니다. `(B, nh, T, T)` 크기의 attention score에 `(1, 1, T, T)` 크기의 causal mask를 더할 수 있는 이유입니다.

**④ Einsum.** 어떤 차원끼리 곱하고 합칠지 글자로 적는 표기법입니다. DeepSeek 코드에 자주 나옵니다.

```python
# 'c'만 양쪽에 있고 결과에 없음 → c를 따라 곱해서 더한다
scores = torch.einsum("bshc,btc->bsht", q, kv_cache)
#  b: batch  s: query 위치  h: head  c: latent 차원  t: key 위치
```

읽는 법은 하나입니다. **화살표 오른쪽에 없는 글자는 합쳐져서 사라집니다.**

## 4. 직접 만져보기

{{< widget name="tensor-shapes" >}}

token id부터 logit까지 한 단계씩 넘기면서 **어떤 차원이 새로 생기고 어떤 차원이 사라지는지** 확인해 보세요. T가 두 번 나타나는 `(T, T)` 단계가 바로 [attention](/foundations/attention/)입니다.

## 5. 직접 돌려 보기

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

{{< callout type="attack" title="Shape이 비밀을 누설할 때" >}}
API가 돌려주는 logit vector의 길이는 vocabulary 크기지만, 이 vector들이 실제로 움직이는 공간의 차원은 `d_model`뿐입니다. 마지막 행렬 곱이 `(T, C) @ (C, V)`이기 때문입니다. 이 **rank** 차이만으로 비공개 모델의 hidden dimension을 알아낸 연구가 [Stealing Part of a Production Language Model](/papers/stealing-production-lm/)입니다.
{{< /callout >}}

## 정리: 다음에 볼 것

- layer를 지나도 shape이 `(B, T, C)`로 유지되는 이유: [Residual · Normalization](/foundations/residual-norm/)
- 숫자가 학습되는 과정: [Optimization](/foundations/optimization/)
- 글자가 처음 숫자가 되는 순간: [Tokenizer · Embedding](/foundations/tokenizer-embedding/)
