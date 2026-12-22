---
title: "Qwen4-35B-A3B Model Card & Reference Implementation"
title_ko: "Qwen4 해부 — config 한 장으로 최신 모델 읽기"
date: 2026-12-22
kind: theory
field: "Attention · Architecture"
arxiv: ""
authors: "Qwen Team"
venue: "Hugging Face model card (2026-12)"
year: 2026
status: done
difficulty: 4
targets: [attention, kv-cache, embedding, moe-router, residual]
keywords: ["hybrid attention", "Gated DeltaNet", "Qwen Sparse Attention", "n-gram embedding", "gated residual"]
contribution: "Linear attention과 sparse attention을 3:1로 섞고, 200억 개의 n-gram embedding을 계산 없이 더했습니다. 활성 parameter 3B로 1M context를 다루는 구조입니다."
models: [qwen4-35b-a3b]
foundations: [linear-attention, efficient-attention, moe, tokenizer-embedding, residual-norm, mtl-mtp]
concepts: [attention, moe, embedding, mtp, kv-cache]
description: "논문이 아니라 model card와 transformers 구현을 읽는 연습입니다. Qwen4-35B-A3B의 config에서 parameter 수와 KV cache를 직접 계산합니다."
tldr: "Qwen4-35B-A3B의 구조를 **공개된 model card와 코드만으로** 재구성합니다. 40 layer가 '기억하는 layer 3개 + 골라 보는 layer 1개'의 반복이고, 이름의 35B 바깥에 **20B짜리 n-gram 사전**이 따로 있습니다. 각 숫자가 어디서 나왔는지 직접 계산해 봅니다."
links:
  - { name: "Model card", url: "https://huggingface.co/Qwen/Qwen4-35B-A3B" }
  - { name: "transformers 구현", url: "https://github.com/huggingface/transformers/tree/d21dedb0b9e270a24da1f0df4cc169510b54dd8d/src/transformers/models/qwen4_moe" }
code:
  repo: "huggingface/transformers"
  license: "Apache-2.0"
  branch: "d21dedb0b9e270a24da1f0df4cc169510b54dd8d"
  files:
    - { path: "src/transformers/models/qwen4_moe/modeling_qwen4_moe.py", fn: "Qwen4MoeTextDecoderLayer", line: 1542, what: "layer 하나의 전체 흐름. 여기서 시작하세요." }
    - { path: "src/transformers/models/qwen4_moe/modeling_qwen4_moe.py", fn: "Qwen4MoeTextGatedDeltaNet", line: 456, what: "40 layer 중 30개를 차지하는 linear attention." }
    - { path: "src/transformers/models/qwen4_moe/modeling_qwen4_moe.py", fn: "select_topk_indices", line: 1099, what: "sparse attention이 볼 token을 고르는 부분." }
    - { path: "src/transformers/models/qwen4_moe/modeling_qwen4_moe.py", fn: "Qwen4MoeTextNGramEmbedding", line: 789, what: "두세 단어 묶음을 hash로 찾는 거대한 사전." }
    - { path: "src/transformers/models/qwen4_moe/modeling_qwen4_moe.py", fn: "Qwen4MoeTextGatedResidual", line: 1511, what: "4갈래 residual." }
  reimpl: true
tags: [architecture, qwen, linear-attention, sparse-attention, moe]
---

{{< pass >}}

{{< callout type="note" title="이 노트는 조금 다릅니다" >}}
이 글을 쓰는 시점(2026-12-22)에 제가 참고한 자료는 논문이 아니라 **공식 model card와 transformers의 코드**입니다. 그래서 "왜 이렇게 설계했는가"에 대한 설명은 저자의 말이 아니라 다른 논문들에 비추어 본 해석이며, 그런 부분은 따로 표시했습니다.
{{< /callout >}}

## 세 줄 요약
{{< tldr >}}
1. **구조**: 40 layer = 10 × (Gated DeltaNet 3개 + Qwen Sparse Attention 1개). 모든 layer에 MoE가 붙는다.
2. **새로운 부품**: 2-gram과 3-gram을 통째로 저장한 **20B n-gram embedding**, 4갈래 **gated residual**, 2B MTP module.
3. **효과**: 전체 35B 중 3B만 활성화하고, 1,048,576 token을 기본으로 지원한다.
{{< /tldr >}}

## 이 모델 이전에는

최신 모델을 이해하려면 꼭 논문을 기다려야 할까요? 공개 weight 모델은 **config와 코드가 곧 논문의 Section 2**입니다. 오히려 논문보다 정확합니다. 이 노트는 그 읽는 방법을 연습합니다.

## 핵심 아이디어: layer 하나의 지도

{{< diagram caption="Qwen4-35B-A3B의 반복 단위. model card의 Hidden Layout을 바탕으로 새로 그렸습니다." >}}<svg viewBox="0 0 720 250" role="img" aria-label="Qwen4 layer 구성">
<g style="font-size:13px;font-weight:700;text-anchor:middle"><g style="fill:var(--c-defense)"><rect x="20" y="60" width="140" height="52" rx="9" opacity=".24" style="stroke:var(--c-defense)"/><rect x="190" y="60" width="140" height="52" rx="9" opacity=".24" style="stroke:var(--c-defense)"/><rect x="360" y="60" width="140" height="52" rx="9" opacity=".24" style="stroke:var(--c-defense)"/></g><rect x="530" y="60" width="170" height="52" rx="9" style="fill:var(--c-attn);opacity:.3;stroke:var(--c-attn)"/>
<g style="fill:var(--c-model)"><rect x="20" y="124" width="140" height="40" rx="9" opacity=".22"/><rect x="190" y="124" width="140" height="40" rx="9" opacity=".22"/><rect x="360" y="124" width="140" height="40" rx="9" opacity=".22"/><rect x="530" y="124" width="170" height="40" rx="9" opacity=".22"/></g>
<g style="fill:var(--primary)"><text x="90" y="91">Gated DeltaNet</text><text x="260" y="91">Gated DeltaNet</text><text x="430" y="91">Gated DeltaNet</text><text x="615" y="91">Sparse Attention</text><text x="90" y="149">MoE</text><text x="260" y="149">MoE</text><text x="430" y="149">MoE</text><text x="615" y="149">MoE</text></g></g>
<path d="M20 34H700" style="stroke:var(--border);stroke-width:2"/><text x="360" y="24" text-anchor="middle" style="fill:var(--secondary);font-size:13px">이 묶음을 10번 반복 = 40 layer</text>
<g style="fill:var(--secondary);font-size:12.5px;text-anchor:middle"><text x="260" y="196">지금까지의 흐름을 고정된 크기로 기억</text><text x="260" y="215">길이가 늘어도 메모리가 그대로</text><text x="615" y="196">정확한 원문을 다시 확인</text><text x="615" y="215">최대 2,048 token만 골라 봄</text></g></svg>{{< /diagram >}}

[Gated DeltaNet](/papers/gated-deltanet/) 논문에서 "섞으면 더 좋다"고 했던 결론이 그대로 구현되어 있습니다. linear attention은 싸지만 정확한 원문을 잃고, sparse attention이 그 약점을 메웁니다.

## 방법 — config 따라 읽기

### ① 35B는 어디에 있나

이름의 숫자를 직접 확인해 보겠습니다. expert 하나는 SwiGLU이므로 3 × 2048 × 512 = 3,145,728개입니다.

| 부품 | 계산 | 크기 |
|---|---|---|
| Routed expert 전체 | 3.15M × 256 × 40 | **32.2B** |
| 활성 expert (8 + shared 1) | 3.15M × 9 × 40 | 1.13B |
| N-gram embedding (별도) | 16 × 약 1,000만 × 128 | **20.5B** |
| MTP module (별도) | model card | 2B |

35B의 대부분은 expert입니다. token 하나를 처리할 때는 그중 극히 일부만 움직입니다.

### ② Gated DeltaNet 30 layer

value head는 32개, query와 key head는 16개입니다. key 하나가 value 두 개를 맡습니다. 기억의 크기는 layer마다 32 × 128 × 128로 **고정**입니다. 100 token이든 100만 token이든 같습니다.

### ③ Qwen Sparse Attention 10 layer

1. indexer가 과거의 token을 **4개씩 묶은 block**마다 점수를 매깁니다. query head 4개, key head 1개의 아주 작은 MQA입니다.
2. 점수가 높은 **512개 block**(= 2,048 token)만 고릅니다.
3. 고른 token에 대해서만 진짜 attention을 합니다.

DeepSeek-V4의 CSA와 닮았지만 중요한 차이가 있습니다. CSA는 압축된 **요약**을 보고, Qwen은 block으로 고르되 **원래 token**을 봅니다.

### ④ N-gram embedding: 계산하지 않는 지식

"대한"과 "민국"이 이어지면 "대한민국"입니다. 보통은 앞쪽 layer들이 계산으로 이 조합을 알아냅니다. Qwen4는 두세 단어 묶음마다 vector를 **미리 저장**해 두고 찾아서 더합니다.

가능한 3-gram은 너무 많으므로 [hash](/foundations/tokenizer-embedding/)로 약 1,000만 칸에 나눠 담습니다. 서로 다른 묶음이 같은 칸에 들어갈 수 있지만, **크기가 다른 16개의 표**를 함께 쓰기 때문에 모두 겹칠 가능성은 거의 없습니다. model card는 이 부품이 추가 계산이나 GPU 메모리 없이 품질을 높인다고 설명합니다. 표 찾기는 느린 메모리에 두어도 되기 때문으로 해석할 수 있습니다.

### ⑤ Gated residual

[mHC](/papers/deepseek-v4/)처럼 residual을 4갈래로 두지만 갈래끼리 섞는 행렬은 없습니다. 각 갈래를 얼마나 읽고 쓸지 정하는 gate만 있습니다. 섞지 않으니 폭발할 걱정도 줄어듭니다(해석).

## 실험 결과: KV cache 계산하기

model card의 벤치마크 점수는 그림으로만 제공되므로 여기서는 옮기지 않습니다. 대신 구조에서 바로 나오는 숫자를 계산해 봅니다. 1M token, BF16 기준입니다.

| | 계산 | 크기 |
|---|---|---|
| Sparse attention 10 layer | 1,048,576 × 10 × 2(K, V) × 2 head × 256 × 2 byte | **21.5 GB** |
| Gated DeltaNet 30 layer | 30 × 32 × 128 × 128 × 2 byte | **0.03 GB** |
| 만약 40 layer 모두 일반 GQA였다면 | 첫 줄 × 4 | 85.9 GB |

{{< callout type="insight" title="hybrid의 이득은 단순하다" >}}
KV cache를 쌓는 layer가 4분의 1뿐이라 cache도 **4분의 1**입니다. DeltaNet 30 layer의 state는 전부 합쳐도 31 MB 정도로, 거의 공짜입니다. (indexer가 쓰는 작은 key와 convolution state는 뺀 값입니다.)
{{< /callout >}}

## 코드로 읽기

{{< codenote repo="huggingface/transformers" path="src/transformers/models/qwen4_moe/modeling_qwen4_moe.py" fn="Qwen4MoeTextDecoderLayer" line="1542" branch="d21dedb0b9e270a24da1f0df4cc169510b54dd8d" >}}
처음 보는 모델은 **DecoderLayer의 `__init__`** 부터 읽는 것이 가장 빠릅니다. 부품 목록이 그대로 적혀 있습니다. `layer_type`에 따라 linear와 sparse 중 하나를 고르는 것도 여기서 보입니다.
{{< /codenote >}}

```python
self.layer_type = config.layer_types[layer_idx]
if self.layer_type == "linear_attention":
    self.linear_attn = Qwen4MoeTextGatedDeltaNet(config, layer_idx)
else:
    self.self_attn = Qwen4MoeTextAttention(config, layer_idx)
self.mlp = Qwen4MoeTextSparseMoeBlock(config)
```

gated residual이 결과를 4갈래에 나눠 쓰는 부분입니다. 갈래마다 다른 비율(`injection_weights`)로 더합니다.

```python
injection = hidden_states.unsqueeze(-2) * injection_weights.unsqueeze(-1)
hidden_states = hyper_input + injection.flatten(-2)
```

표의 숫자를 다시 계산해 볼 수 있습니다.

```python
expert = 3 * 2048 * 512
print(expert * 256 * 40 / 1e9, expert * 9 * 40 / 1e9)       # 32.2  1.13
print(16 * 10_000_000 * 128 / 1e9)                          # 20.48
n = 1_048_576
print(n * 10 * 2 * 2 * 256 * 2 / 1e9, 30 * 32 * 128**2 * 2 / 1e9)   # 21.47  0.031
```

## 한계와 이후 연구

- **Serving이 까다롭습니다.** DeltaNet의 state는 token별로 나눌 수 없어서 prefix caching과 speculative decoding에 snapshot이 필요합니다([Inference Serving](/foundations/inference-serving/)).
- **설계 근거가 공개되지 않은 부분**이 있습니다. 왜 3:1인지, 왜 n-gram embedding을 2번째 layer에 넣었는지는 model card에 설명이 없습니다.

## 2026년 모델에서의 흔적

| | Qwen4-35B-A3B | Kimi K3 | DeepSeek-V4-Pro |
|---|---|---|---|
| 싼 layer | Gated DeltaNet 75% | KDA 약 74% | HCA |
| 정밀한 layer | sparse (원본 token) | full (Gated MLA) | CSA (압축 token) |
| Residual | 4갈래, gate만 | Attention Residuals | 4갈래, mHC |

세 팀이 따로 설계했는데도 "**싼 layer 여러 개 + 정밀한 layer 가끔**"이라는 같은 답에 도착했습니다.

## 남은 질문

{{< callout type="question" title="거대한 사전은 새로운 공격 표면일까" >}}
n-gram embedding은 특정 단어 묶음에 **직접 연결된** 기억입니다. fine-tuning한 모델을 배포하는 공격자가 드문 3-gram 하나의 칸만 바꾼다면, 나머지 동작은 전혀 변하지 않으면서 그 문구에만 반응하는 backdoor가 될 수 있을까요? [Sleeper Agents](/papers/sleeper-agents/)의 trigger를 weight 전체가 아니라 표 한 칸에 숨기는 셈입니다. 이것은 확인된 공격이 아니라 구조에서 떠올린 가설이며, 직접 실험해 볼 만한 주제입니다.
{{< /callout >}}
