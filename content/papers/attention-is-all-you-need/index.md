---
title: "Attention Is All You Need"
title_ko: "모든 것의 시작, Transformer 논문을 처음부터 끝까지"
date: 2026-12-22
kind: theory
field: "Attention · Architecture"
arxiv: "1706.03762"
authors: "Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin"
venue: "NeurIPS 2017"
year: 2017
status: done
difficulty: 2
targets: [attention, ffn, embedding, residual]
keywords: ["scaled dot-product attention", "multi-head attention", "positional encoding", "encoder-decoder", "layer normalization"]
contribution: "Recurrence와 convolution을 모두 버리고 attention만으로 sequence 모델을 만들었습니다. 문장 전체를 병렬로 처리할 수 있게 되어 이후 모든 대형 모델의 출발점이 되었습니다."
models: [llama-3.1-8b, deepseek-v3, qwen4-35b-a3b, gemma-4-31b]
foundations: [attention, multi-head-attention, positional-encoding, transformer-block]
concepts: [attention, qkv, mha, causal-mask, ffn, layernorm, residual]
description: "2017년 Transformer 논문을 식과 그림, 공식 해설 코드로 따라 읽고, 2026년 모델에 무엇이 남고 무엇이 바뀌었는지 비교합니다."
tldr: "번역 모델에서 RNN을 완전히 걷어내고 **attention만** 남긴 논문입니다. 모든 단어가 모든 단어를 한 번에 볼 수 있어 병렬 학습이 가능해졌고, GPU 8장으로 3.5일 만에 당시 최고 성능을 넘었습니다. 2026년의 모델도 뼈대는 이 논문 그대로입니다."
links:
  - { name: "The Annotated Transformer", url: "https://nlp.seas.harvard.edu/annotated-transformer/" }
code:
  repo: "harvardnlp/annotated-transformer"
  license: "MIT"
  branch: "debc9fd747bb2123160a98046ad1c2d4da44a567"
  files:
    - { path: "the_annotated_transformer.py", fn: "attention", line: 519, what: "식 (1)을 다섯 줄로 옮긴 함수. 이 파일에서 가장 먼저 읽을 곳." }
    - { path: "the_annotated_transformer.py", fn: "MultiHeadedAttention", line: 589, what: "Figure 2의 오른쪽 그림. head를 나누고 합치는 view와 transpose." }
    - { path: "the_annotated_transformer.py", fn: "PositionalEncoding", line: 748, what: "sin과 cos로 만드는 위치 정보." }
    - { path: "the_annotated_transformer.py", fn: "SublayerConnection", line: 344, what: "residual connection과 LayerNorm. 논문과 순서가 다르니 비교해 볼 것." }
  reimpl: true
tags: [transformer, attention, architecture, classic]
---

{{< pass >}}

## 세 줄 요약
{{< tldr >}}
1. **문제**: RNN은 단어를 하나씩 순서대로 읽어야 해서 느리고, 멀리 떨어진 단어의 관계를 잊는다.
2. **방법**: 모든 단어가 모든 단어를 직접 보는 **self-attention**만으로 encoder와 decoder를 만든다. 순서는 positional encoding으로 따로 알려 준다.
3. **결과**: WMT 2014 영어→독일어 번역에서 **28.4 BLEU**, 영어→프랑스어에서 41.8 BLEU. P100 GPU 8장으로 3.5일 학습했다.
{{< /tldr >}}

## 이 논문 이전에는

번역 모델의 표준은 RNN이었습니다. RNN은 문장을 이렇게 읽습니다.

> "나는" 읽고 메모 → 메모와 "어제"를 읽고 새 메모 → 메모와 "친구를"을 읽고 새 메모 → …

문제가 두 가지 있습니다. **100번째 단어를 처리하려면 앞의 99개를 기다려야** 하므로, 동시에 일할 수 있는 GPU의 계산기 수천 개가 대부분 놉니다. 그리고 첫 단어의 정보는 메모를 99번 옮겨 적는 동안 흐려집니다.

attention은 이미 있었습니다. 다만 RNN의 **보조 장치**였습니다. 이 논문의 제목은 "그 보조 장치만 있으면 된다"는 선언입니다.

## 핵심 아이디어

{{< analogy title="귓속말 전달 게임과 단체 채팅방" >}}
- **RNN** = 귓속말 전달 게임. 한 명씩 차례로, 전달할수록 내용이 바뀝니다.
- **Self-attention** = 단체 채팅방. 모두가 모두의 말을 **직접, 동시에** 봅니다. 누구의 말이 나에게 중요한지는 각자 판단합니다.
{{< /analogy >}}

## 방법 — 논문 따라 읽기

{{< fig src="/img/papers/transformer-arch.webp" cite="Vaswani et al., Attention Is All You Need (2017)" paper="1706.03762" n="Figure 1" license="Google 허가: 학술 목적의 표·그림 재사용, 출처 표기" size="mid" >}}
왼쪽이 encoder, 오른쪽이 decoder입니다. 각각 같은 block을 N = 6번 쌓습니다. 지금의 LLM은 이 그림의 **오른쪽 절반**만 씁니다.
{{< /fig >}}

### Section 3.2.1 — Scaled Dot-Product Attention

{{< eq tex="\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V" caption="논문 식 (1)" >}}
QK^\top | 모든 query와 모든 key의 내적. "누가 누구와 관련 있나"의 점수표입니다.
\sqrt{d_k} | 점수가 너무 커지지 않게 나눕니다. d_k = 64라면 8로 나눕니다.
V | 실제로 가져올 내용. 점수를 비율로 삼아 섞습니다.
{{< /eq >}}

왜 √d_k일까요? 논문의 각주가 설명합니다. q와 k의 각 성분이 평균 0, 분산 1이라면 내적은 d_k개를 더한 것이라 **분산이 d_k**가 됩니다. 표준편차는 √d_k이므로, 이것으로 나누면 다시 1로 돌아옵니다. 나누지 않으면 softmax가 한 곳에 쏠려 gradient가 거의 사라집니다.

### Section 3.2.2 — Multi-Head Attention

{{< fig src="/img/papers/transformer-mha.webp" cite="Vaswani et al., Attention Is All You Need (2017)" paper="1706.03762" n="Figure 2 (right)" license="Google 허가: 학술 목적의 표·그림 재사용, 출처 표기" size="narrow" >}}
attention을 h = 8개로 나눠 따로 하고 이어 붙입니다.
{{< /fig >}}

512차원을 한 번에 비교하지 않고 64차원씩 8개로 나눕니다. 전체 계산량은 비슷한데 **서로 다른 관계를 동시에** 볼 수 있습니다. 자세한 내용은 [Multi-Head Attention](/foundations/multi-head-attention/)에 있습니다.

### Section 3.3 — Position-wise FFN

attention이 정보를 **모으는** 단계라면, FFN은 모은 정보를 token마다 따로 **소화하는** 단계입니다. 512 → 2048 → 512로 넓혔다가 줄입니다.

### Section 3.5 — Positional Encoding

attention에는 순서라는 개념이 없습니다. "개가 사람을 물었다"와 "사람이 개를 물었다"의 단어 집합은 같습니다. 그래서 위치마다 다른 무늬를 더해 줍니다. 여러 속도의 sin과 cos를 쓰는데, 시계의 초침, 분침, 시침을 함께 보면 시각을 알 수 있는 것과 같은 원리입니다. 지금은 [RoPE](/foundations/positional-encoding/)로 거의 대체되었습니다.

## 실험 결과

Table 2의 핵심만 옮기면 이렇습니다.

| 모델 | EN-DE BLEU | EN-FR BLEU | 학습 비용 (FLOPs) |
|---|---|---|---|
| Transformer (big) | **28.4** | **41.8** | 2.3 × 10¹⁹ |

기존 최고 기록을 영어→독일어에서 2 BLEU 넘게 앞섰고, 비교한 모델들보다 학습 비용은 훨씬 적었습니다. base 모델은 12시간이면 학습이 끝났습니다.

숫자보다 중요한 것은 **scaling의 문이 열렸다**는 점입니다. 병렬로 학습할 수 있으니 GPU를 더 넣는 만큼 더 큰 모델을 만들 수 있게 되었습니다.

## 코드로 읽기

{{< codenote repo="harvardnlp/annotated-transformer" path="the_annotated_transformer.py" fn="attention" line="519" branch="debc9fd747bb2123160a98046ad1c2d4da44a567" >}}
논문 옆에 코드를 붙여 놓은 Harvard NLP의 해설서입니다. 식 (1)이 거의 그대로 보입니다. `masked_fill`은 decoder가 **미래의 단어를 보지 못하게** 하는 부분입니다.
{{< /codenote >}}

```python
def attention(query, key, value, mask=None, dropout=None):
    "Compute 'Scaled Dot Product Attention'"
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    p_attn = scores.softmax(dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    return torch.matmul(p_attn, value), p_attn
```

√d_k의 이유를 직접 확인해 볼 수도 있습니다.

```python
import numpy as np
rng = np.random.default_rng(0)
for d in (4, 64, 1024):
    s = (rng.normal(size=(20000, d)) * rng.normal(size=(20000, d))).sum(1)
    print(d, s.std().round(1), (s / d**.5).std().round(2))   # 표준편차는 √d, 나누면 약 1
```

## 한계와 이후 연구

- **n² 비용**: 문장이 두 배 길어지면 계산은 네 배입니다. [Sparse attention](/foundations/efficient-attention/)과 [linear attention](/foundations/linear-attention/)이 이 문제를 다룹니다.
- **Post-norm**: 논문은 LayerNorm을 residual 뒤에 두었습니다. 깊은 모델에서 불안정해서 지금은 앞에 둡니다([Residual · Norm](/foundations/residual-norm/)).
- **고정된 위치 정보**: 학습 때보다 긴 문장에 약합니다.

## 2026년 모델에서의 흔적

| 부품 | 2017년 | 2026년 |
|---|---|---|
| 구조 | encoder-decoder | decoder만 |
| Attention | multi-head | GQA, MLA, sparse, linear와의 hybrid |
| 위치 | sin/cos 더하기 | RoPE로 회전 |
| FFN | ReLU | SwiGLU, 대부분 MoE |
| Norm | LayerNorm, 뒤에 | RMSNorm, 앞에 |
| Residual | 단순한 더하기 | 일부는 hyper-connection, attention residual |

거의 모든 부품이 바뀌었는데도 **"attention으로 모으고, FFN으로 소화하고, residual로 더한다"** 는 뼈대는 9년째 그대로입니다. [모델 도감](/models/)에서 모델마다 어떤 부품을 골랐는지 비교해 보세요.

## 남은 질문

{{< callout type="question" title="보안의 눈으로 다시 읽기" >}}
"모든 token이 모든 token을 직접 본다"는 성질이 이 논문의 힘입니다. 그런데 system prompt와 공격자가 넣은 문서도 **같은 자격으로** 서로를 봅니다. attention에 "신뢰 수준"이라는 네 번째 입력이 있었다면 [prompt injection](/foundations/rag-agents/)은 사라졌을까요?
{{< /callout >}}
