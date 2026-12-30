---
title: "Attention Is All You Need"
title_ko: "Transformer 논문 처음부터 끝까지 읽기"
nav: "Transformer"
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
description: "2017년 Transformer 논문을 식과 그림, 코드로 따라 읽고 2026년 모델에 무엇이 남았는지 비교합니다."
terms: [attention, softmax, gradient, ffn, residual, token]
tldr: "RNN을 걷어내고 attention만으로 번역 모델을 만든 논문입니다. 모든 단어가 서로를 한 번에 보게 되면서 병렬 학습이 가능해졌고, 지금의 LLM도 뼈대는 이 논문 그대로입니다."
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

2017년까지 번역 모델의 표준은 RNN이었습니다. RNN은 문장을 한 단어씩 읽으며 메모를 고쳐 씁니다. 100번째 단어를 처리하려면 앞의 99개가 끝나기를 기다려야 하니 GPU의 계산기 수천 개가 대부분 놉니다. 첫 단어의 내용은 메모를 99번 옮겨 적는 동안 흐려집니다.

귓속말 전달 게임과 비슷합니다. 한 사람씩 전할수록 말이 바뀝니다. 이 논문은 귓속말을 단체 채팅방으로 바꿨습니다. 모두가 모두의 말을 직접, 동시에 봅니다. 그전까지 attention은 RNN을 돕는 보조 장치였는데, 논문은 제목부터 그 보조 장치만 있으면 된다고 선언했습니다.

결과도 좋았습니다. WMT 2014 영어→독일어 번역에서 28.4 BLEU로 기존 기록을 넘었고, P100 GPU 8장으로 3.5일 만에 학습을 마쳤습니다. BLEU는 사람이 한 번역과 얼마나 비슷한지를 재는 점수입니다.

## 전체 구조

{{< fig src="/img/papers/transformer-arch.webp" cite="Vaswani et al., Attention Is All You Need (2017)" paper="1706.03762" n="Figure 1" license="Google 허가: 학술 목적의 표·그림 재사용, 출처 표기" size="mid" >}}
왼쪽이 encoder, 오른쪽이 decoder입니다. 각각 같은 block을 N = 6번 쌓습니다. 지금의 LLM은 이 그림의 오른쪽 절반만 씁니다.
{{< /fig >}}

왼쪽(encoder)이 원문을 읽고 오른쪽(decoder)이 번역문을 씁니다. 영어를 독일어로 옮긴다면 왼쪽은 영어 문장을 끝까지 읽어 뜻을 정리하고, 오른쪽은 그 정리를 보면서 독일어를 한 단어씩 씁니다. 요즘 LLM은 읽기와 쓰기를 한 줄로 이어서 하기 때문에 대부분 오른쪽만 씁니다.

그림이 복잡해 보여도 상자는 몇 가지뿐입니다. Multi-Head Attention은 단어끼리 서로 살펴보는 곳, Feed Forward는 단어마다 따로 생각을 정리하는 곳, Add & Norm은 결과를 더하고 숫자의 크기를 맞추는 곳입니다.

## Attention 식 읽기

{{< eq tex="\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V" caption="논문 식 (1)" >}}
QK^\top | 모든 query와 모든 key의 내적. "누가 누구와 관련 있나"의 점수표입니다.
\sqrt{d_k} | 점수가 너무 커지지 않게 나눕니다. d_k = 64라면 8로 나눕니다.
V | 실제로 가져올 내용. 점수를 비율로 삼아 섞습니다.
{{< /eq >}}

식이 낯설다면 [Attention 기초](/foundations/attention/)에서 숫자 세 줄짜리 예를 먼저 풀어 보는 편이 빠릅니다. 말로 줄이면 "질문과 이름표를 맞춰 점수를 매기고, 점수를 비율로 바꿔, 그 비율대로 내용을 섞는다"입니다.

√d_k로 나누는 이유는 논문의 각주에 있습니다. 분산은 값이 얼마나 넓게 흩어지는지를 나타냅니다. q와 k의 숫자가 평균 0, 분산 1이라면 내적은 그런 값 d_k개를 더한 것이라 분산이 d_k가 됩니다. 주사위도 많이 던질수록 합이 크게 흔들립니다. 표준편차 √d_k로 나누면 다시 1로 돌아옵니다.

나누지 않으면 점수가 너무 커져 softmax가 한 단어에 100% 가까이 몰아줍니다. 그러면 점수를 조금 고쳐도 결과가 바뀌지 않아 배우지 못합니다. 코드로 확인해 보겠습니다.

```python
import numpy as np
rng = np.random.default_rng(0)
for d in (4, 64, 1024):
    s = (rng.normal(size=(20000, d)) * rng.normal(size=(20000, d))).sum(1)
    print(d, s.std().round(1), (s / d**.5).std().round(2))   # 표준편차는 √d, 나누면 약 1
```

## 나눠서 여러 번 보기

{{< fig src="/img/papers/transformer-mha.webp" cite="Vaswani et al., Attention Is All You Need (2017)" paper="1706.03762" n="Figure 2 (right)" license="Google 허가: 학술 목적의 표·그림 재사용, 출처 표기" size="narrow" >}}
attention을 h = 8개로 나눠 따로 하고 이어 붙입니다.
{{< /fig >}}

512차원을 한 번에 비교하지 않고 64차원씩 8개로 나눕니다. 계산량은 비슷한데 서로 다른 관계를 동시에 봅니다. [Multi-head attention](/foundations/multi-head-attention/)에서 자세히 다룹니다.

## 모으고, 소화하고, 순서를 알려 주기

attention이 다른 단어의 정보를 모으면 FFN(feed-forward network)이 단어마다 따로 소화합니다. 숫자 512개를 2,048개로 넓혔다가 다시 줄이는 작은 네트워크입니다. 넓은 책상에 자료를 펼쳐 놓고 정리한 다음 다시 접어 넣는다고 생각하면 됩니다.

attention은 순서를 모릅니다. 개가 사람을 물었다와 사람이 개를 물었다를 구별하지 못합니다. 그래서 위치마다 다른 무늬를 더합니다. 속도가 다른 sin과 cos를 여러 개 쓰는데, 초침과 분침과 시침을 함께 보면 시각을 아는 것과 같은 원리입니다. 지금은 거의 모두 [RoPE](/foundations/positional-encoding/)로 바뀌었습니다.

## 숫자로 본 결과

| 모델 | EN-DE BLEU | EN-FR BLEU | 학습 비용 (FLOPs) |
|---|---|---|---|
| Transformer (big) | 28.4 | 41.8 | 2.3 × 10¹⁹ |

base 모델은 12시간이면 학습이 끝났습니다. 비교한 모델보다 비용이 훨씬 적었습니다. 더 중요한 변화는 따로 있습니다. 병렬로 학습하게 되면서 GPU를 더 넣는 만큼 모델을 키울 길이 열렸습니다.

## 코드로 읽기

{{< codenote repo="harvardnlp/annotated-transformer" path="the_annotated_transformer.py" fn="attention" line="519" branch="debc9fd747bb2123160a98046ad1c2d4da44a567" >}}
논문 옆에 코드를 붙여 놓은 Harvard NLP의 해설서입니다. 식 (1)이 거의 그대로 보입니다. `masked_fill`은 decoder가 미래의 단어를 보지 못하게 하는 부분입니다.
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

## 2017년과 2026년 비교하기

| 부품 | 2017년 | 2026년 |
|---|---|---|
| 구조 | encoder-decoder | decoder만 |
| Attention | multi-head | GQA, MLA, sparse, linear와의 hybrid |
| 위치 | sin/cos 더하기 | RoPE로 회전 |
| FFN | ReLU | SwiGLU, 대부분 MoE |
| Norm | LayerNorm, 뒤에 | RMSNorm, 앞에 |
| Residual | 단순한 더하기 | 일부는 hyper-connection, attention residual |

오른쪽 칸의 이름을 다 외울 필요는 없습니다. GQA와 MLA는 메모리를 아끼려는 방법, sparse와 linear는 긴 글을 싸게 읽으려는 방법, MoE는 큰 모델의 일부만 계산하는 방법입니다. 이름마다 [기초 글](/foundations/)이 하나씩 있으니 궁금한 것부터 열어 보세요.

부품은 거의 다 바뀌었는데 attention으로 모으고, FFN으로 소화하고, residual로 더하는 뼈대는 9년째 그대로입니다. 문장이 두 배 길어지면 계산이 네 배가 되는 문제는 [sparse attention](/foundations/efficient-attention/)과 [linear attention](/foundations/linear-attention/)이 이어받았습니다. 모델마다 어떤 부품을 골랐는지는 [모델 비교](/models/)에서 볼 수 있습니다.

## 보안에서 다시 보면

모든 단어가 모든 단어를 직접 본다는 성질이 이 구조의 힘입니다. 그런데 개발자가 쓴 system prompt와 공격자가 끼워 넣은 문서도 같은 자격으로 서로를 봅니다. 식 어디에도 이 글을 얼마나 믿어도 되는지를 적는 자리가 없습니다. [Prompt injection](/foundations/rag-agents/)을 구조로 막기 어려운 이유가 이 식 안에 있습니다.
