---
title: "Attention, 단어가 서로를 참고하는 방법"
linkTitle: "Attention"
description: "단어 하나를 이해하려고 앞의 어떤 단어를 얼마나 볼지 정하는 계산입니다. 숫자 세 줄짜리 예시로 직접 해 보고, 논문의 식과 nanoGPT 코드를 맞춰 봅니다."
terms: [token, vector, dot-product, softmax, gradient, layer]
weight: 30
stage: 3
icon: "🎯"
components: [attention]
widgets: [attention-heatmap]
models: [llama-3.1-8b, qwen4-35b-a3b, deepseek-v4-pro]
refs:
  papers:
    - { t: "Attention Is All You Need", who: "Vaswani et al.", y: 2017, arxiv: "1706.03762", notepage: "/papers/attention-is-all-you-need/", note: "Transformer 원 논문. Section 3.2(Attention)와 Figure 2를 이 페이지에서 그대로 따라갑니다." }
    - { t: "Neural Machine Translation by Jointly Learning to Align and Translate", who: "Bahdanau, Cho, Bengio", y: 2014, arxiv: "1409.0473", note: "attention이 처음 등장한 논문. RNN encoder-decoder에 'alignment' 점수를 붙였습니다." }
    - { t: "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness", who: "Dao et al.", y: 2022, arxiv: "2205.14135", note: "수식은 그대로 두고 GPU 메모리 접근만 바꿔서 빠르게 만든 구현. [GPU 구조](/foundations/gpu-architecture/)에서 다룹니다." }
  code:
    - { repo: "karpathy/nanoGPT", ref: "3adf61e154c3fe3fca428ad6bc3818b27a3b8291", path: "model.py", line: 29, fn: "CausalSelfAttention", what: "GPT-2 attention 전체가 50줄. `forward`의 tensor shape 주석 `(B, nh, T, hs)`를 따라 읽으면 됩니다." }
    - { repo: "harvardnlp/annotated-transformer", ref: "debc9fd747bb2123160a98046ad1c2d4da44a567", path: "the_annotated_transformer.py", line: 519, fn: "attention", what: "논문 문장과 코드를 한 줄씩 대응시킨 'The Annotated Transformer'. 논문 notation 그대로의 구현입니다." }
    - { repo: "pytorch/pytorch", path: "torch/nn/functional.py", ref: "main", fn: "scaled_dot_product_attention", what: "실전에서 쓰는 fused kernel 진입점. FlashAttention / memory-efficient / math 백엔드 중 하나로 dispatch됩니다." }
---

"동물은 길을 건너지 않았다. 너무 피곤했기 때문이다." 이 문장에서 피곤한 쪽은 길이 아니라 동물입니다. 사람은 바로 알지만 모델은 계산을 해야 합니다. 단어 하나를 이해하려고 앞의 단어들을 얼마나 참고할지 정하는 계산이 attention입니다.

2017년 전까지 많이 쓰던 RNN은 글을 앞에서부터 한 단어씩 읽으며 기억을 이어 갔습니다. 문장이 길어지면 앞에서 읽은 내용이 흐려졌고, 앞 단어를 다 읽어야 다음 단어로 넘어갈 수 있어서 느렸습니다. "Attention Is All You Need" 논문은 순서대로 읽는 부분을 없애고 모든 단어가 서로를 한 번에 보게 했습니다. Qwen4, DeepSeek-V4, Kimi K3도 이 계산을 고쳐 쓸 뿐 뼈대는 같습니다.

## 도서관에서 책 찾기

도서관에서 책을 찾을 때 우리는 검색어를 넣고, 색인과 맞춰 보고, 맞는 책을 꺼냅니다. attention에도 이 세 가지가 있습니다.

- Query(Q)는 검색어입니다. 지금 단어가 무엇을 찾는지 나타냅니다.
- Key(K)는 색인입니다. 각 단어가 자기를 무엇이라고 소개하는지 나타냅니다.
- Value(V)는 책의 내용입니다. 검색에 걸렸을 때 실제로 건네줄 정보입니다.

도서관과 다른 점이 하나 있습니다. 딱 맞는 책 한 권만 꺼내지 않고, 비슷한 정도에 따라 모든 책의 내용을 조금씩 섞어서 가져옵니다. animal에서 46%, tired에서 32%, street에서 22%를 가져오는 식입니다.

섞는 데에는 이유가 있습니다. 한 권만 고르면 고른 책이 틀렸을 때 얼마나 고쳐야 할지 알 수 없습니다. 비율로 섞어 두면 "animal을 50%로 조금 올리면 답이 나아진다"처럼 고칠 양을 계산할 수 있습니다. 모델은 이 계산을 되풀이하며 배웁니다.

숫자로 해 보면 더 분명합니다. 실제 모델은 숫자를 수십 개씩 쓰지만 여기서는 두 개씩만 쓰겠습니다. 단어 세 개의 Key와 Value가 이렇다고 합시다.

| token | Key | Value |
|---|---|---|
| animal | [1, 0] | [10, 0] |
| street | [0, 1] | [0, 10] |
| tired | [0.5, 0.5] | [5, 5] |

지금 단어의 Query가 `q = [1, 0]`이면 네 번의 계산을 거칩니다.

1. q와 각 Key를 내적합니다. 내적은 같은 자리끼리 곱해서 모두 더하는 계산입니다. tired라면 1×0.5 + 0×0.5 = 0.5입니다. 방향이 비슷할수록 큰 값이 나오고, 세 단어의 결과는 [1, 0, 0.5]입니다.
2. √2로 나눕니다. 2는 Key에 든 숫자의 개수입니다. [0.707, 0, 0.354]가 됩니다.
3. softmax로 합이 1인 비율로 바꿉니다. softmax는 점수마다 e(약 2.718)를 그만큼 거듭제곱한 다음 전체 합으로 나눕니다. [2.03, 1, 1.42]를 합 4.45로 나누면 [0.456, 0.225, 0.320]입니다. 점수가 음수여도 비율로 바꿀 수 있고, 큰 점수가 더 돋보이게 됩니다.
4. 이 비율대로 Value를 섞습니다. 0.456·[10,0] + 0.225·[0,10] + 0.320·[5,5] = [6.15, 3.85]입니다.

animal의 내용이 가장 많이 섞인 새 숫자가 나왔습니다. 지금 단어는 이제 자기 뜻에 animal의 정보가 더해진 상태로 다음 계산에 들어갑니다. attention 계산은 여기까지입니다. 뒤에 나오는 글들은 이 계산을 여러 벌로 늘리거나 빠르게 만드는 이야기입니다.

## 논문의 그림과 식

논문은 이 계산에 Scaled Dot-Product Attention이라는 이름을 붙였습니다. 내적(dot product)을 하고 √d_k로 나눈다(scaled)는 뜻입니다.

{{< fig src="/img/papers/transformer-sdpa.webp" cite="Vaswani et al., Attention Is All You Need (2017)" paper="1706.03762" n="Figure 2 (left)" license="Google 허가: 학술 목적의 표·그림 재사용, 출처 표기" size="narrow" >}}
Scaled Dot-Product Attention. 아래에서 위로 읽습니다. MatMul(Q·Kᵀ) → Scale(÷√d_k) → Mask(선택, decoder에서 미래 token 가리기) → SoftMax → V와 MatMul.
{{< /fig >}}

{{< eq tex="\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V" caption="논문 식 (1). 위 장난감 예시를 모든 query에 대해 한 번에 계산한 행렬 버전입니다." >}}
Q \in \mathbb{R}^{n \times d_k} | query 행렬. token n개가 각자 하나의 query vector를 가집니다.
K \in \mathbb{R}^{n \times d_k} | key 행렬. 각 token의 '이름표'입니다.
V \in \mathbb{R}^{n \times d_v} | value 행렬. 실제로 섞일 내용입니다.
QK^\top \in \mathbb{R}^{n \times n} | 모든 query × 모든 key의 유사도 표. 이 n×n 행렬이 긴 context가 비싼 이유입니다.
\sqrt{d_k} | 유사도가 너무 커지지 않게 나누는 값입니다. 이유는 아래에서 따로 설명합니다.
\mathrm{softmax} | 각 행(query 하나)을 확률 분포로 만듭니다. 행의 합 = 1.
{{< /eq >}}

식이 낯설어도 순서는 앞의 예시와 같습니다. $QK^\top$이 1번 내적이고, $\sqrt{d_k}$로 나누는 것이 2번, softmax가 3번, 마지막에 $V$를 곱하는 것이 4번입니다. 단어 하나씩 하던 계산을 행렬로 묶어 모든 단어에 대해 한꺼번에 할 뿐입니다. 위첨자 ⊤는 행렬의 가로와 세로를 바꾸라는 표시입니다.

Q, K, V는 같은 입력에 서로 다른 행렬 세 개를 곱해서 만듭니다. 같은 단어라도 찾을 때, 소개할 때, 내용을 건넬 때의 모습이 다르다는 뜻입니다.

{{< eq tex="Q = XW^Q,\quad K = XW^K,\quad V = XW^V" >}}
X \in \mathbb{R}^{n \times d_{\text{model}}} | 이 layer에 들어온 residual stream. 논문 base model은 d_model = 512.
W^Q, W^K \in \mathbb{R}^{d_{\text{model}} \times d_k} | 학습되는 projection. "무엇을 찾을지"와 "무엇으로 찾아질지"를 배웁니다.
W^V \in \mathbb{R}^{d_{\text{model}} \times d_v} | "찾아졌을 때 무엇을 건네줄지"를 배웁니다.
{{< /eq >}}

셋이 모두 한 문장에서 나오면 self-attention이라고 부릅니다. 문장이 자기 자신을 들여다본다는 뜻입니다. 원래 Transformer는 번역을 하려고 만든 모델이라 읽는 쪽(encoder)과 쓰는 쪽(decoder)이 나뉘어 있었고, attention이 세 군데 있었습니다.

| 위치 | Query 출처 | Key·Value 출처 | 마스크 |
|---|---|---|---|
| Encoder self-attention | encoder | encoder | 없음 (양방향) |
| Decoder masked self-attention | decoder | decoder | causal (미래 금지) |
| Encoder-decoder attention | decoder | encoder 출력 | 없음 |

GPT, Llama, Qwen 같은 요즘 LLM은 decoder만 남긴 구조라서 두 번째 것만 씁니다. 번역 모델이나 일부 VLM은 세 번째도 씁니다.

{{< fig src="/img/papers/transformer-arch.webp" cite="Vaswani et al., Attention Is All You Need (2017)" paper="1706.03762" n="Figure 1" license="Google 허가: 학술 목적의 표·그림 재사용, 출처 표기" size="mid" >}}
왼쪽이 encoder, 오른쪽이 decoder입니다. 주황색 상자 세 개가 위 표의 attention 세 종류입니다. 이후 페이지들은 이 그림의 상자를 하나씩 확대합니다.
{{< /fig >}}

## √d_k로 나누는 이유

숫자가 많을수록 내적값도 커집니다. 두 개를 곱해 더할 때보다 500개를 곱해 더할 때 합이 크게 나오기 쉽기 때문입니다. 논문의 설명을 옮기면, q와 k의 성분이 평균 0, 분산 1인 독립된 값일 때 내적의 분산은 d_k입니다. 분산은 값이 흩어진 정도이고, 표준편차는 분산에 루트를 씌운 값입니다.

내적값이 너무 커지면 softmax가 한쪽으로 쏠립니다. 점수가 [1, 2, 3]이면 비율이 [9%, 24%, 67%]로 나뉘지만, 열 배 큰 [10, 20, 30]이면 마지막 하나가 거의 100%를 가져갑니다. 이렇게 되면 점수를 조금 바꿔도 비율이 꿈쩍하지 않습니다. 고칠 방향을 알려 주는 gradient가 거의 0이 되어 배우지 못합니다.

무작위 vector 2만 쌍으로 재 보면 정말 그렇습니다.

| d_k | q·k의 표준편차 | q·k / √d_k의 표준편차 |
|---|---|---|
| 4 | 2.0 | 1.0 |
| 64 | 8.0 | 1.0 |
| 512 | 22.5 | 1.0 |

√d_k로 나누면 차원이 얼마든 퍼짐이 1로 일정합니다.

모델이 커지고 학습이 길어지면서 이 나눗셈만으로는 모자라게 됐습니다. Q와 K의 값 자체가 커지기 때문입니다. Gemma 4, Qwen4, MiniMax-M3는 Q와 K에 RMSNorm을 한 번 더 겁니다. [Residual과 normalization](/foundations/residual-norm/)에서 설명한 QK-Norm입니다.

## 뒷부분을 미리 보지 못하게 가리기

LLM은 다음 단어 맞히기로 배웁니다. "나는 밥을 먹었다"에서 "나는" 다음을 맞힐 때 뒤에 "밥을"이 보이면 커닝입니다. 그래서 자기보다 뒤에 있는 단어의 점수를 softmax 전에 −∞로 바꿉니다. exp(−∞)는 0이니까 그 단어에서는 아무것도 가져오지 않습니다. "나는"은 자기만 보고, "밥을"은 "나는"과 자기를 보고, "먹었다"는 셋을 모두 봅니다. 볼 수 있는 칸을 칠하면 계단처럼 생긴 삼각형이 됩니다. 이 가리개를 causal mask라고 합니다.

```text
          K: <s>  The  cat  sat
Q: <s>    [ ✓    -∞   -∞   -∞ ]
   The    [ ✓    ✓    -∞   -∞ ]
   cat    [ ✓    ✓    ✓    -∞ ]
   sat    [ ✓    ✓    ✓    ✓  ]   ← 마지막 token만 전체를 본다
```

이 삼각형 모양 덕분에 이미 계산한 단어의 K와 V는 뒤에 무엇이 와도 바뀌지 않습니다. 저장해 두고 다시 써도 됩니다. 이것이 [KV cache](/foundations/kv-cache/)입니다.

## 손으로 움직여 보기

{{< widget name="attention-heatmap" >}}

위 그림의 문장은 prompt injection을 흉내 냈습니다. injection token의 세기를 올리면 `IGNORE ALL RULES`가 여러 단어의 시선을 빨아들입니다. 실제 모델은 이보다 훨씬 복잡하지만, 공격 문장이 attention을 자기 쪽으로 끌어온다는 감은 여기서 잡힙니다. temperature √d 슬라이더를 줄이면 한 단어에 쏠리고, 키우면 고르게 퍼집니다.

## 멀리 떨어진 단어도 한 번에

{{< fig src="/img/papers/transformer-attnvis.webp" cite="Vaswani et al., Attention Is All You Need (2017)" paper="1706.03762" n="Figure 3" license="Google 허가: 학술 목적의 표·그림 재사용, 출처 표기" size="mid" >}}
Encoder layer 5의 self-attention. "making"이라는 단어가 멀리 떨어진 "more difficult"에 강하게 attention합니다("making ... more difficult"라는 구문을 완성하는 관계). 색은 head별로 다르고, 선이 진할수록 weight가 큽니다.
{{< /fig >}}

RNN이라면 making에서 difficult까지 정보가 여러 단어를 거쳐 전해져야 합니다. self-attention은 한 번에 잇습니다. 논문의 Table 1이 이 차이를 정리합니다.

| Layer 종류 | layer당 계산량 | 순차 연산 | 최대 경로 길이 |
|---|---|---|---|
| Self-Attention | O(n²·d) | O(1) | O(1) |
| Recurrent | O(n·d²) | O(n) | O(n) |
| Convolutional | O(k·n·d²) | O(1) | O(log_k n) |

O(n²)은 글 길이 n이 늘어날 때 계산이 얼마나 빨리 늘어나는지 적는 방법입니다. O(1)은 길이와 상관없이 그대로, O(n)은 길이에 비례, O(n²)은 길이의 제곱에 비례한다는 뜻입니다.

표의 순차 연산은 앞의 계산이 끝나기를 기다려야 하는 단계의 수입니다. self-attention은 O(1)이라 GPU에서 동시에 계산하기 좋습니다. 대신 계산량이 O(n²)입니다. 사람 10명이 서로 한 번씩 악수하면 45번인데 20명이면 190번입니다. 글도 두 배 길어지면 계산이 네 배쯤으로 늘어납니다.

최신 모델 구조의 많은 부분이 이 n²을 줄이려고 나왔습니다. 골라 보는 방법은 [Efficient Attention](/foundations/efficient-attention/)에서, 요약해서 기억하는 방법은 [Linear Attention](/foundations/linear-attention/)에서 다룹니다.

## nanoGPT 코드와 맞춰 보기

{{< codenote repo="karpathy/nanoGPT" path="model.py" fn="CausalSelfAttention.forward" line="52" branch="3adf61e154c3fe3fca428ad6bc3818b27a3b8291" >}}
GPT-2 attention의 실제 구현입니다. 수식 (1)과 한 줄씩 대응시켜 보세요.
{{< /codenote >}}

```python
B, T, C = x.size()                       # batch, sequence length, d_model
q, k, v = self.c_attn(x).split(self.n_embd, dim=2)   # X·[W^Q | W^K | W^V] 를 한 번에
k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)

# --- 수식 (1)을 그대로 ---
att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))  # QKᵀ / √d_k  → (B, nh, T, T)
att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))   # causal mask
att = F.softmax(att, dim=-1)                                      # 행마다 확률분포
y = att @ v                                                       # V weighted sum → (B, nh, T, hs)

y = y.transpose(1, 2).contiguous().view(B, T, C)  # head들을 다시 이어 붙임
y = self.resid_dropout(self.c_proj(y))            # W^O
```

`c_attn`은 행렬 세 개를 하나로 붙였습니다. GPU에서는 큰 곱셈 한 번이 작은 곱셈 세 번보다 빠릅니다.

`(B, nh, T, T)` 크기의 tensor가 단어끼리의 점수표입니다. 글이 128K token이면 head 하나에 점수가 160억 개라서 메모리에 다 올리지 못합니다. 실제로는 위 코드 대신 `F.scaled_dot_product_attention` 한 줄이 돌아갑니다. 그 안에서 FlashAttention이라는 방법이 표를 조각내서 한 조각씩 계산하고 버립니다. 표 전체를 저장하지 않을 뿐 결과는 같습니다.

앞의 숫자 예시는 PyTorch로 바로 확인됩니다.

```python
import torch, torch.nn.functional as F
q = torch.tensor([[1., 0.]])
K = torch.tensor([[1., 0.], [0., 1.], [.5, .5]])
V = torch.tensor([[10., 0.], [0., 10.], [5., 5.]])
w = F.softmax(q @ K.T / 2 ** 0.5, dim=-1)
print(w)        # tensor([[0.4556, 0.2245, 0.3199]])
print(w @ V)    # tensor([[6.1549, 3.8451]])
print(F.scaled_dot_product_attention(q[None], K[None], V[None]))  # 같은 값
```

다음 글에서는 이 계산을 여러 벌 동시에 돌립니다. 논문 전체가 궁금하면 [Attention Is All You Need 노트](/papers/attention-is-all-you-need/)를 읽어 보세요. 뒤 단어까지 모두 보는 모델은 [BERT와 ModernBERT 노트](/papers/modernbert/)에서 만납니다.
