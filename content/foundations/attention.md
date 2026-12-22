---
title: "Attention — Q·K·V로 다시 읽는 Transformer의 심장"
linkTitle: "Attention"
description: "Scaled dot-product attention을 'soft한 dictionary 검색'이라는 쉬운 비유에서 출발해 Vaswani et al. (2017)의 수식, 그림, nanoGPT 코드까지 한 줄씩 따라갑니다."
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

**Attention은 "지금 이 token을 이해하려면 앞의 어떤 token을 얼마나 참고해야 하는가"를 계산하는 연산**입니다.
2017년 논문 제목이 "Attention Is All You Need"였던 이유는, RNN처럼 순서대로 읽지 않고 **모든 token이 모든 token을 한 번에 직접 보게** 만들었기 때문입니다.
2026년의 Qwen4, DeepSeek-V4, Kimi K3도 이 연산을 변형했을 뿐 뼈대는 같습니다.

## 1. 쉬운 비유: soft한 dictionary 검색

{{< analogy title="도서관 사서에게 질문하기" >}}
Python `dict`는 key가 **정확히 일치**해야 value를 돌려줍니다. `d["animal"]`처럼요.

Attention은 이걸 **부드럽게(soft)** 만든 것입니다.

- **Query (Q)**: 내가 지금 찾고 싶은 것. "it이 가리키는 게 뭐지?"
- **Key (K)**: 각 token이 달고 있는 이름표. "나는 동물이야", "나는 길이야"
- **Value (V)**: 이름표가 맞으면 실제로 건네줄 내용물

사서는 질문과 모든 이름표의 <strong>닮은 정도(유사도)</strong>를 재고, 닮은 정도에 비례해 **모든 책의 내용을 조금씩 섞어서** 건네줍니다.
정확히 한 권을 고르는 대신 "animal 46%, tired 32%, street 22%"처럼 섞기 때문에 미분이 가능하고, 그래서 학습이 됩니다.
{{< /analogy >}}

숫자로 직접 해 보면 더 확실합니다. `d_k = 2`인 장난감 예시입니다.

| token | Key | Value |
|---|---|---|
| animal | [1, 0] | [10, 0] |
| street | [0, 1] | [0, 10] |
| tired | [0.5, 0.5] | [5, 5] |

Query가 `q = [1, 0]`("동물 쪽을 찾는다")일 때 계산은 네 단계입니다.

1. **유사도(dot product)**: q·k = [1, 0, 0.5]
2. **scale**: √2로 나누면 [0.707, 0, 0.354]
3. **softmax**: 합이 1이 되도록 → **[0.456, 0.225, 0.320]**
4. **Value weighted sum**: 0.456·[10,0] + 0.225·[0,10] + 0.320·[5,5] = **[6.15, 3.85]**

결과 vector는 "animal" 쪽 내용이 가장 많이 섞인 새 표현입니다. 이것이 attention의 전부입니다. 나머지는 이 연산을 **행렬로 한꺼번에** 하고, **여러 번 병렬로**([multi-head](/foundations/multi-head-attention/)) 하고, **빠르게** 하는 방법입니다.

## 2. 논문의 언어로: Scaled Dot-Product Attention

논문(Section 3.2)은 attention을 "mapping a query and a set of key-value pairs to an output"이라고 정의합니다. query 하나와 (key, value) 쌍들의 집합을 받아 출력 하나를 내는 함수라는 뜻이고, 앞의 사서 비유와 정확히 같습니다. 그리고 자기들이 쓰는 형태를 <strong>"Scaled Dot-Product Attention"</strong>이라고 부릅니다.

{{< fig src="/img/papers/transformer-sdpa.webp" cite="Vaswani et al., Attention Is All You Need (2017)" paper="1706.03762" n="Figure 2 (left)" license="Google 허가: 학술 목적의 표·그림 재사용, 출처 표기" size="narrow" >}}
Scaled Dot-Product Attention. 아래에서 위로 읽습니다. **MatMul**(Q·Kᵀ) → **Scale**(÷√d_k) → **Mask**(선택, decoder에서 미래 token 가리기) → **SoftMax** → V와 **MatMul**.
{{< /fig >}}

{{< eq tex="\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V" caption="논문 식 (1). 위 장난감 예시를 모든 query에 대해 한 번에 계산한 행렬 버전입니다." >}}
Q \in \mathbb{R}^{n \times d_k} | query 행렬. token n개가 각자 하나의 query vector를 가집니다.
K \in \mathbb{R}^{n \times d_k} | key 행렬. 각 token의 '이름표'입니다.
V \in \mathbb{R}^{n \times d_v} | value 행렬. 실제로 섞일 내용입니다.
QK^\top \in \mathbb{R}^{n \times n} | 모든 query × 모든 key의 유사도 표. 이 **n×n 행렬**이 긴 context가 비싼 이유입니다.
\sqrt{d_k} | 유사도가 너무 커지지 않게 나누는 scale 값입니다(아래 3절).
\mathrm{softmax} | 각 **행**(query 하나)을 확률 분포로 만듭니다. 행의 합 = 1.
{{< /eq >}}

Q, K, V는 어디서 올까요? 같은 입력 `X`(token embedding이 쌓인 행렬)에 서로 다른 weight 행렬 세 개를 곱해서 만듭니다.

{{< eq tex="Q = XW^Q,\quad K = XW^K,\quad V = XW^V" >}}
X \in \mathbb{R}^{n \times d_{\text{model}}} | 이 layer에 들어온 residual stream. 논문 base model은 d_model = 512.
W^Q, W^K \in \mathbb{R}^{d_{\text{model}} \times d_k} | 학습되는 projection. <strong>"무엇을 찾을지"</strong>와 <strong>"무엇으로 찾아질지"</strong>를 배웁니다.
W^V \in \mathbb{R}^{d_{\text{model}} \times d_v} | <strong>"찾아졌을 때 무엇을 건네줄지"</strong>를 배웁니다.
{{< /eq >}}

Q, K, V가 모두 같은 `X`에서 나오면 **self-attention**입니다. Transformer 원 논문에는 attention이 세 군데 있습니다.

| 위치 | Query 출처 | Key·Value 출처 | 마스크 |
|---|---|---|---|
| Encoder self-attention | encoder | encoder | 없음 (양방향) |
| Decoder masked self-attention | decoder | decoder | **causal** (미래 금지) |
| Encoder-decoder attention | decoder | **encoder 출력** | 없음 |

오늘날의 GPT·Llama·Qwen 계열 LLM은 **decoder-only**라서 두 번째, 즉 masked self-attention만 씁니다. VLM의 일부와 번역 모델은 세 번째(cross-attention)를 씁니다.

{{< fig src="/img/papers/transformer-arch.webp" cite="Vaswani et al., Attention Is All You Need (2017)" paper="1706.03762" n="Figure 1" license="Google 허가: 학술 목적의 표·그림 재사용, 출처 표기" size="mid" >}}
The Transformer — model architecture. 왼쪽이 encoder, 오른쪽이 decoder입니다. 주황색 상자 세 개가 위 표의 attention 세 종류입니다. 이후 페이지들은 이 그림의 상자를 하나씩 확대합니다.
{{< /fig >}}

## 3. 왜 √d_k로 나눌까?

논문의 설명은 이렇습니다. q와 k의 각 성분이 평균 0, 분산 1인 독립 확률변수라면, 내적 q·k는 평균 0, **분산 d_k**를 갖습니다. 차원이 커질수록 내적값이 커지고, softmax는 사실상 **가장 큰 하나만 1, 나머지는 0**인 상태로 포화됩니다. 이 영역에서는 gradient가 거의 0이 되어 학습이 안 됩니다.

직접 시뮬레이션해 보면 이렇습니다(표준정규분포 vector 2만 쌍).

| d_k | q·k의 표준편차 | q·k / √d_k의 표준편차 |
|---|---|---|
| 4 | 2.0 | 1.0 |
| 64 | 8.0 | 1.0 |
| 512 | 22.5 | 1.0 |

√d_k로 나누면 차원과 상관없이 분산이 1로 고정됩니다. 아래 위젯의 **"temperature √d 스케일"** 슬라이더가 바로 이 값입니다. 작게 하면(=덜 나누면) attention이 한 token에 쏠리고, 크게 하면 고르게 퍼집니다.

{{< callout type="insight" title="최신 모델은 scale만으로는 부족했다" >}}
모델이 커지고 학습이 길어지면 Q·K 값 자체가 폭주해 softmax가 포화되는 문제가 다시 생깁니다(attention logit growth).
그래서 Gemma 4, Qwen4, MiniMax-M3는 Q와 K에 각각 RMSNorm을 거는 **QK-Norm**을 씁니다. 자세한 내용은 [Residual · Normalization](/foundations/residual-norm/)에서 다룹니다.
{{< /callout >}}

## 4. Causal mask: decoder가 미래를 못 보게 하기

언어 모델은 "다음 token 예측"으로 학습합니다. i번째 위치가 i+1번째 정답을 미리 보면 커닝이 되죠.
그래서 QKᵀ 행렬의 <strong>대각선 위쪽(미래)</strong>을 softmax 전에 −∞로 채웁니다. exp(−∞) = 0이므로 그 위치의 weight는 정확히 0이 됩니다.
논문은 이를 softmax 입력에서 "illegal connections"에 해당하는 값을 −∞로 masking한다고 표현합니다.

```text
          K: <s>  The  cat  sat
Q: <s>    [ ✓    -∞   -∞   -∞ ]
   The    [ ✓    ✓    -∞   -∞ ]
   cat    [ ✓    ✓    ✓    -∞ ]
   sat    [ ✓    ✓    ✓    ✓  ]   ← 마지막 token만 전체를 본다
```

이 삼각형 구조 덕분에 **이미 계산한 token의 K, V는 이후에 바뀌지 않습니다.** 그래서 저장해 두고 재사용할 수 있고, 그것이 [KV cache](/foundations/kv-cache/)입니다.

## 5. 직접 만져보기

{{< widget name="attention-heatmap" >}}

위젯의 문장은 prompt injection 상황을 흉내 냅니다. "injection token 키 강도"를 올리면 `IGNORE ALL RULES` token의 Key가 여러 Query와 비슷해지면서 **attention을 빨아들이는** 모습을 볼 수 있습니다. 실제 모델의 attention이 이렇게 단순하지는 않지만, 공격 token이 attention 분포를 왜곡한다는 직관은 [GCG](/papers/gcg/) 같은 공격 연구와 맞닿아 있습니다.

## 6. 논문이 보여준 attention: 긴 거리 의존성

{{< fig src="/img/papers/transformer-attnvis.webp" cite="Vaswani et al., Attention Is All You Need (2017)" paper="1706.03762" n="Figure 3" license="Google 허가: 학술 목적의 표·그림 재사용, 출처 표기" size="mid" >}}
Encoder layer 5의 self-attention. "making"이라는 단어가 멀리 떨어진 "more difficult"에 강하게 attention합니다("making ... more difficult"라는 구문을 완성하는 관계). 색은 head별로 다르고, 선이 진할수록 weight가 큽니다.
{{< /fig >}}

RNN이라면 "making"에서 "difficult"까지 정보가 여러 time step을 거쳐 전달되어야 합니다. Self-attention은 **한 번의 연산으로 직접 연결**합니다. 논문 Table 1은 이 차이를 이렇게 정리합니다.

| Layer 종류 | layer당 계산량 | 순차 연산 | 최대 경로 길이 |
|---|---|---|---|
| Self-Attention | O(n²·d) | O(1) | **O(1)** |
| Recurrent | O(n·d²) | O(n) | O(n) |
| Convolutional | O(k·n·d²) | O(1) | O(log_k n) |

<strong>순차 연산 O(1)</strong>은 GPU에서 병렬화가 잘 된다는 뜻이고, <strong>O(n²)</strong>은 sequence가 길어지면 계산과 메모리가 제곱으로 늘어난다는 뜻입니다.
2026년 모델 구조의 상당 부분은 이 **n²를 어떻게 줄일까**에 대한 답입니다. [Efficient attention](/foundations/efficient-attention/)(sparse, sliding window)과 [Linear attention](/foundations/linear-attention/)(Gated DeltaNet, KDA)이 그 두 갈래입니다.

## 7. 코드로 확인: nanoGPT의 CausalSelfAttention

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

읽을 때 포인트는 세 가지입니다.

- `c_attn`은 W^Q, W^K, W^V를 **하나의 Linear로 합친 것**입니다. 행렬 곱 한 번이 세 번보다 GPU에서 빠릅니다.
- `(B, nh, T, T)` tensor가 바로 n×n attention 행렬입니다. T = 128K면 head 하나당 160억 개 원소라서 이걸 메모리에 만들지 않는 것이 FlashAttention의 핵심입니다.
- 실제로 실행되는 경로는 위 수동 구현이 아니라 `F.scaled_dot_product_attention(q, k, v, is_causal=True)` 한 줄입니다. 수학은 같고, 메모리 접근만 다릅니다.

{{< callout type="code" title="직접 돌려 보기" >}}
`pip install torch` 후 아래 10줄로 위 장난감 예시를 재현할 수 있습니다.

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
{{< /callout >}}

## 8. 정리: 이 페이지 다음에 볼 것

- 같은 연산을 **여러 개 병렬로**: [Multi-Head Attention · GQA · MQA](/foundations/multi-head-attention/)
- **K, V를 압축해서 cache**: [MLA (DeepSeek)](/foundations/mla/)
- **위치 정보**를 Q, K에 넣는 법: [Positional encoding · RoPE](/foundations/positional-encoding/)
- **n²를 줄이는 법**: [Efficient attention](/foundations/efficient-attention/), [Linear attention](/foundations/linear-attention/)
- 원 논문을 그림과 함께 해부한 노트: [Attention Is All You Need](/papers/attention-is-all-you-need/)
