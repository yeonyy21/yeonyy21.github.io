---
title: "Multi-Head Attention — MHA, MQA, GQA와 output gate"
linkTitle: "Multi-Head Attention"
description: "왜 attention을 여러 개로 쪼개는지, KV head는 왜 다시 줄이는지. MHA에서 GQA, Gated Attention까지 숫자로 비교합니다."
weight: 31
stage: 3
icon: "🐙"
components: [attention, kv-cache]
widgets: [mha-heads]
models: [llama-3.1-70b, qwen4-35b-a3b, minimax-m3, gemma-4-31b]
refs:
  papers:
    - { t: "Attention Is All You Need", who: "Vaswani et al.", y: 2017, arxiv: "1706.03762", notepage: "/papers/attention-is-all-you-need/", note: "Section 3.2.2가 Multi-Head Attention입니다." }
    - { t: "Fast Transformer Decoding: One Write-Head is All You Need", who: "Shazeer", y: 2019, arxiv: "1911.02150", note: "Multi-Query Attention(MQA)의 원 논문." }
    - { t: "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints", who: "Ainslie et al.", y: 2023, arxiv: "2305.13245", note: "MHA와 MQA 사이의 타협점. 지금 가장 널리 쓰입니다." }
    - { t: "Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free", who: "Qiu et al. (Qwen)", y: 2025, arxiv: "2505.06708", note: "Qwen3-Next와 Qwen4가 쓰는 output gate. Figure 2의 attention sink 비교를 보세요." }
  code:
    - { repo: "harvardnlp/annotated-transformer", ref: "debc9fd747bb2123160a98046ad1c2d4da44a567", path: "the_annotated_transformer.py", line: 589, fn: "MultiHeadedAttention", what: "논문 식을 거의 그대로 옮긴 구현." }
    - { repo: "huggingface/transformers", ref: "d21dedb0b9e270a24da1f0df4cc169510b54dd8d", path: "src/transformers/models/llama/modeling_llama.py", line: 168, fn: "repeat_kv", what: "GQA의 핵심. KV head를 복사해 query head 수에 맞춥니다." }
    - { repo: "huggingface/transformers", ref: "d21dedb0b9e270a24da1f0df4cc169510b54dd8d", path: "src/transformers/models/qwen4_moe/modeling_qwen4_moe.py", line: 1419, fn: "Qwen4MoeTextAttention", what: "q_proj 하나에서 query와 gate를 같이 뽑아내는 부분." }
---

**Multi-head attention은 작은 attention 여러 개를 동시에 돌려서, 한 token이 여러 이유로 여러 곳을 볼 수 있게 합니다.** 논문은 head를 늘리는 이야기였지만, 그 뒤의 역사는 정반대입니다. **Query head는 그대로 두고 Key/Value head를 줄이는** 방향으로 흘러왔습니다. 이유는 하나, KV cache 때문입니다.

## 1. 쉬운 비유: 같은 글을 읽는 여덟 명의 편집자

{{< analogy title="한 명이 다 보면 평균이 된다" >}}
원고 하나를 편집자 한 명이 검토하면 맞춤법, 사실관계, 말투를 한꺼번에 봐야 해서 어느 것도 날카롭지 않습니다. 여덟 명이 **각자 한 가지 관점**으로 읽고 메모를 합치면 훨씬 좋습니다.

- head 1은 "바로 앞 token"만 봅니다.
- head 2는 "it이 가리키는 명사"를 찾습니다.
- head 3은 "같은 단어가 앞에 또 있었나"를 봅니다.

마지막에 메모 여덟 장을 이어 붙이고(concat) 한 번 정리하면(W^O) 끝입니다.
{{< /analogy >}}

논문의 표현은 이렇습니다. "With a single attention head, averaging inhibits this." attention은 가중 **평균**이라서, head가 하나면 여러 관점이 한 숫자로 뭉개진다는 뜻입니다.

## 2. 논문의 언어로

{{< fig src="/img/papers/transformer-mha.webp" cite="Vaswani et al., Attention Is All You Need (2017)" paper="1706.03762" n="Figure 2 (right)" license="Google 허가: 학술 목적의 표·그림 재사용, 출처 표기" size="narrow" >}}
V, K, Q를 각각 h번 다르게 Linear로 투영하고, h개의 attention을 병렬로 돌린 뒤 Concat → Linear.
{{< /fig >}}

{{< eq tex="\mathrm{MultiHead}(Q,K,V) = \mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)W^O,\quad \mathrm{head}_i = \mathrm{Attention}(QW_i^Q,\; KW_i^K,\; VW_i^V)" >}}
h | head 개수. 원 논문은 8, Llama 3.1 70B는 64, DeepSeek-V3는 128입니다.
W_i^Q, W_i^K | $\mathbb{R}^{d_{\text{model}} \times d_k}$. i번째 head가 "무엇을 묻고, 무엇으로 검색되는지"를 정합니다.
W_i^V | $\mathbb{R}^{d_{\text{model}} \times d_v}$. 실제로 가져올 내용.
W^O | $\mathbb{R}^{hd_v \times d_{\text{model}}}$. 이어 붙인 결과를 residual stream으로 되돌리는 정리 단계.
{{< /eq >}}

**head를 늘려도 계산량은 거의 그대로입니다.** 원 논문은 d_model = 512, h = 8로 두고 d_k = 512 / 8 = 64를 씁니다. 512차원 attention 한 번이나 64차원 attention 여덟 번이나 projection parameter는 똑같이 3 × 512 × 512 = 786,432개입니다. 공짜로 관점만 늘어난 셈입니다.

{{< callout type="insight" title="요즘 모델은 h × head_dim = d_model이 아니어도 된다" >}}
Qwen4는 hidden size가 2048인데 attention은 16 head × head_dim 256 = **4096**입니다. Gemma 4 31B도 hidden 5376과 상관없이 head_dim을 따로 정합니다. head_dim은 이제 독립적인 설계 변수입니다.
{{< /callout >}}

## 3. KV head를 다시 줄이다: MQA와 GQA

추론할 때는 지나간 모든 token의 K와 V를 저장해 둡니다([KV cache](/foundations/kv-cache/)). 저장량은 **KV head 수에 비례**합니다.

{{< eq tex="\text{KV cache per token} = 2 \times n_{\text{layer}} \times n_{\text{kv}} \times d_{\text{head}} \times \text{bytes}" >}}
2 | Key와 Value.
n_{\text{kv}} | KV head 수. MHA는 h, GQA는 그룹 수 G, MQA는 1입니다.
{{< /eq >}}

Llama 3.1 70B(80 layer, 64 head, head_dim 128, BF16)로 계산해 보겠습니다.

| 방식 | KV head | token당 KV | 128K context 하나 |
|---|---|---|---|
| MHA (가정) | 64 | 2.62 MB | 344 GB |
| **GQA (실제)** | **8** | **0.33 MB** | **43 GB** |
| MQA (가정) | 1 | 0.04 MB | 5.4 GB |

MHA였다면 사용자 한 명의 대화가 H100 네 장을 넘게 차지합니다.

- **MQA** (Shazeer, 2019): KV head를 하나만 둡니다. 가장 빠르지만 품질이 떨어질 수 있습니다.
- **GQA** (Ainslie et al., 2023): query head를 G개 그룹으로 나누고 **그룹마다** KV head 하나를 공유합니다. G = 1이면 MQA, G = h면 MHA입니다. 논문은 이미 학습된 MHA 모델의 KV head를 그룹별로 평균낸 뒤, 원래 학습량의 5%만 더 학습해도 MHA에 가까운 품질이 나온다는 것을 보였습니다.

{{< widget name="mha-heads" >}}

**해 볼 것.** GQA의 그룹 수를 8에서 1로 내리면서 선이 어떻게 모이는지 보세요. MLA로 바꾸면 KV head를 줄이는 대신 **압축된 latent 하나**를 공유합니다. 자세한 내용은 [MLA](/foundations/mla/)에서 다룹니다.

## 4. Attention sink와 output gate

### 문제: 볼 게 없어도 어딘가는 봐야 한다

softmax의 출력은 합이 항상 1입니다. 그래서 head가 "지금은 볼 게 없다"고 말할 방법이 없습니다. 모델이 찾아낸 해결책은 **의미 없는 첫 token에 attention을 버리는 것**입니다. 이것이 **attention sink**입니다.

Qwen 팀의 Gated Attention 논문은 이 현상을 숫자로 보여줍니다. baseline 모델에서는 layer 평균 **46.7%** 의 attention이 첫 token으로 갑니다.

### 해결: 출력에 문을 달기

{{< eq tex="Y' = Y \odot \sigma(XW_\theta)" caption="Gated Attention 논문의 notation" >}}
Y | scaled dot-product attention의 출력 (head들을 이어 붙인 것).
X | 이 layer의 입력. 즉 **query 쪽 token**이 문을 얼마나 열지 정합니다.
\sigma | sigmoid. 0이면 닫힘, 1이면 완전히 열림.
{{< /eq >}}

이제 "볼 게 없다"는 말을 gate = 0으로 할 수 있습니다. 논문에서는 첫 token으로 가는 비율이 46.7%에서 **4.8%** 로 줄었습니다. 논문은 효과가 두 가지에서 온다고 설명합니다.

1. **Non-linearity**: $W_V$와 $W_O$는 연달아 있는 linear layer라서 합치면 low-rank 행렬 하나와 같습니다. 그 사이에 sigmoid를 끼우면 표현력이 커집니다.
2. **Sparsity**: 필요 없는 head의 출력을 0 가까이 눌러 줍니다.

Qwen4는 이 gate를 query projection에서 함께 뽑습니다.

{{< codenote repo="huggingface/transformers" path="src/transformers/models/qwen4_moe/modeling_qwen4_moe.py" fn="Qwen4MoeTextAttention.forward" line="1419" branch="d21dedb0b9e270a24da1f0df4cc169510b54dd8d" >}}
`q_proj`의 출력이 2배 크기입니다. 반은 query로, 반은 gate로 씁니다. Q와 K에는 QK-Norm도 걸려 있습니다.
{{< /codenote >}}

```python
query_states, gate = torch.chunk(                 # 2배로 뽑아서 반으로 나눈다
    self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
)
gate = gate.reshape(*input_shape, -1)
query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)               # QK-Norm
key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
# … attention 계산 …
attn_output = attn_output * torch.sigmoid(gate)   # output gate
attn_output = self.o_proj(attn_output)
```

{{< callout type="attack" title="Attention sink는 보안에도 중요하다" >}}
첫 몇 token이 attention을 독점하면, 그 자리에 무엇이 있느냐가 출력에 큰 영향을 줍니다. system prompt가 바로 그 자리에 있습니다. 반대로 긴 context에서 sink를 잘못 지우면 모델이 갑자기 망가지기도 합니다([Efficient Attention](/foundations/efficient-attention/)).
{{< /callout >}}

## 5. 코드로 확인: GQA는 결국 "복사"다

{{< codenote repo="huggingface/transformers" path="src/transformers/models/llama/modeling_llama.py" fn="repeat_kv" line="168" branch="d21dedb0b9e270a24da1f0df4cc169510b54dd8d" >}}
cache에는 8개 KV head만 저장하고, 계산 직전에 n_rep배로 늘려 query head 수와 맞춥니다.
{{< /codenote >}}

```python
def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:                                  # MHA면 할 일이 없다
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
```

## 6. 2026년 모델에서는

| 모델 | Query head | KV head | 특징 |
|---|---|---|---|
| Llama 3.1 70B | 64 | 8 | 표준적인 GQA |
| MiniMax-M3 | 64 | 4 | GQA + sparse attention + head별 QK-Norm |
| Qwen4 | 16 | 2 | GQA + output gate + QSA |
| Gemma 4 31B (global layer) | 32 | 4 | K와 V의 projection을 공유 |
| DeepSeek-V3 / GLM-5.3 / Kimi K3 | 128 / 64 / 96 | – | MLA (latent 512차원) |
| DeepSeek-V4-Pro | 128 | 1 | 압축된 entry 하나를 K와 V로 함께 사용 |

## 정리: 다음에 볼 것

- KV를 줄이는 다른 길, low-rank 압축: [MLA](/foundations/mla/)
- Q와 K에 위치 정보를 넣는 방법: [Positional Encoding · RoPE](/foundations/positional-encoding/)
- 기본 attention으로 돌아가기: [Attention](/foundations/attention/)
