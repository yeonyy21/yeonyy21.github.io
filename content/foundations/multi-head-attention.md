---
title: "Multi-head attention과 GQA, 여러 눈으로 보고 기억은 나눠 쓰기"
linkTitle: "Multi-head attention과 GQA"
description: "attention을 여러 개로 쪼개는 이유와, 그중 Key와 Value만 다시 줄이게 된 이유를 숫자로 비교합니다."
terms: [attention, qkv, softmax, kv-cache, residual]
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
    - { t: "Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free", who: "Qiu et al. (Qwen)", y: 2025, arxiv: "2505.06708", notepage: "/papers/gated-attention/", note: "Qwen3-Next와 Qwen4가 쓰는 output gate. Figure 2의 attention sink 비교를 보세요." }
  code:
    - { repo: "harvardnlp/annotated-transformer", ref: "debc9fd747bb2123160a98046ad1c2d4da44a567", path: "the_annotated_transformer.py", line: 589, fn: "MultiHeadedAttention", what: "논문 식을 거의 그대로 옮긴 구현." }
    - { repo: "huggingface/transformers", ref: "d21dedb0b9e270a24da1f0df4cc169510b54dd8d", path: "src/transformers/models/llama/modeling_llama.py", line: 168, fn: "repeat_kv", what: "GQA의 핵심. KV head를 복사해 query head 수에 맞춥니다." }
    - { repo: "huggingface/transformers", ref: "d21dedb0b9e270a24da1f0df4cc169510b54dd8d", path: "src/transformers/models/qwen4_moe/modeling_qwen4_moe.py", line: 1419, fn: "Qwen4MoeTextAttention", what: "q_proj 하나에서 query와 gate를 같이 뽑아내는 부분." }
---

원고 하나를 편집자 한 명이 보면 맞춤법과 사실 관계와 말투를 한꺼번에 챙겨야 합니다. 여덟 명이 하나씩 맡아 읽고 메모를 합치는 편이 낫습니다. multi-head attention도 작은 attention을 여러 개 두고 각자 다른 관점으로 읽게 합니다. 어떤 head는 바로 앞 단어를 보고, 어떤 head는 it이 가리키는 명사를 찾습니다.

논문은 head가 하나뿐이면 여러 관점이 평균으로 뭉개진다고 설명합니다. attention은 여러 단어의 내용을 비율대로 섞는 계산입니다. 문법을 보려고 앞 단어에 50%, 뜻을 보려고 먼 단어에 50%를 주면 두 정보가 반씩 섞여 이도 저도 아닌 값이 됩니다. 나눠서 보면 섞이지 않습니다.

## 쪼개도 계산은 늘지 않는다

{{< fig src="/img/papers/transformer-mha.webp" cite="Vaswani et al., Attention Is All You Need (2017)" paper="1706.03762" n="Figure 2 (right)" license="Google 허가: 학술 목적의 표·그림 재사용, 출처 표기" size="narrow" >}}
V, K, Q를 각각 h번 다르게 Linear로 투영하고, h개의 attention을 병렬로 돌린 뒤 Concat → Linear.
{{< /fig >}}

{{< eq tex="\mathrm{MultiHead}(Q,K,V) = \mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)W^O,\quad \mathrm{head}_i = \mathrm{Attention}(QW_i^Q,\; KW_i^K,\; VW_i^V)" >}}
h | head 개수. 원 논문은 8, Llama 3.1 70B는 64, DeepSeek-V3는 128입니다.
W_i^Q, W_i^K | $\mathbb{R}^{d_{\text{model}} \times d_k}$. i번째 head가 "무엇을 묻고, 무엇으로 검색되는지"를 정합니다.
W_i^V | $\mathbb{R}^{d_{\text{model}} \times d_v}$. 실제로 가져올 내용.
W^O | $\mathbb{R}^{hd_v \times d_{\text{model}}}$. 이어 붙인 결과를 residual stream으로 되돌리는 정리 단계.
{{< /eq >}}

식을 말로 옮기면 세 단계입니다. 먼저 Q, K, V에 head마다 다른 행렬을 곱해 작은 묶음을 h벌 만듭니다. 묶음마다 attention을 따로 계산합니다. 마지막으로 결과를 옆으로 이어 붙이고(Concat) 행렬 $W^O$를 한 번 곱해 정리합니다. 각 head가 무엇을 볼지는 사람이 정해 주지 않습니다. 학습하다 보면 저절로 역할이 갈립니다.

원 논문은 512차원을 head 8개로 나눠 64차원씩 씁니다. 512차원짜리 한 번이나 64차원짜리 여덟 번이나 Q, K, V를 만드는 parameter는 3 × 512 × 512 = 786,432개로 같습니다. 비용은 그대로인데 관점만 늘었습니다.

요즘은 head 수 × head 크기를 모델 차원에 맞추지 않기도 합니다. Qwen4는 모델 차원이 2048인데 attention은 16 head × 256으로 4096차원을 씁니다.

## Key와 Value는 왜 다시 줄였나

모델이 글을 쓸 때는 지나온 모든 단어의 K와 V를 저장해 둡니다. 다음 단어를 고를 때마다 앞 단어들의 K와 V가 다시 필요한데, 매번 새로 계산하면 느리기 때문입니다. 이 저장 공간이 [KV cache](/foundations/kv-cache/)입니다. head가 64개라면 K와 V도 64벌을 저장해야 하니, 크기는 K와 V를 가진 head(KV head)의 수에 비례합니다.

{{< eq tex="\text{KV cache per token} = 2 \times n_{\text{layer}} \times n_{\text{kv}} \times d_{\text{head}} \times \text{bytes}" >}}
2 | Key와 Value.
n_{\text{kv}} | KV head 수. MHA는 h, GQA는 그룹 수 G, MQA는 1입니다.
{{< /eq >}}

Llama 3.1 70B(80 layer, 64 head, head 크기 128, BF16)로 계산해 보겠습니다. head를 줄이지 않는다면 단어 하나에 2 × 80 × 64 × 128개의 숫자가 필요하고, 숫자 하나가 2 byte이니 2.62 MB입니다. 휴대폰 사진 한 장 크기가 단어마다 쌓입니다.

| 방식 | KV head | token당 KV | 128K context 하나 |
|---|---|---|---|
| MHA (가정) | 64 | 2.62 MB | 344 GB |
| GQA (실제) | 8 | 0.33 MB | 43 GB |
| MQA (가정) | 1 | 0.04 MB | 5.4 GB |

head를 줄이지 않았다면 사용자 한 명의 대화가 80 GB짜리 H100을 네 장 넘게 차지합니다. 그래서 Q head는 그대로 두고 K와 V만 나눠 쓰는 방법이 나왔습니다.

MQA(Shazeer, 2019)는 모든 head가 K와 V 한 벌을 같이 씁니다. 가장 가볍지만 품질이 떨어지기도 합니다. GQA(Ainslie et al., 2023)는 그 중간입니다. head 64개를 8개씩 묶어 묶음마다 한 벌씩 두면 K와 V는 8벌만 저장하면 됩니다. 질문(Q)은 64가지 그대로이고 자료(K와 V)만 나눠 봅니다.

GQA 논문은 이미 학습된 모델도 바꿀 수 있다고 보고했습니다. KV head를 묶음별로 평균 낸 다음 원래 학습량의 5%만 더 가르치면 품질이 거의 돌아옵니다.

{{< widget name="mha-heads" >}}

GQA의 묶음 수를 8에서 1로 내리면서 선이 모이는 모습을 보세요. MLA로 바꾸면 head를 줄이지 않고 압축된 숫자 한 묶음을 같이 씁니다. 이 방법은 [MLA](/foundations/mla/)에서 따로 다룹니다.

## 볼 것이 없을 때 시선을 버리는 자리

softmax의 결과는 합이 항상 1입니다. 시선 100%를 반드시 어딘가에 나눠 줘야 해서, head가 지금은 볼 것이 없다고 말할 방법이 없습니다. 그래서 모델은 지루한 발표를 듣는 사람이 벽시계만 쳐다보듯, 별 뜻 없는 첫 단어에 시선을 몰아 버리는 요령을 배웠습니다. 이 현상을 attention sink라고 부릅니다. Qwen 팀이 재 보니 layer 평균으로 attention의 46.7%가 첫 단어로 가고 있었습니다.

해결책은 출력에 문을 다는 것이었습니다. 아래 식의 σ는 sigmoid라는 함수입니다. 어떤 숫자를 넣어도 0과 1 사이의 값으로 바꿔 줍니다. attention의 결과 Y에 이 값을 곱하면 0일 때는 결과가 사라지고 1일 때는 그대로 지나갑니다.

{{< eq tex="Y' = Y \odot \sigma(XW_\theta)" caption="Gated Attention 논문의 notation" >}}
Y | scaled dot-product attention의 출력 (head들을 이어 붙인 것).
X | 이 layer의 입력. 즉 query 쪽 token이 문을 얼마나 열지 정합니다.
\sigma | sigmoid. 0이면 닫힘, 1이면 완전히 열림.
{{< /eq >}}

문을 닫으면 아무것도 가져오지 않습니다. 이렇게 하자 첫 단어로 가는 비율이 46.7%에서 4.8%로 줄었습니다. 논문은 이유를 두 가지로 설명합니다. 먼저 표현력이 커졌습니다. 행렬 곱을 두 번 연달아 하면 행렬 하나를 곱한 것과 다를 바가 없는데, 사이에 sigmoid가 끼면서 더 복잡한 관계를 배우게 됐습니다. 또 필요 없는 head의 출력이 0 가까이 눌려서 방해하지 않게 됐습니다.

Qwen4는 이 문을 Query를 만들 때 같이 뽑습니다.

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

첫 단어 자리는 보안에서도 눈여겨볼 곳입니다. 서비스의 system prompt가 놓이는 자리와 겹치기 때문입니다. 긴 글을 줄이려고 앞부분 기억을 잘못 지우면 모델이 갑자기 망가지기도 합니다.

## GQA의 코드는 복사 한 줄

KV head가 8벌이고 Q head가 64개라면 그대로는 짝이 맞지 않습니다. 저장할 때는 8벌만 두고, 계산하기 직전에 한 벌을 8번씩 복사해서 Q head 수에 맞춥니다.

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

## 요즘 모델이 고른 숫자

| 모델 | Query head | KV head | 특징 |
|---|---|---|---|
| Llama 3.1 70B | 64 | 8 | 표준적인 GQA |
| MiniMax-M3 | 64 | 4 | GQA + sparse attention + head별 QK-Norm |
| Qwen4 | 16 | 2 | GQA + output gate + QSA |
| Gemma 4 31B (global layer) | 32 | 4 | K와 V의 projection을 공유 |
| DeepSeek-V3 / GLM-5.3 / Kimi K3 | 128 / 64 / 96 | – | MLA (latent 512차원) |
| DeepSeek-V4-Pro | 128 | 1 | 압축된 entry 하나를 K와 V로 함께 사용 |

KV head가 적을수록 긴 글을 싸게 다룹니다. 다음 글에서는 이 K와 Q에 단어의 순서를 어떻게 적어 넣는지 봅니다.
