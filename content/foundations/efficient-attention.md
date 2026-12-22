---
title: "Efficient Attention — sliding window에서 DSA, QSA, CSA까지"
linkTitle: "Sparse · Efficient Attention"
description: "모든 token을 다 볼 필요가 있을까요? Sliding window, attention sink, 그리고 2026년 모델의 sparse attention 다섯 가지를 비교합니다."
weight: 42
stage: 4
icon: "🕸️"
components: [attention, kv-cache, context]
widgets: [sparse-attention]
models: [qwen4-35b-a3b, deepseek-v4-pro, glm-5.3, minimax-m3, gemma-4-31b, gpt-oss-120b]
refs:
  papers:
    - { t: "Longformer: The Long-Document Transformer", who: "Beltagy et al.", y: 2020, arxiv: "2004.05150", note: "sliding window + global attention 조합의 고전." }
    - { t: "Efficient Streaming Language Models with Attention Sinks", who: "Xiao et al.", y: 2023, arxiv: "2309.17453", note: "StreamingLLM. 처음 몇 token을 버리면 왜 모델이 망가지는지." }
    - { t: "Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention", who: "Yuan et al. (DeepSeek)", y: 2025, arxiv: "2502.11089", note: "학습 때부터 sparse하게. DSA와 CSA의 뿌리." }
    - { t: "MiniMax Sparse Attention", who: "Lai et al.", y: 2026, arxiv: "2606.13392", note: "GQA 위에 block 단위 선택을 얹은 단순한 설계." }
    - { t: "DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence", who: "DeepSeek-AI", y: 2026, arxiv: "2606.19348", notepage: "/papers/deepseek-v4/", note: "CSA와 HCA." }
  code:
    - { repo: "deepseek-ai/DeepSeek-V3.2-Exp", ref: "87e509a2e5a100d221c97df52c6e8be7835f0057", path: "inference/model.py", line: 435, fn: "Indexer", what: "DSA의 lightning indexer. 어떤 token을 볼지 고르는 작은 네트워크." }
    - { repo: "huggingface/transformers", ref: "d21dedb0b9e270a24da1f0df4cc169510b54dd8d", path: "src/transformers/models/qwen4_moe/modeling_qwen4_moe.py", line: 1316, fn: "Qwen4MoeTextQSAIndexer", what: "token 4개를 평균내 block으로 만든 뒤 고르는 QSA." }
    - { repo: "mit-han-lab/streaming-llm", ref: "2e5042606d69933d88fbf909bd77907456b9b4dd", path: "streaming_llm/kv_cache.py", line: 23, fn: "StartRecentKVCache", what: "처음 몇 개 + 최근 몇 개만 남기는 cache." }
---

**Efficient attention은 "모든 token을 다 보지 않고도 필요한 것을 놓치지 않는 방법"을 찾는 연구입니다.** 1M token에서 full attention은 token 하나를 만들 때마다 100만 개를 다 봐야 합니다. 2026년의 답은 거의 한곳으로 모이고 있습니다. **작은 네트워크가 먼저 훑어보고, 고른 것만 제대로 본다**는 것입니다.

## 1. 쉬운 비유: 책에서 답 찾기

{{< analogy title="1,000쪽짜리 책에서 답을 찾는 네 가지 방법" >}}
1. **Full attention**: 처음부터 끝까지 정독합니다. 정확하지만 느립니다.
2. **Sliding window**: 방금 읽은 다섯 쪽만 다시 봅니다. 빠르지만 앞부분은 잊습니다.
3. **압축 (compression)**: 각 장의 **요약**만 봅니다. 전체 흐름은 알지만 세부 숫자는 모릅니다.
4. **Sparse (top-k)**: **색인(index)** 에서 관련 쪽수를 찾아 그 쪽만 정독합니다.

최신 모델은 4번을 중심으로 2번과 3번을 섞어 씁니다.
{{< /analogy >}}

{{< widget name="sparse-attention" >}}

**해 볼 것.** 앞쪽에 숨은 중요한 token(★)을 마지막 query가 볼 수 있는지 방식마다 확인해 보세요. Sliding window는 놓치고, top-k는 찾아냅니다.

## 2. 규칙으로 정하기: sliding window와 local/global

가장 간단한 방법은 **최근 w개만** 보는 것입니다. 계산은 n²에서 n × w로, KV cache는 w개로 고정됩니다. window 밖의 정보는 layer를 여러 번 거치며 전달되거나, 중간에 끼워 둔 **global layer**가 가져옵니다.

| 모델 | window | 배치 |
|---|---|---|
| Gemma 4 31B | 1024 | local 5개마다 global 1개, 마지막 layer는 global |
| gpt-oss | 128 | local과 full을 번갈아 |
| Llama 4 | 8192 chunk | 4개 중 1개가 global (NoPE) |

### 앞부분을 버리면 왜 망가질까: attention sink

그렇다면 cache에서 오래된 token을 그냥 지우면 되지 않을까요? StreamingLLM 논문이 이 실험을 했고, **맨 처음 token 몇 개를 지우는 순간** 모델이 무너졌습니다.

{{< fig src="/img/papers/sink-llama2.webp" cite="Xiao et al., Efficient Streaming Language Models with Attention Sinks (ICLR 2024)" paper="2309.17453" n="Figure 2" license="CC BY 4.0" size="mid" >}}
Llama-2-7B의 layer별 평균 attention. 처음 두 layer는 최근 token을 보지만, 그 위의 layer들은 **맨 첫 token**(왼쪽 세로줄)에 attention을 몰아줍니다.
{{< /fig >}}

softmax는 합이 1이어야 하므로, 볼 것이 없을 때 attention을 버릴 **하수구(sink)** 가 필요합니다. 모델은 항상 존재하는 첫 token을 그 용도로 씁니다. 하수구를 없애면 남은 attention이 엉뚱한 곳으로 넘칩니다. 해결은 간단합니다. **처음 몇 개 + 최근 w개**를 함께 남기면 됩니다.

최신 모델은 이 문제를 구조에서 풉니다. Qwen4는 [output gate](/foundations/multi-head-attention/)로 sink 자체를 줄이고, DeepSeek-V4는 softmax 분모에 **학습되는 sink 항**을 따로 더해 attention의 합이 1보다 작아질 수 있게 했습니다.

## 3. 학습해서 정하기: sparse attention

규칙 대신 **모델이 직접** 볼 곳을 고르게 하자는 것이 sparse attention입니다. 어려운 점은 "고르는 비용"입니다. 제대로 고르려고 100만 개를 full attention으로 채점하면 아무 소용이 없습니다.

{{< diagram caption="2단계 sparse attention의 공통 뼈대. DSA, QSA, MSA가 모두 이 모양입니다." >}}<svg viewBox="0 0 720 190" role="img" aria-label="indexer와 main attention의 2단계 구조">
<defs><marker id="spA" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L8 4L0 8z" style="fill:var(--secondary)"/></marker></defs>
<g style="stroke:var(--secondary);stroke-width:1.6;fill:none" marker-end="url(#spA)"><path d="M138 95H176"/><path d="M356 95H394"/><path d="M548 95H586"/></g>
<rect x="14" y="60" width="124" height="70" rx="10" style="fill:var(--c-mem);opacity:.2;stroke:var(--c-mem)"/><rect x="180" y="42" width="176" height="106" rx="10" style="fill:var(--c-model);opacity:.18;stroke:var(--c-model)"/><rect x="398" y="60" width="150" height="70" rx="10" style="fill:none;stroke:var(--border);stroke-width:2"/><rect x="590" y="42" width="116" height="106" rx="10" style="fill:var(--c-attn);opacity:.18;stroke:var(--c-attn)"/>
<g style="fill:var(--primary);font-size:13.5px;font-weight:700;text-anchor:middle"><text x="76" y="90">지난 token</text><text x="268" y="72">① Indexer</text><text x="473" y="90">top-k 선택</text><text x="648" y="72">② 본 attention</text></g>
<g style="fill:var(--secondary);font-size:12px;text-anchor:middle"><text x="76" y="110">최대 1M개</text><text x="268" y="94">작은 vector로 전부 훑기</text><text x="268" y="113">차원이 작고 softmax 없음</text><text x="268" y="132">→ 싸다</text><text x="473" y="110">약 2,000 token</text><text x="648" y="94">고른 것만</text><text x="648" y="113">제대로 계산</text><text x="648" y="132">→ 정확하다</text></g></svg>{{< /diagram >}}

{{< eq tex="I_{t,s} = \sum_{h} w_h \cdot \mathrm{ReLU}(q_h \cdot K_s)" caption="DeepSeek의 lightning indexer score (DeepSeek-V4 보고서의 notation)" >}}
I_{t,s} | 지금 token t에게 과거 token(또는 block) s가 얼마나 중요한지.
q_h | indexer 전용 query. head가 여러 개입니다.
K_s | indexer 전용 key. head 하나를 공유해서 아주 작습니다.
w_h | head별 weight. softmax가 없어서 빠르고 낮은 정밀도로도 계산할 수 있습니다.
{{< /eq >}}

### 2026년의 다섯 가지 설계

| 이름 | 모델 | 고르는 단위 | 고르는 양 | 특징 |
|---|---|---|---|---|
| **DSA** | DeepSeek-V3.2, GLM-5.3 | token 1개 | 상위 2,048개 | MLA와 결합 |
| **QSA** | Qwen4 | token 4개 평균 = block | 512 block (2,048 token) | GQA + output gate와 결합 |
| **MSA** | MiniMax-M3 | block, 점수는 block 안의 최댓값 | GQA 그룹마다 따로 | 최근 block은 항상 포함 |
| **CSA** | DeepSeek-V4 | 4개를 압축한 entry | 상위 1,024개 | **압축본 자체**를 K, V로 사용 |
| **HCA** | DeepSeek-V4 | 128개를 압축한 entry | 고르지 않고 전부 | 1M이어도 8,192개뿐 |

QSA와 CSA의 차이가 핵심입니다. 둘 다 4개씩 묶지만, **QSA는 묶음으로 고른 뒤 원래 token 4개를 봅니다.** 그래서 KV cache 자체는 줄지 않습니다. **CSA는 압축된 entry만 저장하고 그것을 봅니다.** 그래서 KV cache도 4분의 1이 됩니다. 대신 세부 정보를 잃을 위험이 있어서, DeepSeek-V4는 최근 128 token을 원본으로 보는 sliding window를 함께 둡니다.

MiniMax 논문은 109B 모델에서 MSA가 GQA와 비슷한 성능을 내면서 1M context 기준 prefill 14.2배, decoding 7.6배 빨라졌다고 보고합니다.

{{< callout type="question" title="고르는 네트워크는 어떻게 학습할까?" >}}
top-k 선택은 미분이 안 됩니다. "이걸 골랐어야 했다"는 gradient가 indexer까지 흐르지 않습니다. 그래서 MSA는 본 attention의 실제 분포를 정답으로 삼아 indexer가 따라 하도록 **KL loss**를 추가합니다.
{{< /callout >}}

## 4. 코드로 확인

{{< codenote repo="huggingface/transformers" path="src/transformers/models/qwen4_moe/modeling_qwen4_moe.py" fn="Qwen4MoeTextQSAIndexer.forward" line="1316" branch="d21dedb0b9e270a24da1f0df4cc169510b54dd8d" >}}
token 4개의 key를 평균내고(mean) → normalize → block 첫 위치의 RoPE로 돌립니다.
{{< /codenote >}}

```python
# Compress pools by mean -> norm -> (grouped) rope
keys, cos_groups, sin_groups = groups.split([self.index_head_dim, rope_dim, rope_dim], dim=-1)
k = self.k_layernorm(keys.float().mean(dim=2).to(k.dtype))     # 4 token → key 하나
k = apply_rotary_pos_emb(
    k.unsqueeze(2), cos=cos_groups[:, :, 0], sin=sin_groups[:, :, 0], unsqueeze_dim=2
).squeeze(2)
# …
return self.selector(q, k, attention_mask, **kwargs)           # 점수 → top-k block
```

아이디어 자체는 몇 줄로 흉내 낼 수 있습니다.

```python
import numpy as np
rng = np.random.default_rng(1); n, d, g, k = 64, 16, 4, 3
K = rng.normal(size=(n, d)); q = K[9] * 2 + rng.normal(size=d) * .3   # 9번 token과 관련된 질문
block_keys = K.reshape(n // g, g, d).mean(1)                          # 4개씩 평균 → 16 block
top = np.argsort(-(block_keys @ q))[:k]                               # indexer: 상위 3 block
cand = (top[:, None] * g + np.arange(g)).ravel()                      # 원래 token 12개로 펼침
s = K[cand] @ q / d**.5; p = np.exp(s - s.max()); p /= p.sum()
print(len(cand), "개만 보고 찾은 token:", cand[p.argmax()])           # 12 개만 보고 찾은 token: 9
```

{{< callout type="attack" title="고르는 네트워크도 공격 표면이 된다" >}}
sparse attention에서는 indexer가 고르지 않은 token은 **존재하지 않는 것과 같습니다.** 그렇다면 공격자의 문장이 항상 뽑히게 만들거나, 안전 지시가 뽑히지 않게 밀어낼 수 있을까요? 아직 공개된 연구가 많지 않은 질문입니다. [MoE router를 노린 공격](/papers/moe-prompt-stealing/)이 "top-k로 고르는 부품"의 위험을 먼저 보여준 사례입니다.
{{< /callout >}}

## 정리: 다음에 볼 것

- 고르는 대신 요약해 버리는 길: [Linear Attention](/foundations/linear-attention/)
- CSA와 HCA를 자세히: [DeepSeek-V4 노트](/papers/deepseek-v4/)
- QSA가 들어 있는 모델 전체: [Qwen4 해부](/papers/qwen4/)
