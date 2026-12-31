---
title: "Sparse attention, 다 읽지 않고 필요한 곳만 골라 보기"
linkTitle: "Sparse attention"
description: "100만 단어를 매번 다 볼 수는 없습니다. 최근 것만 보는 방법, 색인으로 고르는 방법을 비교하고 DeepSeek, Qwen, MiniMax의 설계를 나란히 놓습니다."
terms: [attention, context-window, softmax, kv-cache, qkv, mha]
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
    - { t: "Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention", who: "Yuan et al. (DeepSeek)", y: 2025, arxiv: "2502.11089", notepage: "/papers/native-sparse-attention/", note: "학습 때부터 sparse하게. DSA와 CSA의 뿌리." }
    - { t: "MiniMax Sparse Attention", who: "Lai et al.", y: 2026, arxiv: "2606.13392", note: "GQA 위에 block 단위 선택을 얹은 단순한 설계." }
    - { t: "DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence", who: "DeepSeek-AI", y: 2026, arxiv: "2606.19348", notepage: "/papers/deepseek-v4/", note: "CSA와 HCA." }
  code:
    - { repo: "deepseek-ai/DeepSeek-V3.2-Exp", ref: "87e509a2e5a100d221c97df52c6e8be7835f0057", path: "inference/model.py", line: 435, fn: "Indexer", what: "DSA의 lightning indexer. 어떤 token을 볼지 고르는 작은 네트워크." }
    - { repo: "huggingface/transformers", ref: "d21dedb0b9e270a24da1f0df4cc169510b54dd8d", path: "src/transformers/models/qwen4_moe/modeling_qwen4_moe.py", line: 1316, fn: "Qwen4MoeTextQSAIndexer", what: "token 4개를 평균내 block으로 만든 뒤 고르는 QSA." }
    - { repo: "mit-han-lab/streaming-llm", ref: "2e5042606d69933d88fbf909bd77907456b9b4dd", path: "streaming_llm/kv_cache.py", line: 23, fn: "StartRecentKVCache", what: "처음 몇 개 + 최근 몇 개만 남기는 cache." }
---

1,000쪽짜리 책에서 답을 찾아야 한다면 어떻게 하시겠습니까? 처음부터 끝까지 정독하면 확실하지만 느립니다. 방금 읽은 다섯 쪽만 다시 보면 빠르지만 앞부분을 놓칩니다. 장마다 요약만 읽으면 흐름은 알아도 정확한 숫자를 모릅니다. 색인에서 쪽수를 찾아 그 쪽만 정독하는 방법이 가장 낫습니다.

요즘 모델도 같은 결론에 이르렀습니다. 작은 네트워크가 먼저 훑어서 고르고, 고른 부분만 제대로 봅니다. 모든 단어를 다 보는 원래 방식을 full attention, 골라 보는 방식을 sparse attention이라고 합니다. sparse는 드문드문하다는 뜻입니다.

{{< widget name="sparse-attention" >}}

별표(★)가 붙은 중요한 단어를 마지막 단어가 볼 수 있는지 방식마다 확인해 보세요. sliding window는 놓치고 top-k는 찾아냅니다.

## 최근 것만 보기

가장 간단한 방법은 최근 w개만 보는 sliding window입니다. 글을 쓰면 창문이 오른쪽으로 한 칸씩 밀려가고, 창문 밖으로 나간 단어는 더 이상 보지 않습니다. 계산도 메모리도 w개로 묶입니다. 창 밖의 내용은 layer를 여러 번 거치며 조금씩 전해지거나, 중간에 끼워 둔 global layer가 가져옵니다. 아래 표에서 local은 창문 안만 보는 layer이고 global은 전체를 보는 layer입니다.

| 모델 | window | 배치 |
|---|---|---|
| Gemma 4 31B | 1024 | local 5개마다 global 1개, 마지막 layer는 global |
| gpt-oss | 128 | local과 full을 번갈아 |
| Llama 4 | 8192 chunk | 4개 중 1개가 global (NoPE) |

### 앞부분을 지웠더니 모델이 망가졌다

그렇다면 오래된 기억을 그냥 지우면 되지 않을까요? StreamingLLM 연구진이 해 봤더니, 맨 처음 단어 몇 개를 지우는 순간 모델이 무너졌습니다.

{{< fig src="/img/papers/sink-llama2.webp" cite="Xiao et al., Efficient Streaming Language Models with Attention Sinks (ICLR 2024)" paper="2309.17453" n="Figure 2" license="CC BY 4.0" size="mid" >}}
Llama-2-7B의 layer별 평균 attention. 처음 두 layer는 최근 token을 보지만, 그 위의 layer들은 맨 첫 token(왼쪽 세로줄)에 attention을 몰아줍니다.
{{< /fig >}}

softmax는 합이 1이어야 해서, 볼 것이 없을 때도 시선을 어딘가에 둬야 합니다. 모델은 언제나 있는 첫 단어를 그 자리로 씁니다. 첫 단어가 사라지면 갈 곳 잃은 attention이 엉뚱한 단어로 넘칩니다. 해결은 간단했습니다. 처음 몇 개와 최근 w개를 같이 남기면 됩니다.

최신 모델은 이 문제를 구조로 풉니다. Qwen4는 [출력에 문을 달아](/foundations/multi-head-attention/) 볼 것이 없다고 말하게 했습니다. DeepSeek-V4는 softmax의 나누는 값에 학습하는 항을 하나 더했습니다. 투표용지에 기권 칸이 생긴 덕분에 단어들이 받는 시선의 합이 1보다 작아도 됩니다.

## 모델이 직접 고르기

최근 몇 개처럼 규칙으로 정하지 않고 모델이 볼 곳을 고르게 하면 훨씬 정확합니다. 그런데 100만 개를 full attention으로 채점해서 고르면 아낀 것이 없습니다. 그래서 고르는 일만 하는 아주 작은 네트워크(indexer)를 따로 둡니다. 회사가 사람을 뽑을 때도 서류로 먼저 추리고 남은 사람만 면접을 봅니다. 서류 심사는 빠르고 면접은 정확합니다.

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

식은 "지금 단어의 질문과 지난 단어의 이름표를 곱해 점수를 내고, 음수는 버리고, head마다 정한 비중으로 더한다"는 뜻입니다. 점수가 높은 단어만 다음 단계로 넘어갑니다.

회사마다 고르는 단위와 양이 다릅니다. 단어를 하나씩 고르기도 하고, 몇 개를 한 묶음(block)으로 고르기도 합니다. 묶음으로 고르면 채점할 것이 줄어 빠르지만, 묶음 안에 필요 없는 단어가 딸려 옵니다.

| 이름 | 모델 | 고르는 단위 | 고르는 양 | 특징 |
|---|---|---|---|---|
| DSA | DeepSeek-V3.2, GLM-5.3 | token 1개 | 상위 2,048개 | MLA와 결합 |
| QSA | Qwen4 | token 4개 평균 = block | 512 block (2,048 token) | GQA + output gate와 결합 |
| MSA | MiniMax-M3 | block, 점수는 block 안의 최댓값 | GQA 그룹마다 따로 | 최근 block은 항상 포함 |
| CSA | DeepSeek-V4 | 4개를 압축한 entry | 상위 1,024개 | 압축본 자체를 K, V로 사용 |
| HCA | DeepSeek-V4 | 128개를 압축한 entry | 고르지 않고 전부 | 1M이어도 8,192개뿐 |

QSA와 CSA는 둘 다 단어를 4개씩 묶지만 결과가 다릅니다. Qwen4의 QSA는 묶음으로 고른 뒤 원래 단어 4개를 봅니다. 그래서 KV cache의 크기는 그대로입니다. DeepSeek-V4의 CSA는 압축한 것만 저장하고 그것을 봅니다. KV cache도 4분의 1로 줄지만 세부 내용을 잃을 위험이 생깁니다. 그래서 최근 128 token은 원본으로 보는 창을 따로 둡니다.

MiniMax 논문은 109B 모델에서 MSA가 GQA와 비슷한 성능을 내면서, 1M token을 읽는 속도가 14.2배, 쓰는 속도가 7.6배 빨라졌다고 보고합니다.

고르는 네트워크를 학습시키는 일도 간단하지 않습니다. 모델은 숫자를 조금 바꿨을 때 결과가 조금 나아지는지 보면서 배웁니다. 그런데 상위 몇 개를 고르는 일은 뽑히거나 떨어지거나 둘 중 하나라서, 점수를 조금 올려도 결과가 그대로입니다. 저것을 골랐어야 했다는 신호가 전해지지 않습니다. MSA는 본 attention이 실제로 어디를 봤는지를 정답으로 주고 indexer가 따라 하게 했습니다.

## 코드로 보기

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

원리는 몇 줄로 흉내 낼 수 있습니다.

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

## 골라 보는 구조를 노린다면

sparse attention에서 indexer가 고르지 않은 단어는 없는 것이나 마찬가지입니다. 공격자가 자기 문장이 늘 뽑히게 만들거나, 안전 지시가 뽑히지 않게 밀어낸다면 어떻게 될까요? 공개된 연구는 아직 많지 않습니다. 상위 몇 개를 고르는 부품이 위험해진 사례로는 MoE의 router를 노린 [prompt stealing](/papers/moe-prompt-stealing/)이 먼저 나와 있습니다.

고르지 않고 요약해 버리는 길도 있습니다. [Linear Attention](/foundations/linear-attention/)에서 다룹니다. CSA와 HCA는 [DeepSeek-V4 노트](/papers/deepseek-v4/)에 자세히 적었습니다. 가까운 단어만 보는 층이 왜 도움이 되는지는 [local attention 노트](/papers/local-attention/)에서 작은 실험으로 확인합니다.
