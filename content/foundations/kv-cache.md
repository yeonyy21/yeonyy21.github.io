---
title: "KV Cache — LLM 추론의 모든 것이 여기서 갈린다"
linkTitle: "KV Cache"
description: "왜 K와 V만 저장하는지, 얼마나 큰지, prefill과 decode가 왜 다른지. 최신 모델의 cache 줄이기 전략을 계산기로 비교합니다."
weight: 41
stage: 4
icon: "🗃️"
components: [kv-cache]
widgets: [kv-calculator]
models: [llama-3.1-70b, deepseek-v3, qwen4-35b-a3b, deepseek-v4-pro, gemma-4-31b]
refs:
  papers:
    - { t: "Efficient Memory Management for Large Language Model Serving with PagedAttention", who: "Kwon et al.", y: 2023, arxiv: "2309.06180", note: "vLLM. KV cache를 OS의 page처럼 관리합니다." }
    - { t: "Efficient Streaming Language Models with Attention Sinks", who: "Xiao et al.", y: 2023, arxiv: "2309.17453", note: "cache를 잘라낼 때 첫 token을 남겨야 하는 이유." }
    - { t: "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model", who: "DeepSeek-AI", y: 2024, arxiv: "2405.04434", notepage: "/papers/deepseek-v2-mla/", note: "Table 1이 방식별 KV cache 크기 공식입니다." }
  code:
    - { repo: "huggingface/transformers", ref: "d21dedb0b9e270a24da1f0df4cc169510b54dd8d", path: "src/transformers/cache_utils.py", line: 114, fn: "DynamicLayer", what: "가장 기본적인 KV cache. 새 K, V를 뒤에 이어 붙이는 것이 전부입니다." }
    - { repo: "deepseek-ai/DeepSeek-V3", ref: "9b4e9788e4a3a731f7567338ed15d3ec549ce03b", path: "inference/model.py", line: 446, fn: "MLA.forward", what: "K, V 대신 latent를 저장하는 cache." }
---

**KV cache는 이미 지나간 token들의 Key와 Value를 저장해 두고 재사용하는 메모리입니다.** 이것이 없으면 LLM은 글자 하나를 쓸 때마다 앞의 글을 처음부터 다시 읽어야 합니다. 동시에, 긴 context에서 GPU 메모리를 가장 많이 잡아먹는 주범이기도 합니다. 최근 모델 구조의 변화는 대부분 **"KV cache를 어떻게 줄일까"** 라는 질문에 대한 답입니다.

## 1. 쉬운 비유: 회의록

{{< analogy title="매번 녹음을 처음부터 다시 듣는 사람" >}}
회의에서 한마디 할 때마다 녹음을 **처음부터** 다시 듣는 사람이 있다고 해 봅시다. 한 시간째에는 한마디 하려고 한 시간을 들어야 합니다.

똑똑한 사람은 발언이 나올 때마다 요점을 **회의록에 한 줄** 적어 둡니다. 다음에 말할 때는 회의록만 훑으면 됩니다.

- **Key** = 그 줄의 제목 (찾을 때 씀)
- **Value** = 그 줄의 내용 (가져올 때 씀)
- **Query** = 지금 내가 궁금한 것. 한 번 쓰고 버립니다. 그래서 저장하지 않습니다.
{{< /analogy >}}

얼마나 차이가 날까요? prompt 1,000 token에 답변 1,000 token을 만든다고 해 보겠습니다.

- cache 없음: 1000 + 1001 + … + 1999 = **1,499,500** token을 처리
- cache 있음: 1000 + 999 = **1,999** token을 처리

**750배** 차이입니다.

### 왜 저장해도 괜찮을까

decoder의 attention에는 [causal mask](/foundations/attention/)가 있어서 각 token은 **자기 앞만** 봅니다. 뒤에 무엇이 오든 앞 token의 K와 V는 바뀌지 않습니다. 그래서 한 번 계산하면 끝까지 재사용할 수 있습니다.

## 2. Prefill과 Decode: 성격이 다른 두 단계

{{< diagram caption="같은 모델이라도 두 단계의 병목이 다르다." >}}<svg viewBox="0 0 720 200" role="img" aria-label="prefill과 decode 비교">
<rect x="14" y="16" width="300" height="168" rx="12" style="fill:var(--c-attn);opacity:.1;stroke:var(--c-attn)"/><rect x="334" y="16" width="372" height="168" rx="12" style="fill:var(--c-model);opacity:.1;stroke:var(--c-model)"/>
<g style="fill:var(--primary);font-size:15px;font-weight:700"><text x="30" y="42">① Prefill</text><text x="350" y="42">② Decode</text></g>
<g style="fill:var(--c-attn)"><rect x="30" y="58" width="22" height="22" rx="4"/><rect x="56" y="58" width="22" height="22" rx="4"/><rect x="82" y="58" width="22" height="22" rx="4"/><rect x="108" y="58" width="22" height="22" rx="4"/><rect x="134" y="58" width="22" height="22" rx="4"/><rect x="160" y="58" width="22" height="22" rx="4"/></g>
<g style="fill:var(--c-mem);opacity:.55"><rect x="350" y="58" width="22" height="22" rx="4"/><rect x="376" y="58" width="22" height="22" rx="4"/><rect x="402" y="58" width="22" height="22" rx="4"/><rect x="428" y="58" width="22" height="22" rx="4"/><rect x="454" y="58" width="22" height="22" rx="4"/><rect x="480" y="58" width="22" height="22" rx="4"/></g><rect x="510" y="58" width="22" height="22" rx="4" style="fill:var(--c-model)"/><rect x="536" y="58" width="22" height="22" rx="4" style="fill:none;stroke:var(--c-model);stroke-dasharray:4 3"/><rect x="562" y="58" width="22" height="22" rx="4" style="fill:none;stroke:var(--c-model);stroke-dasharray:4 3"/>
<g style="fill:var(--secondary);font-size:12.5px"><text x="30" y="106">prompt 전체를 한꺼번에 처리</text><text x="30" y="128">병목: GPU의 계산 속도</text><text x="30" y="150">사용자가 느끼는 것: 첫 글자까지의</text><text x="30" y="168">시간 (TTFT)</text><text x="350" y="106">token을 하나씩 생성, cache 전체를 매번 읽음</text><text x="350" y="128">병목: 메모리 대역폭 (계산기는 대부분 놀고 있음)</text><text x="350" y="150">사용자가 느끼는 것: 글자가 나오는 속도 (TPOT)</text></g></svg>{{< /diagram >}}

이 차이 때문에 두 단계를 아예 다른 GPU에서 돌리기도 합니다([Inference Serving](/foundations/inference-serving/)).

## 3. 얼마나 클까

{{< eq tex="\text{KV cache} = 2 \times n_{\text{layer}} \times n_{\text{kv}} \times d_{\text{head}} \times \text{seq} \times \text{batch} \times \text{bytes}" >}}
2 | Key와 Value.
n_{\text{layer}} | cache를 쌓는 layer 수. hybrid 모델은 **일부 layer만** 해당합니다.
n_{\text{kv}} | KV head 수 ([GQA](/foundations/multi-head-attention/)로 줄이는 부분).
\text{seq}\times\text{batch} | 길이와 동시 사용자 수에 정비례합니다.
{{< /eq >}}

<div id="kv-calc"></div>

{{< widget name="kv-calculator" >}}

Llama 3.1 70B로 128K 대화 하나를 유지하려면 KV cache만 **43 GB**입니다. weight(BF16 약 141 GB)는 모든 사용자가 나눠 쓰지만 KV cache는 **사용자마다** 필요합니다. 동시 사용자 수를 정하는 것은 결국 KV cache입니다.

## 4. 줄이는 방법 총정리

공식의 각 항을 하나씩 공략한다고 보면 외울 것이 없습니다.

| 줄이는 항 | 방법 | 모델 |
|---|---|---|
| KV head 수 | MQA, GQA | Llama 3.1, MiniMax-M3 |
| K, V의 차원 | MLA (latent 압축) | DeepSeek-V3, GLM-5.3, Kimi K3 |
| 앞의 "2" | K와 V를 하나로 공유 | DeepSeek-V4 |
| token 수 (버리기) | sliding window | Gemma 4, gpt-oss |
| token 수 (압축) | CSA 4배, HCA 128배 | DeepSeek-V4 |
| layer 수 | 일부 layer를 linear attention으로 | Qwen4 (40개 중 10개만), Kimi K3 (93개 중 24개만) |
| bytes | FP8, FP4로 저장 | DeepSeek-V4 등 |

DeepSeek-V4는 이 중 여러 개를 동시에 써서, 보고서 기준으로 GQA(KV head 8개, head_dim 128, BF16)를 쓰는 같은 크기 모델의 **약 2%** 까지 줄였습니다.

{{< callout type="note" title="Gemma 4의 K = V는 조금 다르다" >}}
Gemma 4의 model card는 global layer가 "unified Keys and Values"를 쓴다고 설명합니다. 공개된 transformers 코드를 보면 **projection은 하나**지만 normalization과 RoPE가 달라서 cache에는 K와 V를 따로 저장합니다. 위 계산기의 Gemma 4 값은 "하나만 저장하도록 최적화했을 때"를 **가정한** 하한입니다.
{{< /callout >}}

## 5. 재사용: prefix caching

같은 system prompt로 시작하는 요청이 1만 개라면 앞부분의 KV는 전부 똑같습니다. 한 번만 계산해 두고 나눠 쓰는 것이 **prefix caching**(또는 prompt caching)입니다. 상용 API에서 cache된 입력이 더 싸고 빠른 이유입니다.

다만 조건이 있습니다. **앞에서부터 한 글자도 다르지 않아야** 합니다. 중간에 token 하나가 바뀌면 그 뒤의 K, V는 모두 달라집니다. 그래서 prompt를 짤 때 변하지 않는 내용을 앞에, 날짜나 사용자 이름처럼 변하는 내용을 뒤에 둡니다.

{{< callout type="insight" title="Hybrid 모델에서는 재사용이 까다롭다" >}}
KV cache는 token마다 칸이 나뉘어 있어서 "앞의 500 token만" 잘라 쓸 수 있습니다. 하지만 [linear attention](/foundations/linear-attention/)의 state는 지금까지의 내용이 **하나의 행렬에 섞여** 있어서 되감을 수 없습니다. Qwen4 같은 hybrid 모델에서 prefix를 재사용하려면 특정 지점의 state를 **통째로 저장(snapshot)** 해 두어야 합니다.
{{< /callout >}}

{{< callout type="attack" title="빠르다는 사실이 정보를 흘린다" >}}
cache에 있는 prompt는 빨리 처리됩니다. 만약 **다른 사용자**의 cache까지 공유한다면, 응답 시간을 재서 "누군가 최근에 이 문장을 보냈다"는 사실을 알아낼 수 있습니다. 실제 상용 API에서 이 현상을 찾아낸 연구가 [Auditing Prompt Caching](/papers/prompt-cache-audit/)입니다. 방어의 핵심은 cache를 사용자·조직 단위로 분리하는 것입니다.
{{< /callout >}}

## 6. 코드로 확인

{{< codenote repo="huggingface/transformers" path="src/transformers/cache_utils.py" fn="DynamicLayer.update" line="129" branch="d21dedb0b9e270a24da1f0df4cc169510b54dd8d" >}}
KV cache의 본체는 `torch.cat` 두 줄입니다. 길이 축(`dim=-2`)으로 새 token을 이어 붙입니다.
{{< /codenote >}}

```python
self.keys = torch.cat([self.keys, key_states], dim=-2)
self.values = torch.cat([self.values, value_states], dim=-2)
```

cache를 써도 결과가 똑같다는 것을 직접 확인해 봅시다.

```python
import numpy as np
rng = np.random.default_rng(0); d = 8; X = rng.normal(size=(6, d))
Wq, Wk, Wv = rng.normal(size=(3, d, d))
def attend(q, K, V):
    s = K @ q / d**.5; p = np.exp(s - s.max()); return (p / p.sum()) @ V
full = [attend(X[t] @ Wq, X[:t+1] @ Wk, X[:t+1] @ Wv) for t in range(6)]   # 매번 처음부터
K = V = np.zeros((0, d)); cached = []
for t in range(6):                                                          # 한 줄씩 추가
    K = np.vstack([K, X[t] @ Wk]); V = np.vstack([V, X[t] @ Wv])
    cached.append(attend(X[t] @ Wq, K, V))
print(np.allclose(full, cached))      # True
```

## 정리: 다음에 볼 것

- token 수를 줄이는 구조: [Efficient Attention](/foundations/efficient-attention/)
- cache를 아예 고정 크기로: [Linear Attention](/foundations/linear-attention/)
- 여러 사용자의 cache를 관리하는 법: [Inference Serving](/foundations/inference-serving/)
