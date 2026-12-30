---
title: "KV cache, LLM이 읽은 글을 기억하는 메모리"
linkTitle: "KV cache"
description: "단어를 하나 쓸 때마다 처음부터 다시 읽지 않게 해 주는 메모리입니다. 얼마나 큰지 계산기로 재 보고, 여기서 생기는 정보 유출 문제도 봅니다."
terms: [token, attention, qkv, layer, mha, causal-mask]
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

회의에서 한마디 할 때마다 녹음을 처음부터 다시 듣는 사람이 있다고 해 봅시다. 회의가 한 시간쯤 지나면 한마디 하려고 한 시간을 들어야 합니다. 보통은 발언이 나올 때마다 요점을 한 줄 적어 두고 회의록만 훑습니다.

LLM도 단어를 하나 쓸 때마다 앞의 글을 모두 참고합니다. 이때 단어마다 세 가지 숫자 묶음을 씁니다. 지금 무엇을 찾는지 적은 Query, 각 단어의 이름표인 Key, 실제 내용인 Value입니다. 지나간 단어의 Key와 Value를 적어 두는 회의록이 KV cache입니다. Query는 지금 궁금한 것이라 한 번 쓰고 버립니다. 그래서 저장하지 않습니다.

prompt 1,000 token에 답변 1,000 token을 쓴다고 하고 차이를 세어 보겠습니다.

- cache가 없으면 1000 + 1001 + … + 1999, 모두 1,499,500 token을 처리합니다.
- cache가 있으면 1000 + 999, 1,999 token만 처리합니다.

750배 차이가 납니다. 저장해도 괜찮은 이유는 [causal mask](/foundations/attention/) 덕분입니다. causal mask는 단어가 자기보다 뒤를 보지 못하게 가리는 장치입니다. 각 단어는 자기 앞만 보기 때문에 뒤에 무엇이 와도 이미 계산한 K와 V가 바뀌지 않습니다. 뒷사람이 무슨 말을 하든 회의록에 적힌 앞사람의 발언은 그대로 남습니다.

## 읽는 단계와 쓰는 단계

LLM이 답하는 과정은 둘로 나뉩니다. prompt를 한꺼번에 읽는 단계가 prefill이고, 단어를 하나씩 쓰는 단계가 decode입니다. 챗봇에 긴 글을 붙여 넣으면 첫 글자가 나올 때까지 잠시 멈추는데, 이 시간이 prefill입니다. 그 뒤로 글자가 주르륵 나오는 동안이 decode입니다.

{{< diagram caption="같은 모델이라도 두 단계의 병목이 다르다." >}}<svg viewBox="0 0 720 200" role="img" aria-label="prefill과 decode 비교">
<rect x="14" y="16" width="300" height="168" rx="12" style="fill:var(--c-attn);opacity:.1;stroke:var(--c-attn)"/><rect x="334" y="16" width="372" height="168" rx="12" style="fill:var(--c-model);opacity:.1;stroke:var(--c-model)"/>
<g style="fill:var(--primary);font-size:15px;font-weight:700"><text x="30" y="42">① Prefill</text><text x="350" y="42">② Decode</text></g>
<g style="fill:var(--c-attn)"><rect x="30" y="58" width="22" height="22" rx="4"/><rect x="56" y="58" width="22" height="22" rx="4"/><rect x="82" y="58" width="22" height="22" rx="4"/><rect x="108" y="58" width="22" height="22" rx="4"/><rect x="134" y="58" width="22" height="22" rx="4"/><rect x="160" y="58" width="22" height="22" rx="4"/></g>
<g style="fill:var(--c-mem);opacity:.55"><rect x="350" y="58" width="22" height="22" rx="4"/><rect x="376" y="58" width="22" height="22" rx="4"/><rect x="402" y="58" width="22" height="22" rx="4"/><rect x="428" y="58" width="22" height="22" rx="4"/><rect x="454" y="58" width="22" height="22" rx="4"/><rect x="480" y="58" width="22" height="22" rx="4"/></g><rect x="510" y="58" width="22" height="22" rx="4" style="fill:var(--c-model)"/><rect x="536" y="58" width="22" height="22" rx="4" style="fill:none;stroke:var(--c-model);stroke-dasharray:4 3"/><rect x="562" y="58" width="22" height="22" rx="4" style="fill:none;stroke:var(--c-model);stroke-dasharray:4 3"/>
<g style="fill:var(--secondary);font-size:12.5px"><text x="30" y="106">prompt 전체를 한꺼번에 처리</text><text x="30" y="128">GPU의 계산 속도가 좌우</text><text x="30" y="150">사용자가 느끼는 것: 첫 글자까지의</text><text x="30" y="168">시간 (TTFT)</text><text x="350" y="106">token을 하나씩 생성, cache 전체를 매번 읽음</text><text x="350" y="128">병목: 메모리 대역폭 (계산기는 대부분 놀고 있음)</text><text x="350" y="150">사용자가 느끼는 것: 글자가 나오는 속도 (TPOT)</text></g></svg>{{< /diagram >}}

두 단계가 느려지는 이유가 달라서, 큰 서비스는 아예 다른 GPU에 나눠 맡기기도 합니다. [Inference Serving](/foundations/inference-serving/)에서 다룹니다.

## 얼마나 클까

{{< eq tex="\text{KV cache} = 2 \times n_{\text{layer}} \times n_{\text{kv}} \times d_{\text{head}} \times \text{seq} \times \text{batch} \times \text{bytes}" >}}
2 | Key와 Value.
n_{\text{layer}} | cache를 쌓는 layer 수. hybrid 모델은 일부 layer만 해당합니다.
n_{\text{kv}} | KV head 수 ([GQA](/foundations/multi-head-attention/)로 줄이는 부분).
\text{seq}\times\text{batch} | 길이와 동시 사용자 수에 정비례합니다.
{{< /eq >}}

Llama 3.1 8B의 숫자를 넣어 보겠습니다. layer 32개, KV head 8개, head 크기 128, 숫자 하나에 2 byte입니다. 2 × 32 × 8 × 128 × 2를 곱하면 단어 하나에 약 131 KB가 나옵니다. 글이 131,072 token이면 17.2 GB입니다. 모델 파일 자체가 16 GB쯤이니, 긴 글 하나의 기억이 모델보다 더 큽니다.

<div id="kv-calc"></div>

{{< widget name="kv-calculator" >}}

Llama 3.1 70B로 128K token짜리 대화 하나를 이어 가려면 KV cache만 43 GB가 듭니다. weight 141 GB는 모든 사용자가 같이 쓰지만 KV cache는 사용자마다 따로 필요합니다. 한 서버가 몇 명을 동시에 받을지는 결국 이 메모리가 정합니다.

## 줄이는 방법

KV cache의 크기는 위 공식의 항을 모두 곱한 값입니다. 그러니 항 하나만 반으로 줄여도 전체가 반이 됩니다. 무엇을 줄였는지 보면 최근 모델의 구조가 한눈에 정리됩니다.

| 줄이는 항 | 방법 | 모델 |
|---|---|---|
| KV head 수 | MQA, GQA | Llama 3.1, MiniMax-M3 |
| K, V의 차원 | MLA (latent 압축) | DeepSeek-V3, GLM-5.3, Kimi K3 |
| 앞의 "2" | K와 V를 하나로 공유 | DeepSeek-V4 |
| token 수 (버리기) | sliding window | Gemma 4, gpt-oss |
| token 수 (압축) | CSA 4배, HCA 128배 | DeepSeek-V4 |
| layer 수 | 일부 layer를 linear attention으로 | Qwen4 (40개 중 10개만), Kimi K3 (93개 중 24개만) |
| bytes | FP8, FP4로 저장 | DeepSeek-V4 등 |

DeepSeek-V4는 이 가운데 여러 개를 한꺼번에 썼습니다. 보고서에 따르면 GQA(KV head 8개, head_dim 128, BF16)를 쓰는 같은 크기의 모델과 비교해 약 2%까지 줄었습니다. Mistral 5 Nano는 40 layer 가운데 8개만 KV cache를 쌓고, 그 8개도 KV head를 하나만 둡니다.

계산기의 Gemma 4 값은 조심해서 봐야 합니다. model card는 global layer가 "unified Keys and Values"를 쓴다고 적었지만, 공개된 transformers 코드는 projection만 하나이고 cache에는 K와 V를 따로 저장합니다. 계산기는 하나만 저장한다고 가정한 가장 작은 값입니다.

## 같은 앞부분은 한 번만 계산한다

똑같은 system prompt로 시작하는 요청이 1만 개라면 앞부분의 K와 V도 똑같습니다. 한 번 계산해서 나눠 쓰는 방법을 prefix caching 또는 prompt caching이라고 합니다. 상용 API에서 cache된 입력이 더 싸고 빠른 이유입니다.

앞에서부터 한 글자도 달라지면 안 된다는 조건이 붙습니다. 중간에 token 하나가 바뀌면 그 뒤의 K와 V가 모두 달라집니다. 그래서 prompt를 짤 때는 바뀌지 않는 지시를 앞에 두고 날짜나 사용자 이름은 뒤에 둡니다.

Qwen4나 Mistral 5처럼 linear attention을 섞은 모델에서는 이 재사용이 까다롭습니다. KV cache는 단어마다 칸이 나뉘어 있어서 앞의 500칸만 잘라 쓰면 됩니다. [linear attention](/foundations/linear-attention/)은 읽은 내용을 단어별로 두지 않고 state라는 요약 하나에 계속 섞습니다. 물감을 섞은 뒤에 처음 색만 꺼낼 수 없듯이, 중간 지점으로 되감지 못합니다. 다시 쓰고 싶은 지점의 state를 통째로 저장해 둬야 합니다.

## 빨라진 시간이 비밀을 알려 준다

cache에 있는 prompt는 빨리 처리됩니다. 만약 다른 사람의 cache까지 같이 쓰는 서비스라면, 응답 시간만 재도 누군가 최근에 이 문장을 보냈다는 사실이 드러납니다. 시험 삼아 보낸 문장이 유난히 빨리 처리되면, 나보다 먼저 같은 문장을 보낸 사람이 있다는 뜻이기 때문입니다. 실제 상용 API에서 이 문제를 찾아낸 연구가 [Auditing Prompt Caching](/papers/prompt-cache-audit/)입니다. 막으려면 cache를 사용자나 조직 단위로 나눠야 합니다.

## 코드로 보기

KV cache의 본체는 두 줄입니다. 새 단어의 K와 V를 길이 방향으로 이어 붙입니다.

{{< codenote repo="huggingface/transformers" path="src/transformers/cache_utils.py" fn="DynamicLayer.update" line="129" branch="d21dedb0b9e270a24da1f0df4cc169510b54dd8d" >}}
KV cache의 본체는 `torch.cat` 두 줄입니다. 길이 축(`dim=-2`)으로 새 token을 이어 붙입니다.
{{< /codenote >}}

```python
self.keys = torch.cat([self.keys, key_states], dim=-2)
self.values = torch.cat([self.values, value_states], dim=-2)
```

cache를 써도 결과가 똑같은지 직접 확인해 보세요.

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

봐야 할 단어의 수부터 줄이는 구조는 [Efficient Attention](/foundations/efficient-attention/)에서 이어집니다.
