---
title: "Qwen2.5 to Qwen4, Read Through config.json"
title_ko: "Qwen은 어떻게 바뀌어 왔나, 설정 파일 일곱 장 비교"
nav: "Qwen의 변화"
date: 2026-12-27
kind: theory
group: model
field: "Attention · Architecture"
arxiv: "2505.09388"
authors: "Qwen Team"
venue: "arXiv 2025, Hugging Face model cards (2024~2026)"
year: 2026
status: done
difficulty: 2
targets: [attention, kv-cache, moe-router]
keywords: ["config.json", "GQA", "QK-Norm", "hybrid attention", "on-policy distillation"]
contribution: "Qwen2.5부터 Qwen4까지 설정 파일 일곱 장을 나란히 놓고 구조가 바뀐 순서를 읽습니다."
models: [qwen4-35b-a3b]
foundations: [multi-head-attention, moe, linear-attention, residual-norm, kv-cache]
concepts: [attention, moe, kv-cache]
description: "Qwen2.5-7B부터 Qwen4-35B-A3B까지 공개된 config.json 일곱 장을 비교합니다. attention, MoE, hybrid 구조가 언제 왜 들어왔는지 숫자로 확인합니다."
terms: [layer, gqa, moe, linear-attention, qk-norm, distillation]
tldr: "Qwen은 2년 사이에 세 번 크게 바뀌었습니다. expert를 나누고, 넷 중 세 layer에서 원문 보기를 그만두고, 계산하지 않는 사전을 붙였습니다. 설정 파일만 읽어도 이 흐름이 보입니다."
links:
  - { name: "Qwen3 기술 보고서", url: "https://arxiv.org/abs/2505.09388" }
  - { name: "Qwen Hugging Face", url: "https://huggingface.co/Qwen" }
code:
  repo: "huggingface/transformers"
  license: "Apache-2.0"
  branch: "d21dedb0b9e270a24da1f0df4cc169510b54dd8d"
  files:
    - { path: "src/transformers/models/qwen4_moe/modeling_qwen4_moe.py", fn: "Qwen4MoeTextDecoderLayer", line: 1542, what: "가장 최근 모델의 layer. 예전 모델과 나란히 열어 비교해 보세요." }
  reimpl: false
tags: [architecture, qwen, moe, linear-attention]
---

새 모델이 나올 때마다 긴 글을 다 읽기는 힘듭니다. 다행히 weight를 공개한 모델에는 `config.json`이라는 짧은 파일이 꼭 붙어 있습니다. layer가 몇 개인지, head가 몇 개인지, expert를 쓰는지가 전부 적혀 있습니다.

Qwen2.5부터 Qwen4까지 일곱 장을 나란히 놓았습니다. 숫자가 바뀐 곳만 따라가면 지난 2년 동안 모델 구조가 어디로 움직였는지 보입니다.

## 한 장으로 보기

| 모델 | Layer | 원문을 보는 layer | KV head × 크기 | Expert |
|---|---|---|---|---|
| Qwen2.5-7B | 28 | 28 | 4 × 128 | 없음 |
| Qwen3-8B | 36 | 36 | 8 × 128 | 없음 |
| Qwen3-30B-A3B | 48 | 48 | 4 × 128 | 128개 중 8개 |
| Qwen3-Next-80B-A3B | 48 | 12 | 2 × 256 | 512개 중 10개 |
| Qwen3.8-27B | 64 | 16 | 4 × 256 | 없음 |
| Qwen3.8-Flash-Next | 48 | 12 | 2 × 256 | 512개 중 10개 |
| Qwen4-35B-A3B | 40 | 10 | 2 × 256 | 256개 중 8개 |

표를 읽는 법은 이렇습니다. Layer는 층의 수이고, 그중 앞의 글을 원문 그대로 다시 보는 층이 셋째 칸입니다. 이 숫자가 작을수록 긴 글을 읽을 때 메모리를 덜 씁니다. KV head는 그 층이 단어마다 저장하는 숫자 묶음의 수입니다. Expert는 단어마다 일부만 골라 쓰는 작은 신경망입니다.

이름 끝의 A3B는 단어 하나를 처리할 때 parameter 30억 개만 쓴다는 표시입니다. 80B 모델도 A3B라면 한 번에 움직이는 양은 30B-A3B와 비슷합니다.

## Qwen3, 학습이 흔들리지 않게

Qwen2.5와 Qwen3-8B는 언뜻 비슷합니다. 둘 다 [GQA](/foundations/multi-head-attention/)를 쓰고 모든 layer가 앞의 글을 전부 봅니다. 차이는 attention 안쪽에 있습니다. Qwen3 기술 보고서는 query와 key를 만들 때 더하던 bias(곱셈 뒤에 더해 주는 숫자)를 없애고 QK-Norm을 넣었다고 적었습니다.

QK-Norm은 query와 key를 곱하기 전에 크기를 일정하게 맞춥니다. 두 숫자 묶음이 너무 커지면 점수 하나가 튀어 올라 모델이 한 단어만 보게 됩니다. 미리 크기를 맞춰 두면 큰 모델도 안정적으로 학습됩니다.

{{< eq tex="\mathrm{score} = \frac{\mathrm{Norm}(\boldsymbol{q})\cdot \mathrm{Norm}(\boldsymbol{k})}{\sqrt{d}}" caption="QK-Norm. 곱하기 전에 q와 k의 크기를 먼저 맞춥니다." >}}
\mathrm{Norm} | 숫자 묶음의 크기를 일정하게 맞추는 RMSNorm.
d | head 하나의 크기.
{{< /eq >}}

같은 때 나온 Qwen3-30B-A3B는 [MoE](/foundations/moe/)로 갈아탔습니다. layer마다 expert를 128개 두고 8개만 씁니다. 크기는 네 배 가까이 커졌지만 답하는 속도는 작은 모델에 가깝습니다.

## Qwen3-Next, 넷 중 셋은 메모만 한다

가장 큰 변화는 표의 네 번째 줄입니다. 48 layer 가운데 12개만 원문을 봅니다. 나머지 36개는 Gated DeltaNet으로 바뀌었습니다. 읽은 내용을 전부 쌓아 두지 않고 크기가 정해진 메모에 고쳐 적는 [linear attention](/foundations/linear-attention/)입니다.

설정 파일에는 `full_attention_interval: 4`라고 적혀 있습니다. 네 번째 layer마다 원문을 본다는 뜻입니다. 이 한 줄이 그 뒤에 나온 Qwen 모델 전부에 남아 있습니다.

{{< diagram caption="config.json의 layer 수, KV head 수, head 크기로 계산했습니다. 숫자 하나를 2 byte로 저장한다고 두었고 메모의 크기는 뺐습니다." >}}<svg viewBox="0 0 720 276" role="img" aria-label="Qwen 모델별 KV cache">
<text x="188" y="26" style="fill:var(--secondary);font-size:12.5px">10만 token을 읽었을 때의 KV cache</text><text x="176" y="59" text-anchor="end" style="fill:var(--primary);font-size:12.5px">Qwen2.5-7B</text><rect x="188" y="44" width="148" height="20" rx="3" style="fill:var(--c-attn);opacity:.75"/><text x="344" y="59" style="fill:var(--primary);font-size:12.5px">5.7 GB</text><text x="176" y="89" text-anchor="end" style="fill:var(--primary);font-size:12.5px">Qwen3-8B</text><rect x="188" y="74" width="380" height="20" rx="3" style="fill:var(--c-attn);opacity:.75"/><text x="576" y="89" style="fill:var(--primary);font-size:12.5px">14.7 GB</text><text x="176" y="119" text-anchor="end" style="fill:var(--primary);font-size:12.5px">Qwen3-30B-A3B</text><rect x="188" y="104" width="253" height="20" rx="3" style="fill:var(--c-attn);opacity:.75"/><text x="449" y="119" style="fill:var(--primary);font-size:12.5px">9.8 GB</text><text x="176" y="149" text-anchor="end" style="fill:var(--primary);font-size:12.5px">Qwen3-Next-80B-A3B</text><rect x="188" y="134" width="63" height="20" rx="3" style="fill:var(--c-defense);opacity:.75"/><text x="259" y="149" style="fill:var(--primary);font-size:12.5px">2.5 GB</text><text x="176" y="179" text-anchor="end" style="fill:var(--primary);font-size:12.5px">Qwen3.8-27B</text><rect x="188" y="164" width="169" height="20" rx="3" style="fill:var(--c-defense);opacity:.75"/><text x="365" y="179" style="fill:var(--primary);font-size:12.5px">6.6 GB</text><text x="176" y="209" text-anchor="end" style="fill:var(--primary);font-size:12.5px">Qwen3.8-Flash-Next</text><rect x="188" y="194" width="63" height="20" rx="3" style="fill:var(--c-defense);opacity:.75"/><text x="259" y="209" style="fill:var(--primary);font-size:12.5px">2.5 GB</text><text x="176" y="239" text-anchor="end" style="fill:var(--primary);font-size:12.5px">Qwen4-35B-A3B</text><rect x="188" y="224" width="53" height="20" rx="3" style="fill:var(--c-defense);opacity:.75"/><text x="249" y="239" style="fill:var(--primary);font-size:12.5px">2.0 GB</text><rect x="500" y="200" width="12" height="12" rx="2" style="fill:var(--c-attn);opacity:.75"/><text x="518" y="211" style="fill:var(--secondary);font-size:12.5px">모든 layer가 원문을 봄</text><rect x="500" y="224" width="12" height="12" rx="2" style="fill:var(--c-defense);opacity:.75"/><text x="518" y="235" style="fill:var(--secondary);font-size:12.5px">넷 중 하나만 원문을 봄</text></svg>{{< /diagram >}}

그래프에서 색이 바뀌는 곳이 Qwen3-Next입니다. 80B인데도 KV cache는 7B였던 Qwen2.5의 절반이 안 됩니다. 긴 글을 여러 사람에게 동시에 읽어 주려면 이 차이가 곧 비용입니다.

expert도 512개로 늘고 하나하나는 작아졌습니다. 작은 전문가를 많이 두면 필요한 지식을 더 잘게 골라 쓸 수 있습니다.

## Qwen3.8, 같은 설계를 두 갈래로

Qwen3.8-27B에는 expert가 없습니다. 그런데도 넷 중 셋은 메모, 하나는 원문이라는 배치는 그대로입니다. hybrid attention이 MoE와 상관없이 쓸 만한 구조라는 뜻으로 읽힙니다(해석).

같은 시기의 Flash-Next는 설정 파일에 낯선 이름이 많습니다. `ngram_size`, `indexer_budget`, `hc_count` 같은 항목입니다. 모델 종류도 `qwen4_exp_text`로 적혀 있습니다. 석 달 남짓 뒤에 나온 Qwen4의 부품을 먼저 시험한 모델로 보입니다(해석).

## Qwen4, 고르고 찾아보고 외워 둔다

Qwen4-35B-A3B는 원문을 보는 layer마저 전부 보지 않습니다. 필요한 2,048 token만 골라 봅니다. 자주 나오는 단어 묶음은 거대한 사전에서 바로 꺼냅니다. context는 1M token까지 늘었습니다. 자세한 구조와 계산은 [Qwen4 해부](/papers/qwen4/)에 따로 적었습니다.

## 작은 모델은 큰 모델에게 배운다

구조 말고 학습 방법에서도 배울 점이 있습니다. Qwen3의 작은 모델들은 혼자 문제를 풀며 크지 않았습니다. 큰 모델의 답을 보고 배우는 distillation을 썼습니다. 먼저 큰 모델이 쓴 답을 따라 쓰고, 그다음 작은 모델이 직접 쓴 답을 큰 모델이 단어마다 고쳐 줍니다. 모범 답안을 베껴 쓰는 단계와 내가 쓴 글에 첨삭을 받는 단계입니다. 두 번째 단계를 on-policy distillation이라고 부릅니다.

보고서의 표 21이 효과를 보여 줍니다. 같은 지점까지 배운 8B 모델을 두 가지 방법으로 더 가르쳤습니다. AIME'24와 MATH500은 수학 문제의 정답률입니다.

| 방법 | AIME'24 | MATH500 | GPU 시간 |
|---|---|---|---|
| 강화학습 | 67.6 | 94.8 | 17,920 |
| On-policy distillation | 74.4 | 97.0 | 1,800 |

점수는 더 높은데 GPU 시간은 10분의 1입니다. 다만 잘하는 선생 모델이 이미 있어야 쓸 수 있는 방법입니다.

## 직접 계산해 보기

모델 이름만 바꿔 가며 써 볼 수 있는 짧은 코드입니다. `config.json`은 몇 KB라서 weight를 받지 않아도 됩니다.

```python
def kv_gb(full_layers, kv_heads, head_dim, tokens=100_000):
    return 2 * full_layers * kv_heads * head_dim * 2 * tokens / 1e9   # K와 V, 2 byte

print(round(kv_gb(28, 4, 128), 1))    # 5.7   Qwen2.5-7B
print(round(kv_gb(36, 8, 128), 1))    # 14.7  Qwen3-8B
print(round(kv_gb(12, 2, 256), 1))    # 2.5   Qwen3-Next-80B-A3B
print(round(kv_gb(10, 2, 256), 1))    # 2.0   Qwen4-35B-A3B
```

## 구조가 바뀌면 공격도 다시 해 본다

예전 모델에서 통하던 공격이 새 구조에서도 통한다는 보장은 없습니다. [거절 방향 하나를 지우는 공격](/papers/refusal-direction/)은 residual이 한 줄기인 모델에서 확인됐습니다. Qwen4의 residual은 네 갈래입니다. 방향을 갈래마다 따로 찾아야 하는지, 한 갈래만 건드려도 되는지는 직접 재 봐야 압니다.

반대로 새 부품이 새 약점이 되기도 합니다. distillation은 선생 모델의 버릇까지 물려받습니다. 선생이 특정 단어에 이상하게 반응하도록 오염되었다면 학생에게도 옮겨 갈 수 있습니다. 공개 모델을 가져다 쓸 때 어떤 모델에게 배웠는지 확인해야 하는 이유입니다. 학습 데이터를 오염시키는 공격은 [학습 과정](/foundations/training-pipeline/)에서 단계별로 다룹니다.
