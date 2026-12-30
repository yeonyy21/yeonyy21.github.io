---
title: "Mistral 5 (NemoChonk) Preview Model Card & Serving Code"
title_ko: "Mistral 5 해부, 문자 72개에 적힌 설계도"
nav: "Mistral 5"
date: 2026-12-27
kind: theory
group: model
field: "Attention · Architecture"
arxiv: ""
authors: "Mistral AI, NVIDIA"
venue: "Hugging Face model card (2026-12)"
year: 2026
status: done
difficulty: 4
targets: [attention, kv-cache, moe-router, residual]
keywords: ["Gated DeltaProduct", "sparse MQA", "LatentMoE", "NoPE", "wide residual"]
contribution: "Gated DeltaProduct 32 layer와 sparse attention 8 layer를 섞고, expert를 4배 좁은 공간에 두었습니다. 위치 encoding은 없습니다."
models: [mistral-5-nano, mistral-5-flash]
foundations: [linear-attention, efficient-attention, moe, residual-norm, positional-encoding]
concepts: [attention, moe, kv-cache]
description: "Mistral 5 Nano의 설정 파일과 공식 vLLM 코드를 읽으며 Gated DeltaProduct, sparse attention, LatentMoE, wide residual을 하나씩 뜯어봅니다. parameter와 메모리도 직접 계산합니다."
terms: [gated-deltaproduct, linear-attention, sparse-attention, latent-moe, kv-cache, residual]
tldr: "95B 크기인데 단어 하나에 6.7B만 씁니다. 1M token을 읽어도 KV cache는 4.4 GB입니다. 설정 파일 속 문자 72개에서 출발해 그 이유를 따라갑니다."
links:
  - { name: "발표 글", url: "https://mistral.ai/news/mistral-5/" }
  - { name: "Nano model card", url: "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview" }
  - { name: "DeltaProduct 논문", url: "https://arxiv.org/abs/2502.10297" }
  - { name: "LatentMoE 논문", url: "https://arxiv.org/abs/2601.18089" }
code:
  repo: "mistral/Mistral5-NemoChonk-Preview"
  license: "Apache-2.0"
  branch: "16916ca8d880553d3fa46e40715654c1b6d2f2c3"
  files:
    - { path: "vllm/models/mistral/common/layer_pattern.py", fn: "parse_hybrid_layer_pattern", line: 19, what: "설계도 문자열을 block 목록으로 바꾸는 짧은 함수. 여기서 시작하면 편합니다." }
    - { path: "vllm/models/mistral/mistral_large5/nvidia/model.py", fn: "MistralLarge5DecoderLayer", line: 306, what: "block 하나의 전체 흐름." }
    - { path: "vllm/models/mistral/mistral_large5/nvidia/moe.py", fn: "MistralLatentMoE", line: 277, what: "단어를 줄여서 expert에게 보내고 다시 늘리는 부분." }
    - { path: "vllm/models/mistral/mistral_large5/nvidia/wide_residual.py", fn: "WideResidualConnection", line: 462, what: "세 갈래 residual을 읽고 쓰는 부분." }
  reimpl: false
tags: [architecture, mistral, linear-attention, sparse-attention, moe]
---

Mistral 5 Nano의 설정 파일을 열면 이상한 문자열이 하나 나옵니다.

```text
M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-
```

오타처럼 생겼지만 모델 전체의 설계도입니다. 문자 하나가 부품 하나이고, 왼쪽부터 순서대로 쌓으면 Mistral 5 Nano가 됩니다. 이 글은 네 가지 문자의 뜻을 하나씩 풀면서 모델을 조립해 봅니다.

Mistral 5는 2026년 12월 17일에 preview로 공개됐습니다. NemoChonk라는 코드명으로 NVIDIA와 함께 pretraining했고, Nano와 Flash 두 크기가 나왔습니다. 정식 기술 보고서가 아직 없어서 model card(모델의 크기와 쓰임을 적은 안내문)와 공식 서빙 코드를 읽고 썼습니다. 이유를 짐작한 부분은 해석이라고 적었습니다.

## 네 가지 문자

| 문자 | 부품 | 하는 일 |
|---|---|---|
| `M` | Gated DeltaProduct | 지금까지 읽은 내용을 크기가 정해진 메모에 적어 둡니다 |
| `*` | Sparse attention | 앞의 글에서 필요한 단어 2,048개를 골라 원문을 다시 봅니다 |
| `E` | MoE | expert 512개 중 10개를 골라 단어를 처리합니다 |
| `-` | Dense FFN | expert 없이 모든 단어를 같은 방식으로 처리합니다 |

LLM은 비슷한 층을 여러 번 쌓아 만듭니다. 층마다 하는 일은 크게 둘입니다. 앞에 나온 단어에서 필요한 정보를 가져오고, 가져온 정보를 단어마다 따로 소화합니다. `M`과 `*`가 앞의 일을, `E`와 `-`가 뒤의 일을 맡습니다.

`M`과 `*`는 단어끼리 정보를 주고받는 부품이라 mixer라고 부릅니다. `E`와 `-`는 바로 앞 mixer의 짝입니다. `ME`가 한 block, `M-`도 한 block입니다.

{{< diagram caption="Nano의 40 block. 위가 mixer이고 아래가 짝이 되는 FFN입니다. 설정 파일의 문자열을 그대로 그렸습니다." >}}<svg viewBox="0 0 720 176" role="img" aria-label="Mistral 5 Nano의 40 block 배치">
<g style="fill:var(--secondary);font-size:12.5px"><text x="20" y="26">1번째 block</text><text x="698" y="26" text-anchor="end">40번째 block</text></g>
<rect x="20" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="20" y="90" width="15" height="14" rx="3" style="fill:var(--c-mem);opacity:.6"/><rect x="37" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="37" y="90" width="15" height="14" rx="3" style="fill:var(--c-mem);opacity:.6"/><rect x="54" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="71" y="40" width="15" height="44" rx="3" style="fill:var(--c-attn);opacity:.95"/><rect x="71" y="90" width="15" height="26" rx="3" style="fill:var(--c-model);opacity:.6"/><rect x="88" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="88" y="90" width="15" height="26" rx="3" style="fill:var(--c-model);opacity:.6"/><rect x="105" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="105" y="90" width="15" height="26" rx="3" style="fill:var(--c-model);opacity:.6"/><rect x="122" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="139" y="40" width="15" height="44" rx="3" style="fill:var(--c-attn);opacity:.95"/><rect x="139" y="90" width="15" height="26" rx="3" style="fill:var(--c-model);opacity:.6"/><rect x="156" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="156" y="90" width="15" height="26" rx="3" style="fill:var(--c-model);opacity:.6"/><rect x="173" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="173" y="90" width="15" height="26" rx="3" style="fill:var(--c-model);opacity:.6"/><rect x="190" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="190" y="90" width="15" height="26" rx="3" style="fill:var(--c-model);opacity:.6"/><rect x="207" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="224" y="40" width="15" height="44" rx="3" style="fill:var(--c-attn);opacity:.95"/><rect x="224" y="90" width="15" height="26" rx="3" style="fill:var(--c-model);opacity:.6"/><rect x="241" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="241" y="90" width="15" height="26" rx="3" style="fill:var(--c-model);opacity:.6"/><rect x="258" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="258" y="90" width="15" height="26" rx="3" style="fill:var(--c-model);opacity:.6"/><rect x="275" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="275" y="90" width="15" height="26" rx="3" style="fill:var(--c-model);opacity:.6"/><rect x="292" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="309" y="40" width="15" height="44" rx="3" style="fill:var(--c-attn);opacity:.95"/><rect x="309" y="90" width="15" height="26" rx="3" style="fill:var(--c-model);opacity:.6"/><rect x="326" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="326" y="90" width="15" height="26" rx="3" style="fill:var(--c-model);opacity:.6"/><rect x="343" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="343" y="90" width="15" height="26" rx="3" style="fill:var(--c-model);opacity:.6"/><rect x="360" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="360" y="90" width="15" height="26" rx="3" style="fill:var(--c-model);opacity:.6"/><rect x="377" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="394" y="40" width="15" height="44" rx="3" style="fill:var(--c-attn);opacity:.95"/><rect x="394" y="90" width="15" height="26" rx="3" style="fill:var(--c-model);opacity:.6"/><rect x="411" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="411" y="90" width="15" height="26" rx="3" style="fill:var(--c-model);opacity:.6"/><rect x="428" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="428" y="90" width="15" height="26" rx="3" style="fill:var(--c-model);opacity:.6"/><rect x="445" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="445" y="90" width="15" height="26" rx="3" style="fill:var(--c-model);opacity:.6"/><rect x="462" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="479" y="40" width="15" height="44" rx="3" style="fill:var(--c-attn);opacity:.95"/><rect x="479" y="90" width="15" height="26" rx="3" style="fill:var(--c-model);opacity:.6"/><rect x="496" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="496" y="90" width="15" height="26" rx="3" style="fill:var(--c-model);opacity:.6"/><rect x="513" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="513" y="90" width="15" height="26" rx="3" style="fill:var(--c-model);opacity:.6"/><rect x="530" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="530" y="90" width="15" height="26" rx="3" style="fill:var(--c-model);opacity:.6"/><rect x="547" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="564" y="40" width="15" height="44" rx="3" style="fill:var(--c-attn);opacity:.95"/><rect x="564" y="90" width="15" height="26" rx="3" style="fill:var(--c-model);opacity:.6"/><rect x="581" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="581" y="90" width="15" height="26" rx="3" style="fill:var(--c-model);opacity:.6"/><rect x="598" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="598" y="90" width="15" height="26" rx="3" style="fill:var(--c-model);opacity:.6"/><rect x="615" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="632" y="40" width="15" height="44" rx="3" style="fill:var(--c-attn);opacity:.95"/><rect x="632" y="90" width="15" height="26" rx="3" style="fill:var(--c-model);opacity:.6"/><rect x="649" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="649" y="90" width="15" height="26" rx="3" style="fill:var(--c-model);opacity:.6"/><rect x="666" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="666" y="90" width="15" height="14" rx="3" style="fill:var(--c-mem);opacity:.6"/><rect x="683" y="40" width="15" height="44" rx="3" style="fill:var(--c-defense);opacity:.35"/><rect x="683" y="90" width="15" height="14" rx="3" style="fill:var(--c-mem);opacity:.6"/>
<g style="font-size:12.5px;fill:var(--secondary)"><rect x="20" y="146" width="13" height="13" rx="3" style="fill:var(--c-defense);opacity:.35"/><text x="39" y="157">Gated DeltaProduct 32</text><rect x="200" y="146" width="13" height="13" rx="3" style="fill:var(--c-attn);opacity:.95"/><text x="219" y="157">Sparse attention 8</text><rect x="360" y="146" width="13" height="13" rx="3" style="fill:var(--c-model);opacity:.6"/><text x="379" y="157">MoE 28</text><rect x="460" y="146" width="13" height="13" rx="3" style="fill:var(--c-mem);opacity:.6"/><text x="479" y="157">Dense FFN 4</text></g></svg>{{< /diagram >}}

그림을 보면 아래가 빈 block이 8개 있습니다. sparse attention 바로 앞의 `M`은 뒤에 `E`가 아니라 `*`가 와서 FFN 없이 끝납니다. 메모에 적자마자 원문을 찾아보고, 그다음에 한꺼번에 소화하는 순서입니다.

## M, 한 단어를 읽고 메모를 세 번 고치기

[Linear attention](/foundations/linear-attention/)은 지나간 단어를 전부 쌓아 두는 대신 크기가 정해진 행렬에 요약해 적습니다. Qwen4가 쓰는 Gated DeltaNet은 단어를 하나 읽을 때마다 메모의 한 항목을 고칩니다.

그런데 단어 하나에 고칠 내용이 여럿일 때가 있습니다. "지훈이가 민지에게 열쇠를 넘겼다"를 읽으면 지훈이는 열쇠가 없고 민지는 있다고 두 항목을 바꿔야 합니다. Gated DeltaProduct는 단어마다 서로 다른 key를 세 개 만들어 차례로 세 번 고칩니다.

{{< eq tex="\mathbf{S}_{t,0} = \alpha_t\,\mathbf{S}_{t-1}, \qquad \mathbf{S}_{t,j} = \mathbf{S}_{t,j-1} + \beta_{t,j}\,\boldsymbol{k}_{t,j}\big(\boldsymbol{v}_{t,j} - \mathbf{S}_{t,j-1}^\top\boldsymbol{k}_{t,j}\big)^\top, \qquad \boldsymbol{o}_t = \mathbf{S}_{t,3}^\top\boldsymbol{q}_t" caption="Gated DeltaProduct (j = 1, 2, 3). 공식 코드의 계산 순서를 식으로 옮겼습니다." >}}
\mathbf{S}_t | 메모에 해당하는 행렬(state). Nano는 layer마다 24개를 두고, 하나의 크기는 64 × 128입니다.
\alpha_t | 잊는 비율. 단어마다 한 번, 첫 번째 고치기 전에만 곱합니다.
\beta_{t,j} | 얼마나 세게 고칠지 정하는 0과 1 사이의 값. 고칠 때마다 따로 정합니다.
\boldsymbol{q}_t | 세 번 다 고친 다음 메모를 읽을 때 쓰는 query.
{{< /eq >}}

첨자가 많지만 순서는 단순합니다. 먼저 메모 전체를 α만큼 흐리게 합니다. 그다음 key가 가리키는 칸에서 지금 적힌 값을 읽고, 새 값과의 차이를 β만큼 적습니다. 이 일을 key를 바꿔 세 번 되풀이합니다. 마지막으로 query로 메모를 읽습니다.

숫자가 하나씩 든 작은 메모로 직접 돌려 보겠습니다. 지훈이의 칸과 민지의 칸이 있고 1은 열쇠가 있다는 뜻입니다.

```python
import numpy as np

S = np.array([1.0, 0.0])                      # 지훈 1, 민지 0
ji, min_ = np.array([1.0, 0.0]), np.array([0.0, 1.0])

def fix(S, key, value, beta=1.0):
    return S + beta * key * (value - S @ key)

print(fix(S, ji, 0.0))                        # [0. 0.]  한 번만 고치면 열쇠가 사라집니다
print(fix(fix(S, ji, 0.0), min_, 1.0))        # [0. 1.]  두 번 고치면 민지에게 갑니다
```

바탕이 된 [DeltaProduct](https://arxiv.org/abs/2502.10297) 논문은 고치는 횟수를 늘릴수록 더 복잡한 상태 변화를 따라간다는 것을 보였습니다. 다만 상태 변화를 따라간 실험의 주인공은 β를 0부터 2까지 넓혀 메모를 거울처럼 뒤집게 만든 버전입니다. 공개된 Mistral 5 코드는 sigmoid를 써서 β가 1을 넘지 않습니다. 논문의 결과를 Mistral 5의 능력으로 그대로 옮겨 읽으면 안 됩니다.

## *, 2,048개만 골라 원문 보기

메모는 요약이라서 3만 단어 앞에 나온 비밀번호를 한 글자도 틀리지 않고 떠올리기는 어렵습니다. 그래서 다섯 block에 한 번꼴로 원문을 보는 layer를 끼웠습니다. Nano에는 8개가 있습니다.

1M token을 전부 보면 너무 비쌉니다. indexer라는 작은 부품이 먼저 앞의 단어마다 점수를 매기고, 점수가 높은 2,048개만 골라 진짜 attention에 넘깁니다. 1M token을 읽었다면 전체의 0.2%입니다. [DeepSeek이 공개한 방식](/foundations/efficient-attention/)과 같은 계열입니다.

KV cache도 많이 줄였습니다. query head는 16개인데 key와 value는 한 벌만 두고 모든 head가 같이 씁니다. MQA(multi-query attention)라고 부르는 방법입니다. 여기에 숫자 하나를 1 byte로 저장해서, 단어 하나가 layer마다 528 byte를 차지합니다.

| | 계산 | 1M token에서 |
|---|---|---|
| KV cache (sparse attention 8 layer) | 528 byte × 8 × 1,048,576 | 4.43 GB |
| 메모 (Gated DeltaProduct 32 layer) | 24 × 64 × 128 × 4 byte × 32 | 0.025 GB |

원문을 담은 KV cache는 글이 길어질수록 커지지만 메모는 25 MB에서 멈춥니다. indexer가 쓰는 작은 key와 convolution의 상태는 뺀 값입니다.

## E, 단어를 줄여서 보내기

보통의 [MoE](/foundations/moe/)는 작은 신경망(expert)을 여러 개 두고 단어마다 몇 개만 골라 계산합니다. 단어는 그대로 expert에게 보냅니다. Nano의 단어는 숫자 3,072개로 되어 있어서, expert를 512개나 두면 expert가 받는 입구만으로도 모델이 거대해집니다.

LatentMoE는 단어를 먼저 768개로 줄여서 보내고, expert의 답을 합친 다음 3,072개로 되돌립니다. 부서마다 두꺼운 서류 대신 한 장짜리 요약을 돌리는 것과 비슷합니다.

{{< diagram caption="LatentMoE의 흐름. expert는 좁은 공간에서만 일하고, 누구에게 보낼지는 원래 크기의 단어를 보고 정합니다." >}}<svg viewBox="0 0 720 190" role="img" aria-label="LatentMoE의 흐름">
<g style="font-size:13px;font-weight:600;text-anchor:middle;fill:var(--primary)"><rect x="16" y="52" width="108" height="80" rx="8" style="fill:var(--c-model);opacity:.22"/><text x="70" y="88">단어</text><text x="70" y="108">3,072</text>
<path d="M150 52 L210 76 L210 108 L150 132 Z" style="fill:var(--c-paper);opacity:.35"/><text x="180" y="97">줄이기</text>
<rect x="236" y="76" width="64" height="32" rx="6" style="fill:var(--c-model);opacity:.22"/><text x="268" y="97">768</text>
<rect x="326" y="30" width="150" height="124" rx="8" style="fill:var(--c-attn);opacity:.2"/><text x="401" y="82">expert 512개 중</text><text x="401" y="102">10개</text>
<path d="M502 76 L562 52 L562 132 L502 108 Z" style="fill:var(--c-paper);opacity:.35"/><text x="532" y="97">늘리기</text>
<rect x="588" y="52" width="116" height="80" rx="8" style="fill:var(--c-model);opacity:.22"/><text x="646" y="88">결과</text><text x="646" y="108">3,072</text></g>
<g style="stroke:var(--secondary);stroke-width:1.6;fill:none"><path d="M126 92H148M212 92H234M302 92H324M478 92H500M564 92H586"/><path d="M70 134V172H401V156" stroke-dasharray="4 4"/></g><text x="240" y="166" text-anchor="middle" style="fill:var(--secondary);font-size:12px">router는 원래 단어를 보고 expert를 고름</text></svg>{{< /diagram >}}

expert 하나의 크기는 768 × 4,096 × 2 = 약 629만 개입니다. 단어를 줄이지 않았다면 네 배인 2,517만 개가 됩니다. 512개씩 28 block이면 차이가 270B로 벌어집니다.

| 부품 | 크기 | 단어 하나에 쓰는 양 |
|---|---|---|
| Expert 512개 × 28 | 90.2B | 1.76B |
| Gated DeltaProduct 32 | 1.96B | 1.96B |
| Embedding과 출력층 | 1.61B | 1.61B |
| 나머지 | 1.40B | 1.40B |
| 합계 | 95.2B | 6.7B |

가운데 칸은 저장해 두는 숫자의 개수이고, 오른쪽 칸은 단어 하나를 처리할 때 실제로 계산에 쓰는 개수입니다. B는 10억입니다. expert는 90.2B를 저장해 두고도 512개 중 10개만 움직여서 1.76B만 씁니다.

[LatentMoE](https://arxiv.org/abs/2601.18089) 논문은 단어를 4분의 1까지 줄여도 품질이 유지된다고 보고했습니다. Nano의 비율이 딱 4배, Flash는 3.67배입니다.

코드를 보면 작은 특징이 하나 더 있습니다. router와 expert는 mixer가 일하기 전의 단어를 읽고, 모든 단어가 거치는 shared expert는 mixer가 끝난 뒤의 단어를 읽습니다. 그래서 mixer와 expert를 동시에 돌릴 수 있습니다. 공식 서빙 코드도 실제로 둘을 겹쳐 실행합니다.

## 문자열에 없는 두 가지

### 위치 정보가 없다

Mistral 5에는 [RoPE](/foundations/positional-encoding/)가 없습니다. 위치를 알려 주는 다른 장치도 없습니다. Gated DeltaProduct가 글을 앞에서부터 차례로 읽으며 메모를 고치므로, 순서는 메모에 자연히 남습니다. 뒤에 오는 sparse attention은 이미 순서가 섞여 들어간 단어를 봅니다(해석). RoPE가 없으니 학습 때보다 긴 글을 넣으려고 [YaRN](/foundations/context-window/)으로 주파수를 늘리는 일도 필요 없습니다.

### 세 갈래로 흐르는 residual

layer가 계산한 결과는 원래 값에 더해져 다음 층으로 넘어갑니다. 이 통로를 residual이라고 하고, 보통은 한 갈래입니다. Mistral 5는 세 갈래입니다. 갈래마다 얼마나 읽을지, 얼마나 쓸지, 옛 내용을 얼마나 남길지 정하는 숫자가 따로 있습니다. 남기는 비율은 0.9 아래로 내려가지 않게 막아 두었습니다. 갈래끼리 섞는 행렬은 없습니다. 이 점은 [Qwen4](/papers/qwen4/)의 네 갈래 residual과 같습니다.

```python
write = 2 * torch.sigmoid(self.write_logit.float())
retention = 1 - self.max_forget * torch.sigmoid(-self.retention_logit.float())   # max_forget = 0.1
# 새 값 = 갈래 × retention + 이번 layer의 결과 × write
```

## Nano와 Flash

| | Nano | Flash |
|---|---|---|
| 전체 / 활성 parameter | 95.2B / 6.7B | 422B / 24.1B |
| Block | 40 (`M` 32, `*` 8) | 52 (`M` 40, `*` 12) |
| 단어의 크기 | 3,072 | 5,632 |
| Expert에게 보내는 크기 | 768 | 1,536 |
| Expert | 512개 중 10개 | 512개 중 10개 |
| 1M token의 KV cache | 4.43 GB | 6.64 GB |

두 모델 모두 글과 이미지를 읽고 context는 1M token입니다. 추론을 얼마나 길게 할지 low, high, max 중에서 고릅니다. 라이선스는 수정된 MIT입니다. 대부분은 자유롭게 쓰지만 모델을 API로 파는 사업자와 연 매출 10억 달러가 넘는 조직은 따로 계약해야 합니다.

## 직접 세어 보기

설정 파일의 숫자만으로 위의 표가 나오는지 확인하는 코드입니다. GPU 없이 바로 돌아갑니다.

```python
pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
count = {c: pattern.count(c) for c in "M*E-"}
print(len(pattern), count)                             # 72 {'M': 32, '*': 8, 'E': 28, '-': 4}

expert = 768 * 4096 * 2
print(expert * 512 * count["E"] / 1e9)                 # 90.19  전체 expert (B)
print(expert * 10 * count["E"] / 1e9)                  # 1.76   단어 하나가 쓰는 expert (B)

n = 1_048_576
print(528 * count["*"] * n / 1e9)                      # 4.43   KV cache (GB)
print(24 * 64 * 128 * 4 * count["M"] / 1e6)            # 25.17  메모 (MB)
```

## 공식 코드 읽는 순서

{{< codenote repo="mistral/Mistral5-NemoChonk-Preview" path="vllm/models/mistral/common/layer_pattern.py" fn="parse_hybrid_layer_pattern" line="19" branch="16916ca8d880553d3fa46e40715654c1b6d2f2c3" >}}
앞에서 본 문자열을 읽는 함수입니다. 30줄이 안 되고 GPU 지식도 필요 없습니다. mixer를 만나면 새 block을 열고, FFN을 만나면 방금 연 block에 붙입니다.
{{< /codenote >}}

```python
for index, symbol in enumerate(pattern):
    if symbol in _HYBRID_MIXER_SYMBOLS:                        # M 또는 *
        mixers.append(_HYBRID_MIXER_SYMBOLS[symbol])
        ffns.append("none")
    elif symbol in _HYBRID_FFN_SYMBOLS and ffns and ffns[-1] == "none":
        ffns[-1] = _HYBRID_FFN_SYMBOLS[symbol]                 # - 또는 E
```

그다음은 같은 저장소의 `model.py`에서 block 하나가 어떤 순서로 움직이는지 봅니다. `gdp.py`는 GPU용 최적화가 많아 처음 읽기에는 어렵습니다. 원리는 [Gated DeltaNet 논문 노트](/papers/gated-deltanet/)의 짧은 loop로 먼저 익히는 편이 빠릅니다.

## 보안에서 살펴볼 곳

model card는 악성 사이버 요청을 97.7%에서 100%까지 거절했다고 적었습니다. 예비 평가 결과이고 외부 모의 공격은 아직 진행 중입니다. 아래 세 가지는 구조를 보고 세운 가설이며 확인된 취약점이 아닙니다.

원문을 보는 길이 indexer 하나로 좁아졌습니다. 긴 글에서 indexer가 고르지 않은 단어는 메모에 남은 요약으로만 전해집니다. 공격자가 점수를 많이 받는 글로 context를 채우면 system prompt의 규칙이 2,048개 밖으로 밀려나는지 시험해 볼 만합니다.

메모의 크기가 정해져 있어서 새 내용이 옛 내용을 밀어냅니다. 앞에 적은 안전 지시가 10만 token 뒤에도 같은 힘을 갖는지 길이를 바꿔 가며 재면 됩니다. [many-shot jailbreaking](/papers/many-shot-jailbreaking/)을 이 구조에서 다시 해 보는 실험이기도 합니다.

expert를 고르는 일은 여전히 단어의 내용에 달려 있습니다. 같은 묶음의 요청이 서로 영향을 주는지는 서빙 프로그램이 정합니다. [MoE에서 prompt를 훔친 공격](/papers/moe-prompt-stealing/)이 어떤 조건에서 통했는지 읽고 비교해 보세요.

Mistral이 바로 전에 내놓은 Large 4는 정반대의 고민을 했습니다. 메모리를 아끼려고 넣은 장치를 학습 도중에 다시 뜯어냈습니다. [Mistral Large 4 이야기](/papers/mistral-large-4/)로 이어집니다.
