---
title: "Mistral Large 4 Technical Report"
title_ko: "Mistral Large 4, 학습 도중에 구조를 뜯어고친 모델"
nav: "Mistral Large 4"
date: 2026-12-27
kind: theory
group: model
field: "Attention · Architecture"
arxiv: ""
authors: "Mistral AI"
venue: "Technical Report (2026)"
year: 2026
status: done
difficulty: 4
targets: [attention, kv-cache]
keywords: ["model surgery", "sliding window attention", "YOCO", "LeRoPE", "DeepSeek Sparse Attention"]
contribution: "KV cache를 16배 줄인 구조로 학습을 시작했다가 agent 성능이 떨어지자, 학습 도중에 압축 장치를 걷어 냈습니다."
models: [mistral-large-4]
foundations: [kv-cache, mla, efficient-attention, context-window, positional-encoding]
concepts: [attention, kv-cache]
description: "Mistral Large 4 기술 보고서 3장을 따라 읽습니다. pretraining 점수는 멀쩡했는데 agent 성능이 나빴던 이유와, 학습 도중에 attention을 바꾼 과정을 정리했습니다."
terms: [kv-cache, attention, rope, sparse-attention, agent, pretraining]
tldr: "메모리를 16배 아낀 구조가 학습 초반 점수에서는 멀쩡했습니다. 그런데 코딩 agent로 키워 보니 문제가 드러났습니다. 학습을 멈추지 않고 고친 기록입니다."
links:
  - { name: "Model card", url: "https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B" }
  - { name: "기술 보고서 (PDF)", url: "https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/main/assets/technical_report.pdf" }
code:
  repo: "huggingface/transformers"
  license: "Apache-2.0"
  branch: "d21dedb0b9e270a24da1f0df4cc169510b54dd8d"
  files:
    - { path: "src/transformers/models/mistral_large4/modeling_mistral_large4.py", fn: "MistralLarge4TextAttention", line: 448, what: "KV를 직접 만드는 layer와 빌려 쓰는 layer가 갈라지는 부분." }
    - { path: "src/transformers/models/mistral_large4/modeling_mistral_large4.py", fn: "MistralLarge4TextSoftmaxScaling", line: 133, what: "글이 길어질수록 attention을 더 또렷하게 만드는 SSMax." }
  reimpl: false
tags: [architecture, mistral, sparse-attention, kv-cache]
---

실패한 설계를 이렇게 자세히 적은 기술 보고서는 드뭅니다. Mistral Large 4의 pretraining에는 GPU 3,840장으로 45일이 걸렸습니다. 연구진은 그 도중에 구조에 문제가 있다는 것을 알았습니다. 처음부터 다시 시작하는 대신 학습하던 모델의 attention을 바꿨습니다. 보고서는 이 일을 model surgery라고 부릅니다.

완성된 모델은 parameter가 약 1조 개이고 단어 하나에 52B를 씁니다. 이 글은 보고서 3장에 나온 이야기를 순서대로 따라갑니다.

## 메모리를 16배 아낀 첫 설계

LLM은 이미 읽은 단어의 계산 결과를 메모리에 쌓아 두고 다시 씁니다. 이것이 [KV cache](/foundations/kv-cache/)이고, 긴 글을 읽는 모델에게 가장 큰 짐입니다. 처음 설계에는 이 짐을 더는 장치가 세 개 들어 있었습니다.

| 장치 | 방법 |
|---|---|
| Sliding window (SWA) | layer 네 개 중 셋은 최근 512 token만 봅니다 |
| CLA | 전체를 보는 layer는 둘씩 짝지어 KV 하나를 나눠 씁니다 |
| YOCO | 모델 뒤쪽 절반은 앞쪽 절반이 만든 KV를 빌려 씁니다 |

셋을 합치면 KV cache가 16분의 1로 줄어듭니다. 160 GB가 들던 글이라면 10 GB로 읽습니다. 초기 실험에서는 지식 문제 점수도, 다음 단어를 맞히는 실력도 거의 그대로였습니다. 그래서 큰 모델에 넣었습니다.

## 점수는 멀쩡한데 일을 못한다

학습 중간에 모델을 꺼내 대화와 도구 사용을 가르쳐 보니 이상했습니다. 지식 문제는 예상대로 푸는데 SWE-bench와 BrowseComp 점수가 낮았습니다. SWE-bench는 진짜 GitHub 저장소의 버그를 고치는 시험이고, BrowseComp는 웹을 돌아다니며 답을 찾는 시험입니다. 둘 다 긴 기록을 오가며 여러 단계를 밟아야 합니다.

원인을 찾으려고 구조만 다른 모델들을 같은 양으로 학습시켰습니다. 전체를 보는 attention에서 SWA로 바꾸자 SWE-bench 점수가 떨어졌고, CLA까지 넣자 더 떨어졌습니다. 다음 단어를 맞히는 실력은 비슷했습니다. 보고서는 이 차이를 agentic penalty라고 부릅니다.

책을 다 읽은 두 사람이 상식 퀴즈에서는 똑같은 점수를 받을 수 있습니다. 그런데 40쪽에 나온 단서와 320쪽의 단서를 이어야 하는 문제를 내면, 늘 최근 두 쪽만 다시 볼 수 있던 사람이 막힙니다.

## 학습하던 모델을 고치기

{{< diagram caption="보고서 3장의 설명을 바탕으로 새로 그렸습니다. 막대 높이는 그 layer가 볼 수 있는 범위입니다." >}}<svg viewBox="0 0 720 210" role="img" aria-label="바꾸기 전과 후의 layer 범위">
<g style="fill:var(--primary);font-size:13px;font-weight:700"><text x="20" y="24">처음 설계</text><text x="380" y="24">바꾼 뒤</text></g>
<g style="fill:var(--c-mem);opacity:.55"><rect x="20" y="126" width="22" height="24" rx="3"/><rect x="47" y="126" width="22" height="24" rx="3"/><rect x="74" y="126" width="22" height="24" rx="3"/><rect x="128" y="126" width="22" height="24" rx="3"/><rect x="155" y="126" width="22" height="24" rx="3"/><rect x="182" y="126" width="22" height="24" rx="3"/><rect x="236" y="126" width="22" height="24" rx="3"/><rect x="263" y="126" width="22" height="24" rx="3"/><rect x="290" y="126" width="22" height="24" rx="3"/></g>
<g style="fill:var(--c-attn);opacity:.8"><rect x="101" y="44" width="22" height="106" rx="3"/><rect x="209" y="44" width="22" height="106" rx="3"/><rect x="317" y="44" width="22" height="106" rx="3"/><rect x="380" y="44" width="22" height="106" rx="3"/><rect x="407" y="44" width="22" height="106" rx="3"/><rect x="434" y="44" width="22" height="106" rx="3"/><rect x="461" y="44" width="22" height="106" rx="3"/><rect x="488" y="44" width="22" height="106" rx="3"/><rect x="515" y="44" width="22" height="106" rx="3"/><rect x="542" y="44" width="22" height="106" rx="3"/><rect x="569" y="44" width="22" height="106" rx="3"/><rect x="596" y="44" width="22" height="106" rx="3"/><rect x="623" y="44" width="22" height="106" rx="3"/><rect x="650" y="44" width="22" height="106" rx="3"/><rect x="677" y="44" width="22" height="106" rx="3"/></g>
<g style="fill:var(--secondary);font-size:12.5px"><rect x="20" y="172" width="12" height="12" rx="2" style="fill:var(--c-mem);opacity:.55"/><text x="38" y="183">최근 512 token만</text><rect x="170" y="172" width="12" height="12" rx="2" style="fill:var(--c-attn);opacity:.8"/><text x="188" y="183">전체 글</text></g></svg>{{< /diagram >}}

창문을 넓히는 일은 간단했습니다. 512 token까지만 보라는 제한을 풀면 됩니다. KV를 빌려 쓰던 layer는 까다로웠습니다. 한 번도 스스로 key와 value를 만들어 본 적이 없으니 그 부품 자체가 없습니다. 연구진은 스스로 KV를 만들던 앞쪽 layer의 부품을 복사해 넣고 학습을 이어 갔습니다.

옛날에 최근 512 token만 보던 layer에게 갑자기 긴 글을 주면 위치 감각이 맞지 않습니다. 여기에 두 가지를 더했습니다.

LeRoPE는 [RoPE](/foundations/positional-encoding/)의 회전 속도를 고정하지 않고 학습하게 합니다. RoPE는 단어의 위치를 회전 각도로 알려 주는 방법입니다. 실제로 학습이 끝난 값을 보니 전부 고르게 바뀌지 않고 특정 두 구간만 크게 움직였습니다.

SSMax는 글이 길어질수록 query에 큰 수를 곱합니다. 후보가 열 개일 때와 십만 개일 때를 비교하면, 후보가 많을수록 확률이 잘게 나뉘어 어디를 볼지 흐려집니다. 점수의 차이를 미리 벌려 두면 후보가 많아도 볼 곳이 또렷합니다.

```python
log_pos = (position_ids + 1).float().log()
scale = scale * log_pos + bias          # head마다 따로 배우는 scale과 bias
return query_states * scale
```

SWA와 CLA는 걷어 냈고 YOCO는 남겼습니다. 작은 실험에서는 YOCO를 빼도 됐지만, 남은 학습량이 짧은 큰 모델에서는 그대로 두는 편이 점수가 좋았습니다.

고친 layer가 정말 멀리 보는지도 쟀습니다. 바뀐 layer는 attention의 약 55%를 512 token보다 먼 곳에 씁니다. 원래부터 전체를 보던 layer는 67%입니다. 어릴 때 습관이 조금 남았지만 멀리 보는 법을 배운 것으로 풀이합니다.

## 늘어난 비용은 어떻게 했을까

이제 72 layer가 전부 긴 글을 봅니다. 그대로 두면 너무 느려서 DeepSeek Sparse Attention(DSA)을 붙였습니다. 작은 indexer가 단어마다 볼 곳 2,048개를 골라 줍니다.

indexer를 가르치는 순서가 재미있습니다. 먼저 큰 모델은 얼려 두고, 큰 모델이 실제로 보는 곳을 indexer가 흉내 내도록 151억 token을 학습시킵니다. 그다음 둘을 함께 1,980억 token 더 학습시킵니다. 신입에게 선배의 일을 지켜보게 한 다음 같이 일하게 하는 순서와 같습니다.

계산은 줄었지만 KV cache는 남습니다. 설정 파일로 크기를 구해 보겠습니다. 아홉 layer는 35번째 layer의 KV를 빌려 쓰므로 63 layer만 셉니다. 숫자 하나는 2 byte로 계산했습니다.

```python
layers = 72 - 9                    # KV를 직접 만드는 layer
latent = 512 + 64                  # MLA가 단어마다 저장하는 숫자
print(layers * latent * 2 * 1_048_576 / 1e9)    # 76.1 GB, 1M token
```

[MLA](/foundations/mla/) 덕분에 이 정도입니다. 그래도 바로 다음에 나온 [Mistral 5 Nano](/papers/mistral-5/)의 4.4 GB와는 차이가 큽니다. 원문을 보는 layer를 남기되 개수를 줄이고 그 사이를 메모하는 layer로 채운 이유가 여기 있어 보입니다(해석).

## 공식 코드에서 확인하기

{{< codenote repo="huggingface/transformers" path="src/transformers/models/mistral_large4/modeling_mistral_large4.py" fn="MistralLarge4TextAttention" line="448" branch="d21dedb0b9e270a24da1f0df4cc169510b54dd8d" >}}
YOCO가 남아 있는 흔적을 찾아보세요. 빌려 쓰는 layer는 `kv_a_proj_with_mqa`를 거치지 않고 저장된 값을 가져옵니다.
{{< /codenote >}}

```python
if self.is_kv_shared_layer:                                         # 39, 43, … 71번째
    k_pass, k_rot = shared_kv_states["rope" if self.use_rope else "nope"]
else:
    compressed_kv = self.kv_a_proj_with_mqa(hidden_states)          # 스스로 만든다
    kv_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
```

## 평가가 놓치는 것

이 보고서에서 보안 공부에 가져갈 교훈은 평가 방법입니다. 다음 단어를 맞히는 점수와 지식 점수만 봤다면 문제를 모르고 지나갔습니다. 진짜 일을 시켜 본 다음에야 드러났습니다.

안전 평가도 비슷합니다. 짧은 질문 하나에 거절하는지만 재면, 도구를 쓰고 긴 기록을 읽는 agent가 되었을 때 생기는 문제를 놓칩니다. 구조가 바뀌면 거절하는 습관도 그대로인지 다시 재야 합니다. 긴 문서 한가운데에 숨긴 지시를 따르는지, 앞쪽의 규칙을 끝까지 기억하는지처럼 실제 쓰임에 가까운 시험이 필요합니다. [RAG와 agent](/foundations/rag-agents/)에서 그런 공격을 자세히 다룹니다.
