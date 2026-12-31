---
title: "Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free"
title_ko: "Gated Attention, attention 끝에 단 작은 수도꼭지"
nav: "Gated Attention"
date: 2026-12-31T10:18:00+09:00
kind: theory
field: "Attention · Architecture"
arxiv: "2505.06708"
authors: "Zihan Qiu 외 (Qwen Team)"
venue: "NeurIPS 2025 Best Paper"
year: 2025
status: done
difficulty: 3
targets: [attention]
keywords: ["gated attention", "attention sink", "sigmoid gate", "training stability"]
contribution: "Attention 결과에 sigmoid gate를 곱하는 작은 변경이 성능, 학습 안정성, 긴 글 처리를 함께 개선한다는 것을 30가지가 넘는 변형을 비교해 보였습니다."
foundations: [attention, multi-head-attention, efficient-attention]
concepts: [attention, qkv]
description: "Attention은 볼 단어가 없어도 어딘가를 반드시 봐야 합니다. 출력에 gate를 달아 이 문제를 줄인 NeurIPS 2025 최우수 논문을 작은 숫자와 표로 읽습니다."
terms: [attention, softmax, attention-sink, qkv, yarn]
tldr: "Attention 결과에 0과 1 사이의 숫자를 곱해 필요 없는 정보를 잠급니다. 첫 단어에 몰리던 시선이 46.7%에서 4.8%로 줄고 긴 글에서도 덜 무너졌습니다."
links:
  - { name: "공식 코드", url: "https://github.com/qiuzh20/gated_attention" }
  - { name: "NeurIPS 2025 수상 발표", url: "https://blog.neurips.cc/2025/11/26/announcing-the-neurips-2025-best-paper-awards/" }
code:
  repo: "qiuzh20/gated_attention"
  license: "MIT"
  branch: "f4c2a5f6ffd6ec709e0c60072c95ed4f5ce5b5d2"
  files:
    - { path: "modeling_qwen3.py", fn: "Qwen3Attention.forward", line: 362, what: "attention 출력에 sigmoid를 곱하는 한 줄." }
  reimpl: false
tags: [attention, architecture]
---

"이 중에 하나는 꼭 고르세요"라는 설문에 마땅한 답이 없으면 우리는 아무거나 고릅니다. 대개는 맨 위 항목입니다. Attention도 비슷한 버릇이 있습니다.

[Attention](/foundations/attention/)은 앞 단어들에 점수를 매기고 softmax로 비율을 만듭니다. 비율의 합은 언제나 1입니다. 점수가 모두 -3으로 형편없어도 단어가 넷이면 0.25씩 나눠 줍니다. 볼 것이 없다는 뜻을 표현할 방법이 없습니다.

그래서 모델은 요령을 배웁니다. 볼 것이 없을 때는 글의 첫 단어를 쳐다봅니다. 첫 단어의 내용은 거의 비워 두고 남는 시선을 버리는 곳으로 씁니다. 이것이 attention sink입니다. 논문이 잰 모델에서는 layer 평균으로 시선의 46.7%가 첫 단어에 가 있었습니다.

## 출력에 gate를 곱하면

Qwen 팀은 attention 계산이 끝난 자리에 gate를 달았습니다. 수도꼭지처럼 0이면 잠기고 1이면 그대로 흐릅니다.

{{< eq tex="\mathbf{Y}' = \mathbf{Y} \odot \sigma(\mathbf{X}\mathbf{W}_\theta)" >}}
\mathbf{Y} | attention이 계산한 결과. head마다 따로 있습니다.
\mathbf{X} | 지금 단어의 vector. gate를 얼마나 열지는 이 단어를 보고 정합니다.
\mathbf{W}_\theta | 새로 배우는 행렬.
\sigma | sigmoid. 어떤 숫자든 0과 1 사이로 바꿉니다. -4를 넣으면 0.018이 나옵니다.
\odot | 같은 자리의 숫자끼리 곱하기.
{{< /eq >}}

이제 볼 것이 없으면 gate를 잠그면 됩니다. 첫 단어를 핑계로 삼을 필요가 없습니다.

{{< diagram caption="gate는 attention이 만든 결과를 마지막에 한 번 더 거릅니다." >}}
<svg viewBox="0 0 640 170" role="img" aria-label="attention 결과가 gate를 지나 다음 단계로 가는 그림">
<g font-size="14" fill="var(--primary)" text-anchor="middle">
<rect x="14" y="62" width="120" height="46" rx="8" fill="none" stroke="var(--border)" stroke-width="1.5"/><text x="74" y="90">지금 단어</text>
<rect x="200" y="22" width="150" height="46" rx="8" fill="none" stroke="var(--c-attn)" stroke-width="2"/><text x="275" y="50">attention</text>
<rect x="200" y="104" width="150" height="46" rx="8" fill="none" stroke="var(--c-defense)" stroke-width="2"/><text x="275" y="132">sigmoid gate</text>
<circle cx="430" cy="85" r="21" fill="none" stroke="var(--c-model)" stroke-width="2"/><text x="430" y="91" font-size="18">×</text>
<rect x="506" y="62" width="120" height="46" rx="8" fill="none" stroke="var(--border)" stroke-width="1.5"/><text x="566" y="90">다음 단계</text></g>
<g stroke="var(--secondary)" stroke-width="1.6" fill="none"><path d="M134 78 L198 48"/><path d="M134 92 L198 124"/><path d="M350 48 L412 76"/><path d="M350 126 L412 95"/><path d="M451 85 L504 85"/></g>
</svg>
{{< /diagram >}}

## 어디에 다는 것이 좋을까

수도꼭지를 달 곳은 여러 군데입니다. 연구팀은 query, key, value 뒤와 최종 출력 뒤에도 달아 보았습니다. 15B 크기 MoE 모델을 4,000억 token으로 학습한 결과입니다.

| gate 위치 | PPL (낮을수록 좋음) | MMLU | GSM8K |
|---|---|---|---|
| 없음 | 6.026 | 58.79 | 52.92 |
| query 뒤 | 5.981 | 58.74 | 53.97 |
| key 뒤 | 6.016 | 59.18 | 50.49 |
| value 뒤 | 5.820 | 59.17 | 53.97 |
| attention 출력 뒤 | 5.761 | 60.82 | 55.27 |
| 마지막 출력 뒤 | 6.017 | 59.41 | 50.87 |

PPL(perplexity)은 다음 단어를 맞힐 때 평균 몇 개의 후보 사이에서 헷갈리는지를 나타냅니다. MMLU는 여러 과목 객관식, GSM8K는 초등 수학 문장제 점수입니다. Attention 출력 바로 뒤가 셋 다 가장 좋습니다.

이 방식은 parameter가 2억 개쯤 늘어납니다. head마다 숫자 하나만 쓰는 가벼운 방식은 160만 개만 더하고도 PPL 5.792를 얻었습니다. 같은 표에서 expert를 네 개 더 넣은 모델은 parameter 4억 개를 더 쓰고 5.964였습니다. 크기를 키운 효과로는 설명되지 않습니다.

논문은 이유를 둘로 봅니다. Attention 끝에는 행렬 곱셈 두 개가 연달아 있는데, 사이에 아무것도 없으면 하나로 합쳐져 표현력이 줄어듭니다. Gate가 그 사이에 들어가 둘을 갈라놓습니다. 또 gate 값의 평균이 0.116으로 대부분 잠겨 있어 필요 없는 정보를 걸러 냅니다.

## 첫 단어를 보지 않게 되자 생긴 일

첫 단어로 가던 시선은 4.8%로 줄었습니다. 연구팀은 32K 길이까지 학습한 모델을 [YaRN](/foundations/positional-encoding/)으로 128K까지 늘려 보았습니다. RULER라는 긴 글 시험의 점수입니다.

| 글 길이 | 4K | 32K | 64K | 128K |
|---|---|---|---|---|
| 늘리기 전, gate 없음 | 88.89 | 79.50 | | |
| 늘린 뒤, gate 없음 | 82.90 | 37.94 | 37.51 | 31.65 |
| 늘린 뒤, gate 있음 | 88.13 | 72.88 | 66.60 | 58.82 |

늘리기 전에는 32K에서 두 모델이 거의 같았습니다. 늘리고 나서야 차이가 벌어집니다. 연구팀은 gate 없는 모델이 첫 단어에 시선을 버리는 방식에 의존하고 있어서 위치 계산이 바뀌면 크게 흔들린다고 추측합니다. 이론으로 증명하지는 못했다고 한계에 적었습니다.

학습도 안정됩니다. Loss가 갑자기 튀는 일이 거의 사라져서 learning rate를 더 높게 잡을 수 있습니다.

## 코드 한 줄

{{< codenote repo="qiuzh20/gated_attention" path="modeling_qwen3.py" fn="Qwen3Attention.forward" line="362" branch="f4c2a5f6ffd6ec709e0c60072c95ed4f5ce5b5d2" >}}
`gate_score`는 query를 만드는 행렬이 함께 만들어 냅니다. head마다 하나를 쓰는 설정과 숫자마다 하나를 쓰는 설정이 모두 이 줄을 지납니다.
{{< /codenote >}}

```python
attn_output = attn_output * torch.sigmoid(gate_score)
```

## 보안을 공부하는 사람에게

Attention sink는 모델이 배운 버릇이고, 버릇이 있는 곳은 공격자가 눈여겨봅니다. 첫 단어에 시선이 절반 가까이 몰리는 모델이라면 첫 자리에 무엇이 오는지에 따라 전체 행동이 달라질 여지가 있습니다. Gate가 있는 모델에서는 이 약점이 줄어드는 대신, 어떤 정보를 잠글지 정하는 새 스위치가 생깁니다. 안전 지시를 읽는 head의 gate가 특정 입력에서 닫히는지 재 보는 실험은 아직 이 논문에 없습니다.
