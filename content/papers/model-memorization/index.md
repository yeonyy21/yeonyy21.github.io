---
title: "How much can language models memorize?"
title_ko: "언어 모델은 parameter 하나에 몇 bit를 외울까"
nav: "모델이 외우는 양"
date: 2026-12-31T10:08:00+09:00
kind: theory
group: generation
field: "Memorization · Scaling"
arxiv: "2505.24832"
authors: "John X. Morris, Chawin Sitawarin, Narine Kokhlikyan, Chuan Guo, G. Edward Suh, Alexander M. Rush, Kamalika Chaudhuri, Saeed Mahloujifar"
venue: "ICML 2026 Outstanding Paper Honorable Mention"
year: 2025
status: done
difficulty: 4
targets: [weights, training-data, pretraining]
keywords: ["memorization", "capacity", "generalization", "membership inference"]
contribution: "외운 것과 이해한 것을 나눠 재는 방법을 만들고, GPT 계열 모델이 parameter 하나에 약 3.6 bit를 외운다고 추정했습니다."
foundations: [scaling-laws, training-pipeline, finetuning-recipes]
concepts: [weights, pretraining]
description: "모델이 학습 글을 외운 것인지 이해한 것인지 어떻게 나눌까요? 이해할 것이 없는 무작위 숫자를 외우게 해서 용량을 잰 논문입니다. 개인정보가 새는 문제와도 이어집니다."
terms: [memorization, parameter, membership-inference, overfitting, pretraining]
tldr: "무작위 숫자를 외우게 해 보니 parameter 하나에 약 3.6 bit가 들어갔습니다. 자료가 용량을 넘으면 모델은 외우기를 줄이고 규칙을 배우기 시작합니다."
links:
  - { name: "ICML 2026 수상 발표", url: "https://blog.icml.cc/2026/07/05/announcing-the-icml-2026-awards/" }
tags: [memorization, scaling, privacy]
---

구구단을 다 외운 아이에게 7 × 8을 물으면 56이라고 합니다. 외운 것인지 곱셈을 이해한 것인지 이 답만으로는 모릅니다. 언어 모델도 똑같습니다. 학습 글에 있던 문장을 이어 쓴다고 해서 꼭 외웠다고 말할 수 없습니다. "대한민국의 수도는"의 다음 말은 그 문서를 본 적이 없어도 맞힙니다.

## 이해할 것이 없는 자료

연구팀은 멋진 방법을 떠올렸습니다. 규칙이 전혀 없는 무작위 숫자열을 외우게 했습니다. 이해할 규칙이 없으니 맞혔다면 전부 외운 덕분입니다. 숫자 하나에 담긴 정보의 양도 정확히 압니다. 모델이 외운 양을 bit로 셀 수 있습니다.

자료를 늘려 가며 학습시키면 처음에는 외운 양도 함께 늘어납니다. 어느 순간부터는 자료를 더 줘도 늘지 않습니다. 그 천장이 모델의 용량입니다. 크기가 다른 모델을 여럿 재 보니 천장이 parameter 수에 비례했고, 하나에 약 3.6 bit였습니다.

| 모델 크기 | 외울 수 있는 양 (3.6 bit로 계산) |
|---|---|
| 1억 2,400만 (GPT-2 small) | 약 56MB |
| 80억 | 약 3.6GB |

3.6 bit면 글자 하나도 못 담습니다. 영어 글자 하나를 저장할 때 보통 8 bit를 씁니다. 80억 parameter 모델이 15조 token, 약 7TB의 글로 학습했다면 전부 외우는 일은 애초에 불가능합니다. 큰 숫자는 제가 비율을 그대로 곱한 값이고, 논문이 실제로 학습시킨 모델은 50만에서 15억 parameter까지입니다.

Parameter 하나를 저장하는 데 16 bit를 쓰던 것을 32 bit로 늘려 봤더니 용량은 3.51에서 3.83 bit로 조금만 늘었습니다. 저장 공간을 두 배로 줘도 외우는 데 다 쓰지 않습니다.

## 진짜 글에서는

진짜 글에는 규칙이 있으니 외운 것과 이해한 것을 갈라야 합니다. 논문은 훨씬 많은 글로 학습한 기준 모델을 하나 둡니다. 어떤 문장을 기준 모델도 잘 맞힌다면 누구나 알 만한 규칙입니다. 우리 모델만 유난히 잘 맞힌다면 그만큼은 외운 것으로 칩니다.

{{< diagram caption="자료가 용량보다 적을 때는 외우고, 넘치면 규칙을 배우기 시작합니다. 모양을 설명하려고 그린 그림이며 실제 측정값은 아닙니다." >}}
<svg viewBox="0 0 640 220" role="img" aria-label="자료 크기에 따라 외운 양이 늘다가 줄고 이해가 늘어나는 그림">
<g stroke="var(--secondary)" stroke-width="1.4" fill="none"><path d="M60 180 L610 180"/><path d="M60 180 L60 20"/></g>
<path d="M60 180 L260 60 C320 40 380 70 600 140" fill="none" stroke="var(--c-attack)" stroke-width="3"/>
<path d="M60 178 L260 172 C340 150 420 70 600 45" fill="none" stroke="var(--c-defense)" stroke-width="3"/>
<path d="M262 24 L262 180" stroke="var(--border)" stroke-width="1.5" stroke-dasharray="5 4"/>
<g font-size="14" fill="var(--primary)"><text x="270" y="34">용량이 다 찬 곳</text><text x="480" y="124">외운 양</text><text x="476" y="40">이해한 양</text><text x="520" y="204">학습 자료의 크기</text></g>
</svg>
{{< /diagram >}}

자료가 용량보다 적으면 모델은 그냥 외웁니다. 용량이 차면 더 외울 자리가 없으니 여러 문장에 두루 통하는 규칙을 찾는 편이 이득이 됩니다. 이때부터 외운 양이 줄고 처음 보는 글의 점수가 좋아집니다. 자료를 늘리다 보면 점수가 잠깐 나빠졌다가 다시 좋아지는 double descent라는 수수께끼가 있었는데, 그 전환점이 용량이 차는 지점과 정확히 겹쳤습니다.

## 누가 외워지나

용량을 넘겨 학습한 모델도 모든 글을 고르게 잊지는 않습니다. 가장 많이 외운 문서를 뽑아 보니 드문 단어가 많은 문서였습니다. 흔한 글은 규칙으로 대신할 수 있지만, 특이한 이름이나 외국어 문장은 외우는 수밖에 없습니다.

## 숫자를 읽을 때 주의할 점

3.6 bit는 이 논문의 학습 방법으로 확인한 값이고, 연구팀도 실제 용량의 아래쪽 한계라고 적었습니다. 더 좋은 학습 방법을 찾으면 올라갈 수 있습니다. 평균이라는 점도 중요합니다. 모델 전체의 용량이 자료보다 훨씬 작아도 특정 문서 하나는 통째로 외울 수 있습니다.

## 보안을 공부하는 사람에게

[Membership inference](/foundations/training-pipeline/)는 어떤 글이 학습에 쓰였는지 맞히는 공격입니다. 논문은 모델 크기와 자료 크기로 공격의 성공률을 예측하는 식을 만들었고, 요즘 큰 모델은 자료가 워낙 많아 평범한 문서 하나를 두고 믿을 만하게 맞히기 어렵다고 예측합니다.

안심할 결론은 아닙니다. 평균적인 문서의 이야기이기 때문입니다. 외워지기 쉬운 것은 드물고 특이한 글인데, 주민번호나 비밀번호, 특이한 이름이 바로 그런 글입니다. 회사 문서 몇천 건으로 fine-tuning하는 상황은 더 위험합니다. 자료가 용량보다 한참 적으니 그림의 왼쪽 끝에 있습니다. 작은 자료로 학습시키기 전에 개인정보를 지우고, 학습이 끝나면 실제로 외운 문장이 나오는지 시험해야 합니다.
