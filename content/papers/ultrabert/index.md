---
title: "UltraBERT: Beyond the Limit of BERT Pre-Training"
title_ko: "UltraBERT, 빈칸을 5%만 뚫을까 50%를 뚫을까"
nav: "UltraBERT와 ModernELECTRA"
date: 2026-12-31T10:05:00+09:00
kind: theory
group: bert
field: "Encoder · Pretraining"
arxiv: "2610.15028"
authors: "Jungwoo Park, Taewhoo Lee, Jaewoo Kang (Korea University)"
venue: "arXiv"
year: 2026
status: done
difficulty: 3
targets: [pretraining, embedding]
keywords: ["masking ratio", "encoder", "distillation", "LM head", "retrieval"]
contribution: "빈칸을 적게 뚫으면 분류가, 많이 뚫으면 검색이 좋아진다는 것을 충분히 긴 학습으로 확인하고, 출력층을 둘로 나눠 한 모델이 두 가지를 다 하게 했습니다."
foundations: [training-pipeline, scaling-laws, rag-deep-dive]
concepts: [pretraining, embedding]
description: "2026년 10월과 11월에 나온 BERT 계열 논문 두 편입니다. 분류를 잘하는 모델이 검색은 못하는 오래된 문제를 하나는 빈칸의 비율로, 하나는 새 연습 문제로 풀었습니다."
terms: [masked-lm, encoder-only, distillation, embedding, retriever]
tldr: "빈칸이 적으면 분류를, 많으면 검색을 잘하게 됩니다. UltraBERT는 두 종류의 문제를 섞되 답을 쓰는 층을 따로 둬서 분류 91.0점과 검색 47.7점을 함께 얻었습니다."
links:
  - { name: "ModernELECTRA 논문", url: "https://arxiv.org/abs/2611.31495" }
  - { name: "FlashDeBERTa 코드", url: "https://github.com/Knowledgator/FlashDeBERTa" }
tags: [bert, encoder, pretraining, retrieval]
---

영어 지문에서 스무 단어마다 하나를 가리면 문맥이 또렷해서 세밀한 뜻까지 따져 답합니다. 절반을 가리면 정확한 단어는 포기하고 무엇에 대한 글인지부터 파악해야 합니다. 두 연습은 다른 능력을 기릅니다.

[BERT](/papers/modernbert/)는 단어의 15%를 가리고 배웠습니다. 그 뒤로 비율을 더 올리는 편이 좋다는 연구가 나왔는데, 대부분 100억에서 1,000억 token으로 짧게 학습한 결과였습니다. UltraBERT 연구팀은 조 단위로 끝까지 학습시켜 다시 쟀습니다.

## 끝까지 학습하면 보이는 것

먼저 얼마나 배워야 하는지 봤습니다. 최대 8.8조 token까지 학습시켰더니 1조에서 2조 사이에서 시험 점수가 멈췄습니다. 빈칸을 맞히는 loss는 계속 좋아지는데 분류와 검색 점수는 오르지 않았습니다. LLM은 자료를 늘리면 계속 좋아지는 편인데 encoder에는 천장이 있습니다.

천장에 닿은 뒤에 빈칸 비율을 비교했습니다. 1억 5천만 parameter 모델의 점수입니다.

| 가린 비율 | GLUE (분류) | BEIR (검색) |
|---|---|---|
| 6% | 89.5 | 43.5 |
| 15% | 88.9 | 43.8 |
| 30% | 88.3 | 44.2 |
| 50% | 87.5 | 45.0 |

왼쪽은 내려가고 오른쪽은 올라갑니다. 예외가 없습니다. 모델의 크기를 13억까지 키워도 분류는 적게 가릴수록 좋았습니다. 큰 모델일수록 많이 가려야 한다던 앞선 결론은 덜 배운 상태에서 잰 탓이라고 연구팀은 설명합니다. 많이 가리면 빨리 배우기 때문에 짧은 학습에서는 유리해 보입니다.

## 섞었더니 어중간해졌다

두 가지를 섞으면 될 것 같습니다. 5%에서 50% 사이를 무작위로 골라 가렸더니 평균인 30%로 배운 모델과 거의 같아졌습니다. 5%짜리 문제와 50%짜리 문제를 딱 둘만 섞어도 조금 나아질 뿐이었습니다.

연구팀은 모델의 마지막 층을 의심했습니다. 가린 단어를 맞히는 층(LM head)이 비율에 따라 전혀 다른 모양으로 자라는데, 하나로 두 가지 문제를 풀게 하니 어정쩡해진다고 봤습니다. 그래서 비율마다 따로 뒀습니다.

{{< diagram caption="몸통은 함께 쓰고 답을 쓰는 층만 따로 둡니다. 학습이 끝나면 두 층은 떼어 냅니다." >}}
<svg viewBox="0 0 660 190" role="img" aria-label="5퍼센트와 50퍼센트 문제가 한 몸통을 지나 서로 다른 출력층으로 가는 그림">
<g font-size="14" fill="var(--primary)" text-anchor="middle">
<rect x="10" y="26" width="140" height="44" rx="8" fill="none" stroke="var(--c-attn)" stroke-width="2"/><text x="80" y="53">5% 가린 글 4개</text>
<rect x="10" y="118" width="140" height="44" rx="8" fill="none" stroke="var(--c-mem)" stroke-width="2"/><text x="80" y="145">50% 가린 글 1개</text>
<rect x="230" y="50" width="150" height="90" rx="10" fill="none" stroke="var(--c-model)" stroke-width="2"/><text x="305" y="100">같은 encoder</text>
<rect x="460" y="26" width="190" height="44" rx="8" fill="none" stroke="var(--c-attn)" stroke-width="2"/><text x="555" y="53">출력층 A (큰 모델도 보고)</text>
<rect x="460" y="118" width="190" height="44" rx="8" fill="none" stroke="var(--c-mem)" stroke-width="2"/><text x="555" y="145">출력층 B (정답만 보고)</text></g>
<g stroke="var(--secondary)" stroke-width="1.6" fill="none"><path d="M150 48 L228 82"/><path d="M150 140 L228 110"/><path d="M380 82 L458 48"/><path d="M380 110 L458 140"/></g>
</svg>
{{< /diagram >}}

| 섞는 방법 | GLUE | BEIR |
|---|---|---|
| 5%와 50%를 섞기 | 88.9 | 44.7 |
| 섞고 출력층을 나누기 | 89.4 | 45.1 |

한쪽만 연습한 모델들의 최고 점수(89.5와 45.0)에 거의 닿았습니다. 출력층은 학습할 때만 쓰고 버리니 완성된 모델의 크기는 그대로입니다. 5% 문제를 네 배 더 넣은 까닭은 배울 단어가 적어 천천히 배우기 때문입니다.

## 큰 모델에게 배우기

연구팀은 13억 크기의 모델을 먼저 만들고, 가지를 쳐서 3억 8천만과 1억 5천만으로 줄였습니다. 줄인 모델은 큰 모델의 답을 보고 배웁니다. [Distillation](/foundations/on-policy-distillation/)입니다.

여기서도 비율이 문제가 됐습니다. 적게 가린 문제에서는 큰 모델을 따라 배우면 분류가 좋아졌습니다. 많이 가린 문제에서는 검색 점수가 47.2에서 46.5로 오히려 떨어졌습니다. 절반이 가려진 글에서는 큰 모델도 뾰족한 답이 없으니 배울 것이 적었다고 추측합니다. 그래서 5% 문제에서만 큰 모델을 따라 하게 했습니다.

완성된 모델을 다른 encoder와 비교했습니다.

| 모델 | 크기 | GLUE | BEIR | 코드 검색 | 긴 글 |
|---|---|---|---|---|---|
| BERT | 1.1억 | 84.7 | 36.7 | 6.6 | 29.3 |
| ModernBERT | 1.5억 | 88.4 | 42.6 | 29.6 | 63.2 |
| Ettin encoder | 1.5억 | 88.9 | 42.4 | 31.8 | 60.1 |
| UltraBERT | 1.5억 | 89.5 | 45.2 | 39.1 | 72.0 |
| ModernBERT | 4.0억 | 90.4 | 45.2 | 34.0 | 63.5 |
| Ettin encoder | 4.0억 | 90.8 | 45.9 | 38.5 | 64.3 |
| UltraBERT | 3.8억 | 91.0 | 47.7 | 47.0 | 74.9 |

1억 5천만짜리가 코드 검색과 긴 글에서는 2.6배 큰 ModernBERT와 Ettin보다도 점수가 높습니다. 같은 이름의 모델이라도 [ModernBERT 글](/papers/modernbert/)의 표와 BEIR 점수가 조금 다릅니다. 평가 전에 검색을 가르친 방법이 논문마다 다르기 때문입니다. 표를 비교할 때는 같은 논문 안의 숫자끼리만 견줘야 합니다.

## 한 달 뒤에 나온 다른 답

2026년 11월의 ModernELECTRA는 같은 문제를 다르게 풀었습니다. ELECTRA라는 방법에서 출발합니다. 작은 모델이 글의 몇 단어를 그럴듯한 다른 단어로 바꿔치기하면, 본 모델이 어느 단어가 가짜인지 찾습니다. 모든 단어에 대해 답해야 해서 같은 글로 더 많이 배웁니다.

약점은 검색입니다. "진짜냐 가짜냐"만 답하면 되니 그 단어가 무슨 뜻인지 마지막 층에 담아 둘 필요가 없습니다. [앞 글](/papers/modernbert/)에서 DeBERTaV3의 검색 점수가 낮았던 이유가 이것입니다.

ModernELECTRA는 문제를 하나 더 냅니다. 단어 3~12개의 구간을 잡고, 구간의 양 끝 자리만 보고 안에 있던 단어를 맞히게 합니다. 모든 자리가 이웃의 뜻을 품고 있어야 풀 수 있습니다. 3,100만 parameter의 작은 모델로 GLUE 86.0점을 얻어 비슷한 크기의 Ettin(83.5점)을 앞섰고, 문장 embedding 시험 점수는 비슷하게 지켰습니다.

두 논문 모두 나온 지 몇 달 되지 않은 arXiv 논문입니다. 다른 연구팀이 다시 확인한 결과를 기다릴 필요가 있습니다.

## 보안을 공부하는 사람에게

위험한 글을 걸러 내는 일은 분류이고, 비슷한 악성 사례를 찾아오는 일은 검색입니다. 둘을 한 모델에 맡기면 관리가 편하지만 한 모델의 약점이 두 곳에 동시에 나타납니다. 분류를 속이는 문장이 검색 결과도 흔드는지 함께 시험해야 합니다. 앞의 두 표처럼 시험 하나의 점수로는 다른 일의 실력을 알 수 없으니, 검사기로 쓸 모델은 자기 일감으로 직접 재는 것이 가장 확실합니다.
