---
title: "Seq vs Seq: An Open Suite of Paired Encoders and Decoders"
title_ko: "BERT식과 GPT식을 똑같이 키우면 누가 이길까"
nav: "Ettin (encoder와 decoder 비교)"
date: 2026-12-31T10:06:00+09:00
kind: theory
group: bert
field: "Encoder · Pretraining"
arxiv: "2507.11412"
authors: "Orion Weller 외 (Johns Hopkins University)"
venue: "ICLR 2026"
year: 2025
status: done
difficulty: 3
targets: [pretraining, attention, embedding]
keywords: ["encoder", "decoder", "masked language modeling", "causal language modeling", "open data"]
contribution: "자료, 크기, 구조, 학습 방법을 모두 맞추고 보는 방향만 다르게 한 encoder와 decoder를 1,700만부터 10억 parameter까지 짝지어 공개했습니다."
foundations: [attention, training-pipeline, scaling-laws]
concepts: [pretraining, attention]
description: "Encoder가 분류를 더 잘한다는 말은 조건이 다른 모델끼리 비교한 결과였습니다. 쌍둥이 모델로 다시 잰 Ettin과, 빈칸 채우기가 꼭 필요한지 물은 연구를 함께 읽습니다."
terms: [encoder-only, masked-lm, causal-mask, pretraining, embedding]
tldr: "똑같이 키운 쌍둥이로 재니 읽는 일은 encoder, 쓰는 일은 decoder가 잘합니다. 다 큰 뒤에 방향을 바꿔도 따라잡지 못했습니다. 1억 5천만짜리 encoder가 4억짜리 decoder를 이깁니다."
links:
  - { name: "공식 코드와 모델", url: "https://github.com/JHU-CLSP/ettin-encoder-vs-decoder" }
  - { name: "MLM이 아직 필요한지 물은 논문", url: "https://arxiv.org/abs/2507.00994" }
code:
  repo: "JHU-CLSP/ettin-encoder-vs-decoder"
  license: "MIT"
  branch: "6cbf954a2ecaa7c753be6468a1bccdef401d5f93"
  files:
    - { path: "README.md", fn: "", line: 61, what: "크기별 모델 목록과 불러오는 방법." }
  reimpl: false
tags: [bert, encoder, pretraining]
---

두 식당의 김치찌개를 비교하는데 한쪽은 묵은지를 쓰고 다른 쪽은 겉절이를 썼다면, 요리사의 실력은 알 수 없습니다. Encoder와 decoder의 비교가 오랫동안 이랬습니다. 크기도 학습 자료도 나온 해도 다른 모델을 놓고 어느 쪽이 낫다고 말했습니다.

Ettin은 재료를 똑같이 맞췄습니다. 이름은 북유럽 이야기에 나오는 머리 둘 달린 거인에서 따왔습니다. 다른 것은 두 가지뿐입니다.

| | Ettin encoder | Ettin decoder |
|---|---|---|
| 볼 수 있는 곳 | 앞뒤 모두 | 앞만 |
| 학습 문제 | 가린 단어 맞히기 | 다음 단어 맞히기 |
| 크기, 구조, 자료, 학습량 | 같음 | 같음 |

1,700만부터 10억 parameter까지 여섯 가지 크기로 만들었고, 최대 2조 token으로 학습했습니다. 자료와 중간 저장본 200개 이상을 모두 공개해서 누구나 다시 확인할 수 있습니다.

## 읽기는 encoder, 쓰기는 decoder

문장 두 개의 관계를 맞히는 MNLI에서 1억 5천만 parameter encoder가 89.2점, 4억 parameter decoder가 88.2점이었습니다. 두 배 반 넘게 큰 모델을 이겼습니다. 검색에서도 encoder가 앞섭니다.

글을 쓰는 시험에서는 뒤집힙니다. 크기가 6,800만일 때는 비슷하다가 10억이 되면 decoder가 6점 넘게 앞섭니다. 커질수록 격차가 벌어집니다.

예외도 있습니다. ARC처럼 객관식에 가까운 문제는 글쓰기 시험으로 분류되지만 4억 크기에서 encoder가 35.6으로 decoder의 33.6보다 높았습니다. 시험의 이름보다 실제로 무엇을 시키는지가 중요합니다.

## 나중에 바꾸면 안 될까

요즘은 잘 만들어진 decoder를 가져와 뒤도 보게 풀어 주고 조금 더 학습시켜 검색 모델로 쓰는 일이 많습니다. 연구팀은 쌍둥이로 이 방법도 시험했습니다. 다 배운 decoder에게 빈칸 채우기를 500억 token만큼 더 가르쳤습니다.

| 4억 크기 모델 | 검색 (MS MARCO) |
|---|---|
| 처음부터 encoder | 42.2 |
| Decoder를 encoder로 바꿈 | 41.4 |

검색은 바꾸기 전의 39.9에서 꽤 올랐지만 원래 encoder보다 낮습니다. 분류(MNLI)는 88.2에서 87.6으로 오히려 조금 떨어졌습니다. 반대로 encoder에게 글쓰기를 가르쳐도 처음부터 decoder였던 모델을 따라잡지 못했습니다.

## 빈칸 채우기가 꼭 필요할까

비슷한 때에 다른 연구팀도 [같은 질문](https://arxiv.org/abs/2507.00994)을 던졌습니다. 모델 38개를 학습시키고 15,000번 넘게 평가했습니다. 결론은 Ettin과 대체로 맞습니다. 빈칸 채우기로 배운 모델이 전반적으로 나았고, 질문의 답을 글에서 찾는 일에서 차이가 가장 컸습니다.

새로 알아낸 것도 있습니다. 다음 단어 맞히기는 더 빨리 배웁니다. 빈칸 채우기는 고른 단어에서만 배우는데, 다음 단어 맞히기는 모든 자리가 문제가 되니 같은 글에서 얻는 것이 많습니다. 그래서 먼저 다음 단어 맞히기로 배우고 나중에 빈칸 채우기로 바꾸는 순서가 같은 비용에서 가장 좋았습니다.

두 논문의 결과가 부딪치는 것처럼 보이지만 얼마나 오래 바꿔 가르쳤는지가 다릅니다. Ettin은 이미 다 배운 decoder에게 짧게 덧붙였고, 두 번째 연구는 학습 전체를 두 단계로 나눴습니다.

## 어떤 모델을 고를까

- 분류, 검색, 개체명 찾기가 일이고 많은 문서를 싸게 처리해야 하면 encoder부터 시험합니다.
- 설명을 써야 하거나 할 일이 자주 바뀌면 decoder가 편합니다. 지시문만 바꾸면 됩니다.
- 학습 자료가 거의 없으면 큰 decoder에게 부탁하는 편이 빠릅니다. Encoder는 용도마다 조금씩 가르쳐야 합니다.

마지막 두 줄은 논문의 실험 결과라기보다 두 구조의 성격에서 나온 조언입니다. Ettin의 비교는 10억 parameter까지이고 영어가 중심입니다. 수백억 크기의 LLM과 비교한 결과로 읽으면 안 됩니다.

[Ettin 저장소](https://github.com/JHU-CLSP/ettin-encoder-vs-decoder)에 크기별 모델이 있습니다. 가장 작은 1,700만짜리는 노트북에서도 가볍게 돌아가니 encoder와 decoder의 차이를 직접 만져 보기에 좋습니다.

## 보안을 공부하는 사람에게

쌍둥이 모델은 보안 연구에도 쓸모가 있습니다. 어떤 공격이 한쪽에만 통했을 때 구조 때문인지 자료 때문인지 가릴 수 있습니다. 중간 저장본이 공개되어 있으니 나쁜 버릇이 학습의 어느 시점에 생겼는지도 따라가 볼 수 있습니다. 연구팀은 이 저장본으로 직업과 성별에 대한 편견이 학습 방법에 따라 어떻게 달라지는지 살펴봤습니다. 같은 방법을 [backdoor](/papers/sleeper-agents/)나 학습 자료 오염에 적용해 볼 만합니다.
