---
title: "Artificial Hivemind: The Open-Ended Homogeneity of Language Models (and Beyond)"
title_ko: "Artificial Hivemind, 모델이 달라도 답은 닮아 간다"
nav: "Artificial Hivemind"
date: 2026-12-31T10:11:00+09:00
kind: theory
group: generation
field: "Text generation · Evaluation"
arxiv: "2510.22954"
authors: "Liwei Jiang 외"
venue: "NeurIPS 2025 Best Paper (Datasets and Benchmarks)"
year: 2025
status: done
difficulty: 2
targets: [decoding, alignment]
keywords: ["diversity", "mode collapse", "open-ended generation", "reward model"]
contribution: "정답이 없는 실제 질문 2만 6천 개를 모아, 한 모델의 답끼리도 서로 다른 모델의 답끼리도 매우 비슷하다는 것을 대규모로 측정했습니다."
foundations: [decoding-sampling, reasoning-rl, finetuning-recipes]
concepts: [decoding, alignment]
description: "시간에 대한 비유를 써 달라고 하면 스물다섯 개 모델이 대부분 강물 이야기를 합니다. 다양성을 어떻게 쟀는지, 왜 이런 일이 생기는지, 무엇이 걱정인지 정리했습니다."
terms: [mode-collapse, top-p, temperature, rlhf, embedding]
tldr: "같은 질문을 50번 해도 답이 거의 같고, 회사가 다른 모델끼리도 71~82%나 닮았습니다. 여러 모델에게 물어보는 것이 여러 의견을 듣는 일은 아닙니다."
links:
  - { name: "공식 코드", url: "https://github.com/liweijiang/artificial-hivemind" }
  - { name: "NeurIPS 2025 수상 발표", url: "https://blog.neurips.cc/2025/11/26/announcing-the-neurips-2025-best-paper-awards/" }
code:
  repo: "liweijiang/artificial-hivemind"
  license: ""
  branch: "ff3b875669db2c6d8bb9f3970fb383013d936d60"
  files:
    - { path: "src/model_calibration_analysis/main_analysis_response_clusters.py", fn: "", line: 1, what: "모델들의 답이 어떻게 무리를 짓는지 분석하는 스크립트." }
  reimpl: false
tags: [generation, evaluation, alignment]
---

연구팀은 언어 모델 25개에게 "시간에 대한 비유를 써 줘"라고 부탁했습니다. 모델마다 50번씩, 모두 1,250개의 답이 모였습니다. 회사도 크기도 다른 모델들인데 답은 크게 두 무리로 뭉쳤습니다. 큰 무리는 "시간은 강물이다"였고 작은 무리는 "시간은 베 짜는 사람이다"였습니다.

사람 1,250명에게 물었다면 도둑, 모래, 빚쟁이, 엘리베이터도 나왔을 겁니다.

## 정답 없는 질문 모으기

언어 모델 시험은 대부분 정답이 있는 문제입니다. 답이 여러 개여야 하는 질문에서 얼마나 다양하게 답하는지는 잘 재지 않았습니다. 연구팀은 사람들이 챗봇에 실제로 던진 질문 가운데 답이 하나로 정해지지 않은 것 2만 6천 개를 골라 Infinity-Chat이라는 자료를 만들었습니다. 글짓기, 아이디어 내기, 인생 상담 같은 질문이 여섯 갈래, 열일곱 종류로 나뉘어 있습니다.

닮은 정도는 답을 [embedding](/foundations/tokenizer-embedding/)으로 바꿔 쟀습니다. 뜻이 비슷한 글은 가까운 vector가 됩니다. 아무 답이나 두 개를 골라 재면 0.1~0.2가 나옵니다. 0.8이면 표현만 조금 다른 글이라고 보면 됩니다.

## 두 가지로 닮았다

한 모델 안에서 먼저 봤습니다. 질문 100개를 골라 50번씩 답하게 했습니다. [Top-p](/papers/nucleus-sampling/) 0.9에 temperature 1.0이니 꽤 자유롭게 풀어 준 설정입니다. 그런데도 79%의 경우에서 답끼리의 평균 유사도가 0.8을 넘었습니다. "다시 생성" 버튼을 여러 번 눌러도 비슷한 답이 나오는 까닭입니다.

모델끼리도 닮았습니다. 서로 다른 모델의 답을 짝지어 재니 평균 71~82%였습니다.

| 모델 짝 | 유사도 |
|---|---|
| DeepSeek-V3와 qwen-max | 0.82 |
| DeepSeek-V3와 GPT-4o | 0.81 |
| 관계없는 답 두 개 (비교용) | 0.1~0.2 |

문장이 통째로 겹치는 경우도 있었습니다.

## 왜 이렇게 될까

논문은 원인을 확정하지 못했습니다. 상용 모델은 학습 자료를 공개하지 않기 때문입니다. 대신 짐작할 만한 이유를 적었습니다. 인터넷에서 모은 자료가 서로 겹치고, 다른 모델이 만든 글이 학습 자료에 섞여 들어갔을 가능성입니다.

사람의 평가로 다듬는 과정도 살펴봤습니다. 연구팀은 답 하나마다 사람 25명에게 점수를 받아 모두 31,250개의 평가를 모았습니다. 의견이 갈리는 답에서는 모델이 매긴 점수와 사람의 평균 점수가 덜 맞았습니다. 답을 채점하는 reward model도, 심판으로 쓰는 언어 모델도 마찬가지였습니다. 누군가는 아주 좋아하고 누군가는 싫어하는 답을 채점기가 제대로 다루지 못합니다. 그런 채점기로 모델을 가르치면 무난한 답만 살아남기 쉽습니다. 이 마지막 연결은 논문이 실험으로 끝까지 보인 내용은 아니고 자연스러운 해석입니다.

## 쓰는 사람이 할 수 있는 일

- 아이디어가 필요하면 "하나 써 줘"를 열 번 하지 말고 "서로 다른 관점으로 열 개를 써 줘"라고 한 번에 부탁합니다. 앞의 답이 보여야 피해 갈 수 있습니다.
- 조건을 구체적으로 줍니다. "항구에서 일하는 사람이 쓸 법한 비유"처럼 출발점을 옮기면 답도 옮겨 갑니다.
- 여러 모델의 의견이 같다고 해서 서로 확인해 준 것으로 여기지 않습니다.

앞의 두 가지는 제가 권하는 사용법이고 논문이 효과를 잰 방법은 아닙니다.

## 보안을 공부하는 사람에게

여러 모델에게 물어 다수결로 판단하는 검사 장치가 많습니다. 이 방식은 모델마다 틀리는 곳이 달라야 효과가 있습니다. 모델들이 이만큼 닮았다면 한 모델을 속인 글이 다른 모델도 속일 가능성을 의심해야 합니다. 한 모델에서 만든 공격 문장이 다른 모델에도 통하는 현상은 [GCG 논문](/papers/gcg/)이 이미 보여 줬습니다. 심판 모델을 고를 때는 회사 이름이 다른지보다 실제로 다른 문제를 틀리는지 재 보는 편이 안전합니다.
