---
title: "A Watermark for Large Language Models"
title_ko: "AI가 쓴 글에 보이지 않는 표시 남기기"
nav: "LLM watermark"
date: 2026-12-31T10:12:00+09:00
kind: theory
group: generation
field: "Text generation · Provenance"
arxiv: "2301.10226"
authors: "John Kirchenbauer, Jonas Geiping, Yuxin Wen, Jonathan Katz, Ian Miers, Tom Goldstein"
venue: "ICML 2023 Outstanding Paper"
year: 2023
status: done
difficulty: 3
targets: [logits, decoding]
keywords: ["watermark", "green list", "z-score", "detection"]
contribution: "단어를 고르기 직전에 점수를 살짝 바꿔 통계적으로 확인할 수 있는 표시를 남기고, 모델 없이도 짧은 글에서 찾아내는 방법을 제시했습니다."
foundations: [decoding-sampling]
concepts: [logits, decoding]
description: "단어장을 초록과 빨강으로 나눠 초록 단어를 조금 더 자주 쓰게 하면, 사람은 몰라도 세어 보면 드러납니다. 작은 모의실험으로 얼마나 잘 잡히고 언제 실패하는지 봅니다."
terms: [watermark, logits, softmax, token, temperature]
tldr: "앞 단어를 열쇠로 단어장의 4분의 1을 초록으로 칠하고 그쪽을 조금 더 고르게 합니다. 초록 단어의 수를 세면 AI가 쓴 글인지 확률로 말할 수 있습니다."
links:
  - { name: "공식 코드", url: "https://github.com/jwkirchenbauer/lm-watermarking" }
  - { name: "ICML 2023 수상 목록", url: "https://icml.cc/virtual/2023/awards_detail" }
code:
  repo: "jwkirchenbauer/lm-watermarking"
  license: "Apache-2.0"
  branch: "82922516930c02f8aa322765defdb5863d07a00e"
  files:
    - { path: "extended_watermark_processor.py", fn: "WatermarkBase._get_greenlist_ids", line: 71, what: "앞 단어로 초록 목록을 만드는 곳." }
    - { path: "extended_watermark_processor.py", fn: "WatermarkLogitsProcessor._bias_greenlist_logits", line: 137, what: "초록 단어의 점수를 올리는 한 줄." }
    - { path: "extended_watermark_processor.py", fn: "WatermarkDetector._compute_z_score", line: 286, what: "초록 단어의 수로 z를 계산하는 곳." }
  reimpl: true
tags: [generation, watermark, security]
---

친구와 몰래 약속을 하나 했다고 해 봅시다. 편지를 쓸 때 앞 단어의 글자 수가 짝수면 다음 단어는 되도록 ㄱ부터 ㅅ으로 시작하는 말로 고르기로 합니다. 다른 사람은 편지를 읽어도 이상한 점을 모릅니다. 약속을 아는 친구는 단어를 세어 보고 진짜 내 편지인지 압니다.

이 논문은 언어 모델에 같은 약속을 심습니다. 사람이 읽기에는 자연스럽고, 약속을 아는 프로그램은 세어서 알아냅니다. 모델을 다시 학습할 필요도 없습니다.

## 글을 쓸 때

단어를 하나 고를 때마다 네 단계를 거칩니다.

1. 바로 앞 단어를 숫자로 바꿔 난수 생성기에 넣습니다.
2. 그 난수로 단어장을 섞어 일부를 초록, 나머지를 빨강으로 나눕니다.
3. 초록 단어의 점수(logit)에 δ를 더합니다.
4. 평소처럼 하나를 뽑습니다.

앞 단어가 같으면 언제나 같은 초록 목록이 나옵니다. 그래서 나중에 모델 없이도 목록을 다시 만들 수 있습니다. 앞 단어가 바뀔 때마다 목록도 바뀌니 특정 단어만 유난히 많아지지도 않습니다.

빨강을 아예 못 쓰게 하면 표시는 뚜렷하지만 글이 망가집니다. "버락" 다음에 "오바마"가 빨강이면 곤란합니다. 점수만 조금 더하면 "오바마"처럼 확실한 단어는 빨강이라도 그대로 나옵니다. 여러 단어가 비슷하게 어울리는 자리에서만 초록 쪽으로 기웁니다.

## 글을 검사할 때

초록이 단어장의 4분의 1이라면 사람이 쓴 글에서도 우연히 4분의 1쯤은 초록입니다. 그보다 얼마나 많은지를 봅니다.

{{< eq tex="z = \frac{|s|_G - \gamma T}{\sqrt{T\gamma(1-\gamma)}}" >}}
|s|_G | 글에 나온 초록 단어의 수.
T | 글의 전체 단어(token) 수.
\gamma | 단어장에서 초록의 비율. 여기서는 0.25.
z | 우연이라고 보기에 얼마나 어려운지. 4를 넘으면 표시가 있다고 판단합니다.
{{< /eq >}}

100단어 가운데 초록이 25개면 z는 0입니다. 50개라면 (50 - 25) ÷ √18.75로 5.8이 됩니다. z가 4를 넘는 일이 우연히 생길 확률은 10만 번에 세 번꼴입니다.

## 작은 모의실험

단어가 1,000개뿐인 가짜 모델로 직접 해 봤습니다. 점수표는 무작위로 만들고 δ는 2로 했습니다. 조건마다 글 20편을 만들어 z를 쟀습니다.

| 글 | 25단어 | 100단어 | 200단어 |
|---|---|---|---|
| 표시 없음 | -0.3 | 0.0 | -0.1 |
| 표시 있음 | 5.2 | 10.5 | 14.7 |
| 표시 있음, 모델이 늘 확신함 | 1.6 | 2.8 | 3.8 |

표시가 있으면 25단어만으로도 평균이 4를 넘습니다. 다만 가장 낮은 글은 3.1이라 놓칩니다. 길수록 확실해집니다. 셋째 줄은 한 단어의 점수가 압도적으로 높은 상황을 흉내 냈습니다. δ를 더해도 1등이 바뀌지 않아 표시가 남지 않습니다. 정답이 정해진 코드나 유명한 인용문에 표시를 넣기 어려운 이유가 이것입니다. 논문도 이런 글을 low entropy 문장이라고 부르며 한계로 다룹니다.

200단어 글의 일부를 아무 단어로 바꾸면 이렇게 됩니다.

| 바꾼 비율 | 10% | 30% | 50% |
|---|---|---|---|
| z 평균 | 12.1 | 7.0 | 3.8 |

단어 하나를 바꾸면 그 단어뿐 아니라 다음 단어의 초록 목록까지 달라집니다. 그래도 30%를 바꾼 글은 모두 잡혔고, 절반을 바꾸면 평균이 문턱 아래로 내려갔습니다.

논문은 13억 parameter OPT 모델로 약 200 token짜리 글을 만들어 시험했습니다. δ가 2일 때 놓친 글이 많아야 1.6%였고, 사람 글을 잘못 잡은 경우는 실험마다 많아야 한 번이었습니다.

## 코드로 읽기

{{< codenote repo="jwkirchenbauer/lm-watermarking" path="extended_watermark_processor.py" fn="WatermarkLogitsProcessor._bias_greenlist_logits" line="137" branch="82922516930c02f8aa322765defdb5863d07a00e" >}}
표시를 넣는 일은 덧셈 한 번입니다. 검사하는 쪽은 286번째 줄의 `_compute_z_score`인데 위의 식과 똑같습니다. Hugging Face transformers에도 `WatermarkingConfig`라는 이름으로 들어와 있습니다.
{{< /codenote >}}

```python
scores[greenlist_mask] = scores[greenlist_mask] + greenlist_bias
```

## 보안을 공부하는 사람에게

이 표시는 누가 썼는지 증명하지 못합니다. "이 규칙으로 만든 글일 가능성이 높다"까지만 말해 줍니다. 조사 보고서에 쓸 때 이 차이를 꼭 적어야 합니다.

공격은 두 방향입니다. 하나는 지우기입니다. 다른 모델에게 바꿔 쓰게 하면 표시가 옅어집니다. 다른 하나는 덮어씌우기입니다. 규칙을 알아낸 사람은 남의 글처럼 보이는 가짜 표시를 넣을 수 있습니다. 앞 단어와 뒤 단어의 짝을 많이 모아 세면 규칙이 새어 나간다는 점도 논문이 직접 적었습니다. 그래서 비밀 열쇠를 쓰고, 여러 단어를 함께 보고, 검사 횟수를 제한하는 방법을 권합니다. 표시가 없다고 사람이 쓴 글이라는 뜻도 아닙니다. 공개된 모델을 직접 돌리는 사람은 표시 기능을 꺼 버리면 그만입니다.
