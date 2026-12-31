---
title: "LLMs Get Lost In Multi-Turn Conversation"
title_ko: "나눠서 말하면 모델은 길을 잃는다"
nav: "Lost in Conversation"
date: 2026-12-31T10:09:00+09:00
kind: theory
group: generation
field: "Text generation · Evaluation"
arxiv: "2505.06120"
authors: "Philippe Laban, Hiroaki Hayashi, Yingbo Zhou, Jennifer Neville"
venue: "ICLR 2026 Outstanding Paper"
year: 2025
status: done
difficulty: 2
targets: [context, decoding]
keywords: ["multi-turn", "underspecification", "reliability", "evaluation"]
contribution: "같은 내용을 한 번에 줄 때와 여러 번에 나눠 줄 때를 비교해, 대화가 나뉘면 성능이 평균 39% 떨어지고 주로 들쭉날쭉해지는 탓임을 밝혔습니다."
foundations: [context-window, context-engineering, start-here]
concepts: [context, decoding]
description: "똑같은 정보를 한 번에 주면 잘 풀던 모델이 여러 번에 나눠 주면 헤맵니다. 대화 20만 건을 모의로 돌린 ICLR 2026 수상 논문에서 이유와 대처법을 찾아봅니다."
terms: [context-window, inference, hallucination, temperature, agent]
tldr: "내용이 같아도 여러 번에 나눠 말하면 점수가 평균 39% 떨어집니다. 모델이 너무 일찍 답을 내고 그 답에 매달리기 때문입니다. 정리해서 새 대화로 옮기는 편이 낫습니다."
links:
  - { name: "공식 코드", url: "https://github.com/microsoft/lost_in_conversation" }
  - { name: "ICLR 2026 수상 발표", url: "https://blog.iclr.cc/2026/04/23/announcing-the-iclr-2026-outstanding-papers/" }
code:
  repo: "microsoft/lost_in_conversation"
  license: "MIT"
  branch: "c865793fe34a929d316119b0451d01bd9183bcfd"
  files:
    - { path: "simulator_sharded.py", fn: "ConversationSimulatorSharded.run", line: 36, what: "조각을 하나씩 꺼내며 대화를 이어 가는 모의실험." }
  reimpl: true
tags: [generation, evaluation, agent]
---

미용실에서 "짧게 잘라 주세요"라고 했더니 바로 가위질이 시작됐습니다. 뒤늦게 "아, 앞머리는 두고요"라고 말해도 이미 늦었습니다. 처음부터 다 말했다면 괜찮았을 일입니다.

챗봇을 쓸 때 우리는 대개 이렇게 말합니다. 대충 부탁하고, 답을 보고, 조건을 덧붙입니다. 그런데 모델 시험은 거의 전부 필요한 정보를 한 번에 다 주고 봅니다. 이 논문은 둘의 차이를 쟀습니다.

## 같은 문제를 세 가지로 말하기

연구팀은 수학, 코딩, 데이터베이스 질의 같은 여섯 가지 일의 시험 문제를 잘게 쪼갰습니다. 쪼갠 조각을 모두 모으면 원래 문제와 내용이 같습니다.

| 방식 | 말하는 방법 |
|---|---|
| Full | 원래 문제를 한 번에 |
| Concat | 쪼갠 조각을 목록으로 이어 붙여 한 번에 |
| Sharded | 조각을 대화 한 번에 하나씩 |

사용자 역할은 다른 언어 모델이 맡아서 상황에 맞는 조각을 하나씩 꺼냅니다. 이렇게 모델 15개로 대화 20만 건 넘게 돌렸습니다.

Concat의 점수는 Full의 95.1%였습니다. 문제를 쪼갠 탓에 정보가 사라진 것은 아닙니다. Sharded에서는 평균 39%가 떨어졌습니다. 크고 비싼 모델도 예외가 아니었습니다.

## 실력보다 기복이 문제

연구팀은 떨어진 점수를 둘로 나눴습니다. 같은 문제를 여러 번 풀게 해서 잘 나온 날의 점수(상위 10% 지점)를 aptitude, 잘 나온 날과 못 나온 날의 차이를 unreliability라고 불렀습니다.

숫자로 보겠습니다. 문제 하나를 열 번 푼 점수를 두 벌 지어냈습니다.

```python
import numpy as np
full    = [88, 90, 90, 91, 92, 92, 93, 94, 95, 95]
sharded = [10, 20, 45, 55, 70, 80, 85, 90, 92, 95]
for x in (full, sharded):
    hi, lo = np.percentile(x, 90), np.percentile(x, 10)
    print(np.mean(x), hi, round(hi - lo, 1))
# 92.0 95.0 5.2
# 64.2 92.3 73.3
```

평균은 92점에서 64점으로 떨어졌는데 잘 나온 날의 점수는 95와 92로 비슷합니다. 실력을 잃은 것이 아니라 믿을 수 없게 되었습니다. 논문의 결과가 이런 모양입니다. 대화를 나누면 aptitude는 평균 16% 줄고, unreliability는 112% 늘었습니다. 같은 문제에서 잘된 대화와 안된 대화의 차이가 평균 50점이나 됩니다.

Temperature를 0으로 낮추면 답이 일정해질 것 같지만 별로 그렇지 않았습니다. GPT-4o는 한 번에 말할 때 기복이 17.8에서 2.8로 줄었는데, 나눠 말할 때는 가장 낮춰도 30쯤 남았습니다. 첫 대답에서 단어 하나가 달라지면 다음 대답이 달라지고, 차이가 대화를 따라 불어납니다.

## 너무 일찍 답한다

헤매는 이유를 찾으려고 대화 기록을 분석했습니다. 처음 답을 내놓은 때에 따라 최종 점수가 이렇게 달랐습니다. 수학과 코딩에서 모델 15개를 평균한 값입니다.

| 첫 답을 낸 시점 | 최종 점수 |
|---|---|
| 대화의 앞 20% | 30.9 |
| 20~40% | 40.5 |
| 40~60% | 51.7 |
| 60~80% | 60.4 |
| 마지막 20% | 64.4 |

정보가 모자랄 때 낸 답에는 모델이 멋대로 채운 가정이 들어갑니다. 그 답이 대화 기록에 남고, 모델은 다음에도 그것을 읽습니다. 새 조건을 들으면 처음부터 다시 풀지 않고 틀린 답을 기워 나갑니다. 그래서 답은 갈수록 길어집니다. 처음과 마지막에 들은 조건은 잘 챙기는데 중간에 들은 조건은 자주 잊습니다.

## 되풀이해 주면 나아질까

| 모델 | Full | Sharded | 매번 앞의 조건을 다시 말하기 | 마지막에 전부 다시 말하기 |
|---|---|---|---|---|
| GPT-4o-mini | 86.8 | 50.4 | 61.8 | 66.5 |
| GPT-4o | 93.0 | 59.1 | 65.3 | 76.6 |

도움은 되지만 한 번에 말한 점수에는 못 미칩니다. 틀린 답이 여전히 기록에 남아 있기 때문입니다. 마지막에 다시 말하는 방법은 언제가 마지막인지 알아야 하니 실제로 쓰기도 어렵습니다.

논문이 사용자에게 권하는 방법은 간단합니다. 대화가 꼬이면 새 대화를 엽니다. 지금까지 말한 내용을 하나로 정리해 달라고 한 뒤, 그 글을 새 대화에 붙여 넣으면 됩니다. 긴 작업을 하는 agent가 기록을 [요약해서 새로 시작하는 기능](/foundations/context-engineering/)도 같은 효과를 노립니다.

{{< codenote repo="microsoft/lost_in_conversation" path="simulator_sharded.py" fn="ConversationSimulatorSharded.run" line="36" branch="c865793fe34a929d316119b0451d01bd9183bcfd" >}}
`while`을 돌며 아직 꺼내지 않은 조각을 사용자 역할 모델에게 하나 고르게 합니다. 대답마다 되묻기, 거절, 얼버무리기, 정답 시도 같은 일곱 갈래로 분류하고, 정답 시도일 때만 채점합니다. 다른 모델을 연결해 같은 실험을 해 볼 수 있습니다.
{{< /codenote >}}

사용자 역할도 모델이 했다는 점은 감안해야 합니다. 진짜 사람은 모델이 이상한 가정을 하면 바로잡아 주기도 합니다. 시험한 모델은 2025년 초까지 나온 것들입니다.

## 보안을 공부하는 사람에게

안전 시험도 대부분 한 번 묻고 한 번 답하는 방식입니다. 이 논문은 한 번에 말할 때와 나눠 말할 때 같은 모델이 다르게 움직인다는 사실을 보여 줍니다. 위험한 부탁을 무해한 조각으로 나눠 여러 번에 걸쳐 꺼내는 공격이 통하는 배경이기도 합니다. 조각마다는 문제가 없고, 모델은 이미 내놓은 답에 이어 붙이려 합니다. 시험할 때는 같은 내용을 Full과 Sharded 두 가지로 넣고 거절하는 비율을 비교해 보세요. 한 번만 돌리지 말고 여러 번 돌려 가장 나쁜 경우를 적어야 합니다.
