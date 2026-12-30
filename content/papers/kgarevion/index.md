---
title: "KGARevion: An AI Agent for Knowledge-Intensive Biomedical QA"
title_ko: "KGARevion, 답하기 전에 자기 말을 검사하는 의학 agent"
nav: "KGARevion (지식 graph 검증)"
date: 2026-12-30
kind: theory
group: rag
field: "RAG · Knowledge graph"
arxiv: "2410.04660"
authors: "Xiaorui Su, Yibo Wang, Shanghua Gao, Xiaolong Liu, Valentina Giunchiglia, Djork-Arné Clevert, Marinka Zitnik"
venue: "arXiv 2024"
year: 2024
status: done
difficulty: 3
targets: [rag, agent]
keywords: ["knowledge graph", "verification", "TransE", "LoRA"]
contribution: "모델이 아는 것을 먼저 꺼내게 하고, knowledge graph로 틀린 것을 걸러 낸 뒤 답합니다."
foundations: [rag-agents, peft-lora, rag-2026]
concepts: [rag, agent, lora]
description: "문서를 찾아 넣는 대신 모델이 아는 사실을 짧은 조각으로 꺼내고, knowledge graph와 대조해 틀린 것을 고칩니다. 검색보다 검증에 힘을 준 의학 질문 agent입니다."
terms: [knowledge-graph, agent, rag, hallucination, lora]
tldr: "모델이 사실을 '대상, 관계, 대상' 조각으로 적으면 검사 모델이 맞는지 판정합니다. 틀리면 고쳐서 다시 검사하고, 통과한 조각만으로 답합니다."
links:
  - { name: "논문 HTML", url: "https://arxiv.org/html/2410.04660" }
code:
  repo: "mims-harvard/KGARevion"
  branch: "85929dd4993ada53bd5996930b00afea01bc5f06"
  files:
    - { path: "action/review.py", fn: "Review.call", line: 36, what: "조각마다 맞는지 판정하고, 틀리면 정해진 횟수까지 고칩니다. 이 함수가 논문의 중심입니다." }
    - { path: "KGARevion.py", fn: "KGARevion.call", line: 33, what: "꺼내기, 검사하기, 답하기를 차례로 부릅니다." }
  reimpl: true
  note: "아래 예제는 작은 graph와 규칙으로 검사 과정을 흉내 냅니다. 의학 정보로 쓰면 안 됩니다."
tags: [rag, knowledge-graph, agent, verification]
---

시험을 볼 때 아는 것을 먼저 적어 보고, 교과서를 펴서 틀린 줄을 지운 다음 답을 고르는 사람이 있습니다. KGARevion이 의학 문제를 푸는 순서가 이렇습니다.

보통의 [RAG](/foundations/rag-agents/)는 순서가 반대입니다. 책을 먼저 찾고 읽으면서 답합니다. 좋은 쪽을 찾으면 잘 풀리지만, 찾은 글이 엉뚱해도 그대로 믿기 쉽습니다. KGARevion은 찾기보다 검사하기에 힘을 줍니다.

## 사실을 세 칸으로 적기

긴 문장은 어디가 틀렸는지 짚기 어렵습니다. 그래서 사실을 (대상, 관계, 대상) 세 칸짜리 조각으로 적습니다. 논문은 이것을 triplet이라고 부릅니다. "HSPA8은 DHDDS와 상호작용한다"를 (HSPA8, 상호작용, DHDDS)로 쓰는 식입니다.

이런 조각을 많이 모아 선으로 이은 것이 knowledge graph입니다. 지하철 노선도를 떠올리면 됩니다. 역이 대상이고, 역과 역을 잇는 선이 관계입니다. 의학에는 전문가가 정리한 graph가 있어서 대조할 기준이 됩니다.

```mermaid
flowchart LR
  Q["질문"] --> G["아는 사실을<br/>세 칸으로 꺼내기"]
  G --> R{"graph와<br/>대조하기"}
  R -->|맞음| A["통과한 조각으로<br/>답하기"]
  R -->|graph에 없는 대상| A
  R -->|틀림| V["고치기"]
  V --> R
```

객관식이면 보기마다 따로 조각을 꺼냅니다. 보기를 한꺼번에 보여 주면 모델이 익숙한 보기만 자세히 적기 때문입니다. 보기의 순서를 바꿔도 답이 덜 흔들리는 효과도 있습니다.

## 틀린 것과 모르는 것을 나누기

검사할 때 가장 눈여겨볼 규칙입니다. graph에 없다고 모두 틀린 것은 아닙니다. 아직 정리되지 않은 지식일 수도 있습니다.

| 상황 | 판정 | 처리 |
|---|---|---|
| 두 대상이 graph에 있고 검사 모델이 틀렸다고 함 | 틀림 | 빼거나 고친다 |
| 대상 하나라도 graph에 없음 | 모름 | 남겨 둔다 |

작은 graph로 옮겨 보면 이렇습니다.

```python
graph = {("인슐린", "낮춘다", "혈당"), ("글루카곤", "높인다", "혈당")}
known = {x for h, _, t in graph for x in (h, t)}

def review(triplet):
    h, r, t = triplet
    if h not in known or t not in known:
        return "모름"
    return "맞음" if triplet in graph else "틀림"

def revise(triplet):                       # 실제로는 LLM이 고친다
    h, r, t = triplet
    return next(((a, b, c) for a, b, c in graph if a == h and c == t), None)

def answer_with(triplets, max_round=2):
    kept = []
    for t in triplets:
        for _ in range(max_round + 1):
            verdict = review(t)
            if verdict != "틀림":
                kept.append((t, verdict))
                break
            t = revise(t)
            if t is None:
                break
    return kept

draft = [("인슐린", "높인다", "혈당"), ("글루카곤", "높인다", "혈당"), ("신약 X", "낮춘다", "혈당")]
for row in answer_with(draft):
    print(row)
```

```text
(('인슐린', '낮춘다', '혈당'), '맞음')
(('글루카곤', '높인다', '혈당'), '맞음')
(('신약 X', '낮춘다', '혈당'), '모름')
```

첫 조각은 틀렸다가 고쳐졌고, 신약 X는 모름으로 남았습니다. 답을 쓸 때 이 표시까지 함께 넘기면 확인된 사실과 확인되지 않은 사실을 나눠 말할 수 있습니다.

{{< codenote repo="mims-harvard/KGARevion" path="action/review.py" fn="Review.call" line="36" branch="85929dd4993ada53bd5996930b00afea01bc5f06" >}}
조각을 하나씩 `self.model.score`에 넣어 True나 False를 받습니다. False면 `max_round`번까지 고쳐 다시 검사하고, 하나라도 통과하면 멈춥니다. 고치기는 `is_revise` 설정을 켰을 때만 합니다.
{{< /codenote >}}

## 검사 모델은 어떻게 만들었나

실제 검사는 표를 찾아보는 것보다 복잡합니다. 연구진은 graph의 모양을 LLM에게 가르쳤습니다.

먼저 TransE라는 방법으로 대상과 관계를 숫자 묶음으로 바꿉니다. 앞의 대상에 관계를 더하면 뒤의 대상 근처에 오도록 맞춥니다. "서울"에 "수도로 삼는 나라"를 더하면 "한국" 근처에 도착하는 식입니다.

이 숫자를 LLM이 알아듣는 크기로 바꿔 문장 맨 앞에 끼워 넣고, 맞는지 틀린지 답하도록 [LoRA](/foundations/peft-lora/)로 가르칩니다. LoRA는 모델 전체를 고치지 않고 작은 부품만 덧붙여 가르치는 방법입니다. 글의 뜻과 graph에서의 위치를 함께 보고 판단합니다.

## 결과와 읽을 때 주의할 점

초록에는 비교한 모델 15개보다 의학 시험의 정확도가 5.2% 넘게 올랐고, 새로 만든 어려운 문제에서는 10.4% 올랐다고 적혀 있습니다. 본문에는 4.8%나 6.75%라는 숫자도 나옵니다. 묶어서 평균 낸 시험이 서로 다르니 인용할 때는 어느 표의 숫자인지 함께 적는 편이 안전합니다.

이 방법은 믿을 만한 graph가 있을 때 힘을 냅니다. 의학에는 오래 쌓인 graph가 있지만 대부분의 회사 문서에는 없습니다. LLM으로 graph를 만들면 그 graph의 오류까지 기준이 되어 버립니다. 비교한 모델도 80억 parameter 안팎이라 지금의 큰 모델에서는 차이가 다를 겁니다.

## 보안에서 보면

모델의 말을 바깥의 기준과 대조하는 구조는 환각뿐 아니라 오염 공격에도 도움이 됩니다. [InceptionRAG](/papers/inception-rag/)처럼 문서를 이어 거짓을 추론하게 만들어도, 이어 준 관계 하나하나를 graph와 대조하면 걸릴 여지가 생깁니다.

다만 모르는 것을 통과시키는 규칙이 빈틈이 됩니다. 공격자가 graph에 없는 이름을 지어내면 판정은 모름이 되고 조각은 살아남습니다. 의학 문제를 넓게 풀려고 고른 규칙이니, 보안이 중요한 곳에서는 모름을 따로 표시하거나 답에서 빼는 쪽이 맞습니다. 이 부분은 논문이 실험한 내용이 아니라 구조를 보고 생각한 점입니다.
