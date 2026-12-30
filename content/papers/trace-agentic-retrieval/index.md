---
title: "TRACE: Accountable Agentic Retrieval for Source Discovery in Digital Archives"
title_ko: "TRACE, 찾고 검토하고 보류하는 검색 agent"
nav: "TRACE (agentic 검색)"
date: 2026-12-30
kind: theory
group: rag
field: "RAG · Agent"
arxiv: "2609.19897"
authors: "Donghan Bian, Marie Puren, Florian Cafiero"
venue: "CIKM 2026"
year: 2026
status: done
difficulty: 2
targets: [rag, agent]
keywords: ["agentic RAG", "BM25", "RRF", "source discovery"]
contribution: "검색한 조각마다 채택, 기각, 보류를 적게 하고 보류한 것은 나중에 다시 판단합니다."
foundations: [rag-deep-dive, rag-agents, rag-2026]
concepts: [rag, agent, bm25]
description: "1887년 프랑스 신문과 의회 기록에서 근거 문서를 찾는 agent입니다. 질문을 나누고, 찾은 조각을 하나씩 심사하고, 애매하면 보류합니다. 추가 학습 없이 기존 검색을 크게 앞섰습니다."
terms: [rag, agent, bm25, embedding, chunk, retriever]
tldr: "agent에게 검색만 시키지 않고 찾은 조각을 매번 심사하게 했습니다. 여러 문서를 이어야 하는 질문에서 차이가 컸고, 가장 큰 도움은 질문을 나누는 단계에서 나왔습니다."
links:
  - { name: "논문 HTML", url: "https://arxiv.org/html/2609.19897v1" }
code:
  repo: "Kepler1908/TRACE"
  license: "MIT"
  branch: "295d99c8d45d0b96fd23818537f1d7eff328b7cb"
  files:
    - { path: "src/agent.py", fn: "process_review_decisions", line: 167, what: "조각마다 내린 채택, 기각, 보류 판정을 상태에 반영합니다. 이 함수부터 읽으면 좋습니다." }
    - { path: "src/scoring.py", fn: "run_score_fusion", line: 35, what: "단어, 날짜, 뜻으로 찾은 결과를 등수로 합칩니다." }
  reimpl: true
  note: "아래 예제는 문서 하나가 여러 조각으로 나뉠 때 점수를 합치는 방법만 짧게 다시 쓴 것입니다."
tags: [rag, agent, retrieval]
---

도서관에서 자료를 찾는 사람은 검색창에 한 번 입력하고 끝내지 않습니다. 몇 권을 꺼내 훑어보고, 아닌 책은 도로 꽂고, 애매한 책은 옆에 쌓아 둡니다. 다른 자료를 읽다가 "아까 그 책이 맞았네" 하고 돌아가기도 합니다.

보통의 [RAG](/foundations/rag-deep-dive/)는 이렇게 하지 못합니다. 질문과 비슷한 조각을 몇 개 가져와 바로 답을 씁니다. TRACE는 자료 찾는 사람의 습관을 agent에게 옮겼습니다.

연구진은 프랑스 역사학자들과 함께 일합니다. 대상은 1887년의 의회 기록과 신문 두 종을 스캔한 문서 3,386건입니다. 글자를 잘못 읽은 곳이 많고, 의회 기록과 신문은 말투부터 다릅니다. 역사 연구에서는 답보다 출처가 중요해서 이 논문은 답을 쓰지 않고 근거 문서를 얼마나 잘 찾는지만 잽니다.

## 질문 하나가 지나가는 길

```mermaid
flowchart TD
  Q["질문"] --> P["작은 질문으로 나누기"]
  P --> W["단어·뜻·날짜로 첫 후보 찾기"]
  W --> S["더 찾기"]
  S --> R["조각마다 심사"]
  R -->|근거가 부족하면| S
  R -->|끝나면| H["보류한 조각 다시 보기"]
  H --> B["알아낸 것 요약"]
  B -->|다음 작은 질문| W
  B --> M["여러 번 뽑힌 문서를 위로"]
```

먼저 질문을 나눕니다. 신문과 의회 기록을 비교하라는 질문이라면 신문에 물을 것과 의회 기록에 물을 것을 따로 만듭니다. 작은 질문 하나는 자료 한 종류만 겨냥합니다.

그다음 세 가지 방법으로 첫 후보를 모읍니다. 단어가 겹치는지 보는 BM25, 뜻이 가까운지 보는 embedding 검색, 날짜 검색입니다. 앞의 두 방법이 찾은 상위 20개는 거의 겹치지 않았습니다. 겹치는 정도를 재는 Jaccard가 0.19였는데, 두 목록을 합쳤을 때 양쪽에 모두 있는 문서가 19%라는 뜻입니다. 하나만 썼을 때 정답 문서의 70.1%를 찾았고, 합치자 78.9%로 늘었습니다.

여기서 문서 길이가 문제가 됩니다. 긴 문서는 조각이 많아서 조각마다 점수를 더하면 길다는 이유만으로 위로 올라갑니다. TRACE는 문서마다 가장 높은 조각 점수 하나만 씁니다.

```python
from collections import defaultdict

# (문서, 조각 점수). 긴 신문은 어중간한 조각이 여러 개, 의회 기록은 딱 맞는 조각이 하나
word_hits    = [("긴 신문", 3.1), ("긴 신문", 3.0), ("긴 신문", 2.9), ("의회 기록", 7.2)]
meaning_hits = [("긴 신문", 0.52), ("긴 신문", 0.51), ("의회 기록", 0.71), ("사설", 0.60)]

def by_sum(hits):
    s = defaultdict(float)
    for doc, score in hits: s[doc] += score
    return sorted(s, key=lambda d: -s[d])

def by_best(hits):
    s = defaultdict(float)
    for doc, score in hits: s[doc] = max(s[doc], score)
    return sorted(s, key=lambda d: -s[d])

def rrf(*rankings, k=60):
    s = defaultdict(float)
    for r in rankings:
        for place, doc in enumerate(r, start=1): s[doc] += 1 / (k + place)
    return sorted(s, key=lambda d: -s[d])

print(rrf(by_sum(word_hits), by_sum(meaning_hits)))    # ['긴 신문', '의회 기록', '사설']
print(rrf(by_best(word_hits), by_best(meaning_hits)))  # ['의회 기록', '긴 신문', '사설']
```

{{< codenote repo="Kepler1908/TRACE" path="src/scoring.py" fn="run_score_fusion" line="35" branch="295d99c8d45d0b96fd23818537f1d7eff328b7cb" >}}
80번째 줄에서 문서마다 점수가 가장 높은 조각만 남기고, 85번째 줄에서 등수를 `1 / (60 + 등수)`로 바꿔 더합니다. [RAG 깊이 보기](/foundations/rag-deep-dive/)에서 만든 rank fusion과 같은 식입니다.
{{< /codenote >}}

## 채택, 기각, 보류

첫 후보가 모이면 agent가 움직입니다. 규칙이 하나 있습니다. 한 번 찾으면 반드시 심사하고 나서야 다시 찾을 수 있습니다. 찾은 것을 읽지도 않고 검색만 되풀이하는 일을 막습니다.

| 판정 | 뜻 | 그다음 |
|---|---|---|
| 채택 | 질문의 근거가 된다 | 이유를 120자 안으로 적고 문서를 확보한다 |
| 기각 | 상관없다 | 그 조각만 뺀다. 같은 문서의 다른 조각은 계속 찾을 수 있다 |
| 보류 | 아직 모르겠다 | 따로 모아 두었다가 마지막에 다시 본다 |

기각이 문서 전체가 아니라 조각에만 걸리는 점이 섬세합니다. 신문 한 부에는 상관없는 기사가 수십 개 있으니 기사 하나가 틀렸다고 신문을 버리면 안 됩니다.

agent의 기억도 독특합니다. 지금까지 나눈 대화를 전부 들고 다니지 않습니다. 알아낸 것, 질문 분석, 모은 근거, 빠진 것, 다음 할 일을 적는 칸 다섯 개만 두고 매번 새로 고쳐 씁니다. 여기에 최근 행동 여덟 개만 덧붙입니다. 대화가 길어져 앞의 내용이 묻히는 일이 줄어듭니다.

{{< codenote repo="Kepler1908/TRACE" path="src/agent.py" fn="process_review_decisions" line="167" branch="295d99c8d45d0b96fd23818537f1d7eff328b7cb" >}}
문서를 채택하면 그 문서에서 기각했던 조각의 기록도 지웁니다. agent가 판정을 빠뜨린 조각은 버리지 않고 보류로 넘깁니다. 모델이 실수로 놓친 근거를 한 번 더 볼 기회를 줍니다.
{{< /codenote >}}

마지막 순위도 간단합니다. 작은 질문들은 서로 채택한 문서를 모르는 채로 찾습니다. 그래서 여러 작은 질문이 같은 문서를 골랐다면 믿을 만하다고 보고 위로 올립니다.

## 얼마나 잘 찾았나

질문 1,752개에서 상위 10개 안에 정답 문서가 얼마나 들어왔는지(Recall@10) 비교했습니다.

| 방법 | 문서 하나로 답하는 질문 | 여러 자료를 비교하는 질문 | 전체 |
|---|---|---|---|
| BM25 | 0.774 | 0.180 | 0.643 |
| Embedding 검색 | 0.879 | 0.302 | 0.734 |
| HippoRAG 2 (graph) | 0.879 | 0.323 | 0.737 |
| MA-RAG (agent) | 0.636 | 0.273 | 0.586 |
| TRACE | 0.893 | 0.674 | 0.856 |

0.674는 찾아야 할 문서 100건 가운데 67건이 상위 10개 안에 들어왔다는 뜻입니다. 가운데 칸을 세로로 비교해 보세요.

쉬운 질문에서는 embedding 검색과 거의 차이가 없습니다. 여러 자료를 비교하는 질문에서 두 배 넘게 벌어집니다. 단순한 질문이 대부분인 서비스라면 agent까지 쓸 이유가 적다는 뜻도 됩니다.

부품을 하나씩 더해 본 실험에서는 질문 나누기가 8.9%p로 가장 큰 도움을 줬습니다. %p는 퍼센트끼리 뺀 차이입니다. 첫 후보 모으기가 5.0%p, 기억과 계획 수정이 2.4%p였습니다. 이름이 눈에 띄는 보류 단계는 0.5%p에 그쳤습니다.

비용은 질문 하나에 약 0.02달러입니다. 대신 LLM을 평균 33.8번 부르고, 하나씩 차례로 돌리면 169초가 걸립니다. 채팅창에서 바로 답을 기다리는 용도보다는 질문을 맡겨 두고 나중에 받는 조사 작업에 어울립니다.

## 틀린 곳을 들여다보면

놓친 정답 문서의 36.8%는 찾아 놓고도 상관없다고 판정한 경우였습니다. 아예 찾지 못한 경우(36.5%)와 비슷합니다. 검색기를 아무리 고쳐도 읽고 판단하는 모델이 틀리면 소용이 없습니다. RAG를 고칠 때 검색 결과와 판정을 따로 재야 하는 이유입니다.

한계도 분명합니다. 1887년 한 해의 자료로만 시험했고, 의회 기록과 신문의 관계를 설명하는 prompt는 다른 자료에 맞게 고쳐야 합니다. 출처를 남긴 덕분에 사람이 더 잘 믿게 됐는지도 아직 재지 않았습니다.

## 보안에서 보면

채택한 이유를 남기는 설계는 사고 조사에도 쓸모가 있습니다. 답이 이상할 때 어떤 작은 질문이 어떤 문서를 왜 채택했는지 거슬러 올라갈 수 있습니다.

반대로 공격자가 노릴 곳도 보입니다. 여러 작은 질문이 고른 문서를 위로 올리니, 여러 주제에 두루 걸리는 가짜 문서를 넣으면 유리합니다. 논문은 이런 공격을 시험하지 않았습니다. 문서 두 장이 힘을 합쳐 agent를 속이는 공격은 [InceptionRAG](/papers/inception-rag/)에서 다룹니다.
