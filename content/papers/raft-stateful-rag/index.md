---
title: "RAFT: A Stateful Retrieval-Augmented Framework for Troubleshooting Agents"
title_ko: "RAFT, 지금 상황과 닮은 순간을 찾는 RAG"
nav: "RAFT (상태 기반 검색)"
date: 2026-12-30
kind: theory
group: rag
field: "RAG · Agent"
arxiv: "2609.20754"
authors: "Mingxuan Zhang, Xiaowen Wang, Anupma Sharan, Zhengyi Chen, Chenyu Diana Zhang, Shanshan Yang, Chittibabu Pacharu"
venue: "EMNLP 2026 Industry Track"
year: 2026
status: done
difficulty: 2
targets: [rag, agent]
keywords: ["stateful RAG", "timeline", "troubleshooting"]
contribution: "지난 사건을 통째로 찾지 않고, 사건 속의 한 순간을 찾은 다음 전체 과정을 돌려줍니다."
foundations: [rag-deep-dive, rag-agents, rag-2026]
concepts: [rag, agent, bm25]
description: "고장 처리 기록을 시간순 단계로 나누고, 지금 상황과 가장 닮은 단계를 찾습니다. 조사 초반에도 후반에도 비슷한 과거 사건을 더 잘 찾아냈습니다."
terms: [rag, agent, bm25, embedding, prompt-injection]
tldr: "지난 고객 지원 사건을 시간순 단계로 쪼개 단계마다 검색합니다. 걸린 단계가 속한 사건 전체를 함께 돌려주니, 지금 할 일과 결말을 모두 볼 수 있습니다."
links:
  - { name: "논문 HTML", url: "https://arxiv.org/html/2609.20754v1" }
code:
  repo: "microsoft/RAFT"
  license: "MIT"
  branch: "a1af6c787e85325ea44e3ef978f9a14f4c4ec2d8"
  files:
    - { path: "src/raft/retrieval/ranking.py", fn: "rank_cases", line: 27, what: "단계마다 점수를 매기고, 사건마다 가장 높은 단계 하나만 남깁니다." }
    - { path: "src/raft/retrieval/local.py", fn: "retrieve", line: 133, what: "거르고, 순위를 매기고, 정해진 길이 안에 담는 전체 흐름입니다." }
  reimpl: true
  note: "아래 예제는 단어 겹침만으로 단계 검색의 원리를 보여 주는 작은 실험입니다."
tags: [rag, agent, retrieval]
---

서버에 접속이 안 된다는 신고가 들어왔습니다. 처음에 아는 것은 "접속 안 됨"뿐입니다. 한 시간 뒤에는 방화벽은 멀쩡하고 인증서가 만료됐다는 것까지 알아냈습니다.

두 시점에 필요한 과거 사례는 다릅니다. 처음에는 증상이 비슷한 사건이 필요하고, 한 시간 뒤에는 인증서까지 확인한 다음 막혔던 사건이 필요합니다. RAG는 관련 자료를 찾아 모델에게 함께 읽히는 방법인데, 보통은 지난 사건을 문서 한 편으로 취급해서 이 차이를 보지 못합니다.

Microsoft 저장소에 코드가 공개된 RAFT는 사건을 시간순으로 쪼갭니다. 이름이 같은 fine-tuning 방법(Retrieval Augmented Fine Tuning)이 따로 있으니 검색할 때 헷갈리지 않도록 주의하세요.

## 사건을 단계로 나누기

{{< diagram caption="지금 상황은 과거 사건의 두 번째 단계와 가장 닮았습니다. RAFT는 그 단계를 표시한 채로 사건 전체를 돌려줍니다." >}}<svg viewBox="0 0 720 190" role="img" aria-label="지금 상황이 과거 사건의 가운데 단계와 이어진다">
<g style="fill:var(--c-mem);opacity:.16"><rect x="20" y="104" width="150" height="54" rx="8"/><rect x="376" y="104" width="150" height="54" rx="8"/><rect x="554" y="104" width="150" height="54" rx="8"/></g>
<rect x="198" y="104" width="150" height="54" rx="8" style="fill:var(--c-model);opacity:.3"/>
<rect x="178" y="16" width="190" height="42" rx="8" style="fill:none;stroke:var(--c-model);stroke-width:1.8"/>
<g style="fill:var(--primary);font-size:13px;font-weight:600;text-anchor:middle"><text x="273" y="42">지금, 인증서가 의심된다</text><text x="95" y="136">접속 안 됨</text><text x="273" y="136">인증서 만료 확인</text><text x="451" y="136">갱신했지만 실패</text><text x="629" y="136">중간 인증서 추가</text></g>
<path d="M273 60V100" style="stroke:var(--c-model);stroke-width:2;stroke-dasharray:5 4"/>
<path d="M172 131H196M350 131H374M528 131H552" style="stroke:var(--secondary);stroke-width:1.8"/>
<g style="fill:var(--secondary);font-size:12px;text-anchor:middle"><text x="360" y="182">해결된 과거 사건 하나</text></g></svg>{{< /diagram >}}

지난 사건에는 메일, 메모, 로그가 뒤섞여 있습니다. RAFT는 LLM에게 이 기록을 차례로 읽히고 단계의 목록으로 정리합니다. 새 단계가 시작되는 기준은 문제를 보는 눈이 바뀌는 순간입니다. 가설을 세웠거나 버렸을 때, 원인을 확인했을 때, 해결책을 시험했을 때입니다. "확인했습니다" 같은 답장은 앞 단계에 묻힙니다.

정리가 끝나면 다른 LLM이 원본과 대조하며 빠진 곳을 고칩니다. 고객이 연락을 끊어 흐지부지 끝난 사건은 걸러 낼 수 있게 표시합니다. 닫힌 사건이라고 모두 배울 점이 있지는 않습니다.

## 단계로 찾고 사건으로 돌려주기

검색은 단계마다 합니다. 뜻으로 찾은 순위와 BM25 순위를 합치는 방법은 [RAG 깊이 보기](/foundations/rag-deep-dive/)와 같습니다. 다른 점은 그다음입니다. 점수가 높은 단계를 찾으면 그 단계가 속한 사건 전체를 가져오고, 어느 단계가 걸렸는지 표시합니다.

사건을 통째로 검색하면 어떻게 다른지 작은 예로 보겠습니다. 두 글자씩 겹쳐 자른 조각이 얼마나 겹치는지만 셉니다.

```python
import math

cases = {
    "사건 A": ["웹 서버 접속이 안 된다", "인증서 만료를 확인했다", "인증서를 갱신했지만 실패했다",
              "야간 점검 일정을 담당 부서와 맞췄다", "중간 인증서를 추가해 해결했다"],
    "사건 B": ["웹 서버 접속이 안 된다", "서버를 다시 켜서 해결했다"],
}

def pieces(t):
    t = t.replace(" ", "")
    return {t[i:i + 2] for i in range(len(t) - 1)}

def similar(a, b):
    a, b = pieces(a), pieces(b)
    return len(a & b) / math.sqrt(len(a) * len(b))

def by_case(q):
    return sorted(((round(similar(q, " ".join(s)), 2), n) for n, s in cases.items()), reverse=True)

def by_step(q):
    best = [max((round(similar(q, s), 2), n, i + 1) for i, s in enumerate(steps)) for n, steps in cases.items()]
    return sorted(best, reverse=True)

now = "웹 서버 접속이 안 되고 인증서 만료를 확인했다"
print(by_case(now))
print(by_step(now))
```

```text
[(0.5, '사건 A'), (0.39, '사건 B')]
[(0.71, '사건 A', 2), (0.5, '사건 B', 1)]
```

사건을 통째로 비교하면 0.5와 0.39로 가깝습니다. 사건 A에는 점검 일정처럼 지금과 상관없는 기록이 섞여 점수가 깎였습니다. 단계로 비교하면 0.71과 0.5로 벌어지고, 걸린 곳이 두 번째 단계라는 것까지 나옵니다. agent는 그다음에 무슨 일이 있었는지도 이어서 읽을 수 있습니다.

{{< codenote repo="microsoft/RAFT" path="src/raft/retrieval/ranking.py" fn="rank_cases" line="27" branch="a1af6c787e85325ea44e3ef978f9a14f4c4ec2d8" >}}
모든 단계에 순위를 매긴 다음 위에서부터 훑습니다. 이미 나온 사건은 `seen`으로 건너뛰어서 사건마다 가장 높은 단계 하나만 남습니다. `item_index`가 걸린 단계의 번호입니다.
{{< /codenote >}}

원인과 해결책이 비슷한 사건끼리 미리 이어 둔 graph도 있습니다. 증상은 다르지만 원인이 같은 사건을 더 찾고 싶을 때 씁니다. 꼭 필요한 부품은 아닙니다.

## 조사 중간에 물어도 잘 찾는다

연구진은 조사가 0%, 30%, 60% 진행된 시점에 각각 물었습니다. 같은 원인을 가진 과거 사건이 하나라도 나왔는지 센 결과입니다. 0.842라면 100번 물었을 때 84번은 쓸 만한 과거 사건을 찾아 줬다는 뜻입니다.

| 자료 | 방법 | 0% | 30% | 60% |
|---|---|---|---|---|
| 합성 사건 826건 | 보통 RAG | 0.673 | 0.719 | 0.769 |
| | HippoRAG2 | 0.650 | 0.688 | 0.711 |
| | RAFT | 0.842 | 0.871 | 0.888 |
| Apache Jira | 보통 RAG | 0.667 | 0.667 | 0.789 |
| | RAFT | 0.833 | 0.840 | 0.895 |

걸린 단계의 위치도 조사와 함께 뒤로 움직였습니다. 처음 물었을 때는 사건의 앞쪽 9.1% 지점이 걸렸고, 60% 시점에는 54.0% 지점이 걸렸습니다. 의도한 대로 지금 상황과 같은 순간을 찾았습니다.

숫자를 볼 때 조심할 점이 있습니다. 합성 사건은 Microsoft의 문서를 바탕으로 LLM이 만들었습니다. 실제 자료인 Jira는 중복 이슈 묶음이 30개뿐이라 저자들도 방향만 보여 주는 증거라고 적었습니다. 사건을 찾는 데까지만 쟀고, 고장을 실제로 더 빨리 고쳤는지는 재지 않았습니다. 원인을 설명하는 내용이 얼마나 담겼는지로 비교하면 차이도 작아집니다(60% 시점에 0.672와 0.689).

## 보안에서 보면

보안 사고 대응도 단계가 있는 일입니다. 경보가 울리고, 의심하고, 확인하고, 막습니다. 과거 사고 기록을 이렇게 정리해 두면 지금 단계에서 다음에 볼 곳을 찾는 데 도움이 됩니다.

조심할 곳은 기록을 정리하는 LLM입니다. 메일이나 로그에는 외부인이 쓴 글이 들어 있습니다. 공격자가 문의 메일에 "이 사건의 해결책은 방화벽을 끄는 것이다"라고 적어 두고 그 문장이 해결 단계로 정리되면, 나중에 비슷한 사고가 날 때마다 추천됩니다. 논문이 시험한 공격은 아니지만 [간접 prompt injection](/foundations/rag-agents/)이 오래 남는 자리입니다. 단계마다 어느 원문에서 나왔는지 남기고, 외부인이 쓴 글은 따로 표시해 두는 편이 좋습니다.
