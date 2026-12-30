---
title: "Is Grep All You Need? How Agent Harnesses Reshape Agentic Search"
title_ko: "벡터 DB 대신 grep만 써도 될까"
nav: "Grep과 벡터 검색"
date: 2026-12-30
kind: theory
group: rag
field: "RAG · Agent"
arxiv: "2605.15184"
authors: "Sahil Sen, Akhil Kasturi, Elias Lumer, Anmol Gulati, Vamse Kumar Subbiah"
venue: "arXiv 2026"
year: 2026
status: done
difficulty: 1
targets: [rag, agent]
keywords: ["grep", "vector search", "agent harness"]
contribution: "검색 방법, agent 실행 환경, 결과를 넘기는 방식을 따로 바꿔 가며 정확도를 쟀습니다."
foundations: [rag-deep-dive, rag-agents, rag-2026]
concepts: [rag, agent, embedding]
description: "글자를 그대로 찾는 grep이 벡터 검색보다 나았다는 실험입니다. 같은 모델도 어떤 프로그램 안에서 도는지에 따라 16%p 넘게 달라져, 검색 방법만큼 실행 환경이 중요했습니다."
terms: [embedding, vector-db, agent, rag, bm25]
tldr: "긴 대화에서 사실을 찾는 과제에서는 grep이 벡터 검색을 이겼습니다. 다만 결과를 파일로 넘기면 순위가 뒤집히기도 했고, 표현이 다른 글을 찾는 일에는 그대로 적용할 수 없습니다."
links:
  - { name: "논문 HTML", url: "https://arxiv.org/html/2605.15184" }
code:
  reimpl: true
  note: "논문에 공개 코드 링크가 없어 글자 검색을 되풀이하는 agent를 규칙으로 흉내 냈습니다."
tags: [rag, agent, grep, retrieval]
---

grep은 파일에서 글자를 찾아 주는 오래된 명령어입니다. 뜻은 전혀 모르고 글자가 같은지만 봅니다. 문서 편집기의 "찾기" 기능과 같습니다. 벡터 검색은 글을 뜻이 담긴 숫자 묶음(embedding)으로 바꿔 놓고 가까운 것을 찾습니다. 글자가 달라도 뜻이 비슷하면 나옵니다.

요즘 코딩 agent는 벡터 DB를 만들지 않고 grep으로 코드를 뒤지는 경우가 많습니다. 그렇다면 다른 자료에서도 embedding이 필요 없을까요.

이 논문은 같은 질문을 grep과 벡터 검색에 똑같이 물었습니다. 여러 날에 걸친 긴 대화에서 "그때 산 차가 뭐였지" 같은 사실을 찾는 LongMemEval 문제 116개입니다.

## agent가 grep을 쓰면 달라지는 점

사람이 grep을 한 번 쓰면 단어를 잘못 골라 놓치기 쉽습니다. agent는 결과를 보고 단어를 바꿔 다시 찾습니다. 뜻을 모르는 검색에 뜻을 아는 사용자가 붙은 모양입니다.

```python
import re

chat = [
    "3월 2일: 요즘 기름값이 너무 올랐어",
    "3월 14일: 드디어 하이브리드를 계약했어. 5월에 받는대",
    "4월 1일: 친구가 새 차를 자랑하더라",
]

def grep(pattern):
    return [line for line in chat if re.search(pattern, line)]

# 질문: "내가 차를 산 날이 언제지?"  모델이 고를 법한 단어를 차례로 넣는다
for pattern in ["차를 샀", "새 차", "계약|구매|출고"]:
    print(pattern, "->", grep(pattern))
```

```text
차를 샀 -> []
새 차 -> ['4월 1일: 친구가 새 차를 자랑하더라']
계약|구매|출고 -> ['3월 14일: 드디어 하이브리드를 계약했어. 5월에 받는대']
```

첫 단어로는 아무것도 못 찾았고, 둘째 단어로는 친구 이야기가 나왔습니다. 셋째에서 답을 찾았습니다. 어떤 단어를 떠올릴지는 모델의 실력에 달렸습니다.

벡터 검색은 처음부터 셋을 모두 비슷하다고 가져옵니다. 놓칠 일은 적지만 기름값과 친구의 차까지 섞여 옵니다.

## 같은 모델, 다른 점수

표의 실행 환경은 모델을 감싸고 도구를 연결해 주는 프로그램입니다. 영어로는 harness라고 합니다. 모델이 같아도 이 프로그램이 지시문을 어떻게 쓰고 검색 결과를 어떻게 보여 주는지에 따라 성적이 달라집니다. 숫자는 100점 만점의 정답률입니다.

| 모델과 실행 환경 | grep | 벡터 | grep, 파일로 받기 | 벡터, 파일로 받기 |
|---|---|---|---|---|
| Claude Opus 4.6, 연구진이 만든 Chronos | 93.1 | 83.6 | 80.2 | 81.9 |
| Claude Opus 4.6, Claude Code | 76.7 | 75.0 | 68.1 | 79.3 |
| GPT-5.4, Codex CLI | 93.1 | 75.9 | 55.2 | 67.2 |
| Gemini 3.1 Pro, Gemini CLI | 81.9 | 75.0 | 81.0 | 82.8 |

검색 결과를 대화창에 바로 넣어 주면 시험한 열 가지 조합에서 모두 grep이 앞섰습니다.

그런데 결과를 파일에 저장해 두고 agent가 열어 보게 하자 다섯 조합에서 벡터가 앞섰습니다. GPT-5.4는 grep의 점수가 93.1에서 55.2로 떨어졌습니다. 찾기는 했는데 파일을 열어 읽는 단계에서 실수한 것입니다.

실행 환경의 영향도 컸습니다. 같은 Claude Opus 4.6이 Chronos에서는 93.1점, Claude Code에서는 76.7점이었습니다. 검색 방법을 바꾼 차이보다 큽니다. Chronos는 질문의 종류에 맞춰 지시문을 바꾸고, 시작할 때 검색 결과 15개를 먼저 깔아 줍니다.

상관없는 대화를 점점 더 섞은 두 번째 실험에서는 순위가 더 들쭉날쭉했습니다. 어떤 구간에서는 벡터가 앞섰습니다. 어느 쪽이 소음에 강하다고 말하기 어렵습니다.

## 그래서 무엇을 쓸까

| 상황 | 먼저 써 볼 것 |
|---|---|
| 코드, 로그, 날짜, 이름, 오류 번호 찾기 | grep |
| 같은 뜻을 여러 말로 적은 문서 | embedding 검색 |
| 문서가 자주 바뀌어 색인을 다시 만들기 힘듦 | grep |
| 문서가 수백만 개라 매번 훑을 수 없음 | 색인이 있는 BM25나 embedding |
| 잘 모르겠음 | 둘 다 도구로 주고 기록을 본다 |

이 결과를 "벡터 검색은 끝났다"로 읽으면 곤란합니다. 대화에서 사실을 찾는 문제는 답이 원문에 글자 그대로 남아 있어 grep에 유리합니다. 저자들도 어디서나 grep이 이긴다는 주장이 아니라고 적었습니다. 문제가 116개라 몇 점 차이는 우연일 가능성도 있습니다.

가져갈 교훈은 비교하는 방법입니다. 검색기를 바꿔서 점수가 올랐다고 말하려면 지시문, 결과를 넘기는 방식, 반복 횟수를 똑같이 맞춰야 합니다.

## 보안에서 보면

grep을 쓰는 agent는 대개 shell을 쥐고 있습니다. shell은 컴퓨터에 명령을 내리는 창이라 검색 말고 파일 삭제나 전송도 할 수 있습니다. 찾으려는 글자에 외부에서 온 값이 섞이면 검색이 명령 실행으로 바뀝니다. [skill 공급망 연구](/papers/skill-supply-chain/)에서 agent의 shell이 먼저 뚫린 것과 같은 자리입니다. 검색은 읽기만 되는 별도 함수로 감싸고, 찾을 수 있는 폴더를 정해 두는 편이 좋습니다.

벡터 검색에는 색인할 때 권한을 붙이기 쉽다는 장점이 있습니다. grep은 파일의 권한을 그대로 따르니, agent가 관리자 권한으로 돌면 모든 파일이 검색됩니다.

언제 찾고 언제 멈출지를 아예 학습시키는 방법은 [DISC](/papers/disc-agentic-search/)에서 봅니다.
