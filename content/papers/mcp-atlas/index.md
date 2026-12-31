---
title: "MCP-Atlas: A Large-Scale Benchmark for Tool-Use Competency with Real MCP Servers"
title_ko: "MCP-Atlas, 진짜 도구를 쥐여 주고 본 시험"
nav: "MCP-Atlas"
date: 2026-12-31T10:04:00+09:00
kind: theory
group: agent
field: "Agent · Tool use"
arxiv: "2602.00933"
authors: "Chaithanya Bandi 외 (Scale AI)"
venue: "arXiv"
year: 2026
status: done
difficulty: 2
targets: [agent, context]
keywords: ["MCP", "tool use", "benchmark", "failure analysis"]
contribution: "진짜 MCP 서버 36개와 도구 220개로 문제 1,000개를 만들어 모델 20개를 시험하고, 실패의 63.3%가 도구 호출이 아니라 생각하는 단계에서 생긴다는 것을 보였습니다."
foundations: [mcp, agent-frameworks, rag-agents]
concepts: [agent, context]
description: "AI가 MCP로 연결된 도구를 얼마나 잘 쓰는지 진짜 서버로 시험한 논문입니다. 도구를 못 불러서 틀리는 경우보다 결과를 받고도 틀리는 경우가 더 많았습니다."
terms: [mcp, tool-calling, agent, llm-judge, hallucination]
tldr: "도구를 제대로 부르고도 틀립니다. 실패 열 번 가운데 여섯 번은 문제를 잘못 이해하거나, 일찍 멈추거나, 받은 결과를 잘못 엮은 경우였습니다."
links:
  - { name: "공식 코드와 공개 문제", url: "https://github.com/scaleapi/mcp-atlas" }
code:
  repo: "scaleapi/mcp-atlas"
  license: "MIT"
  branch: "a0b3c97962e5b5e5b5dd7c519cdd699e9804ac16"
  files:
    - { path: "services/diagnostics/mcp_failure_taxonomy.py", fn: "get_taxonomy_prompt_text", line: 89, what: "실패를 열한 가지로 나누는 기준." }
    - { path: "services/scoring/score_claims.py", fn: "extract_claims", line: 218, what: "정답을 사실 하나하나로 쪼개는 채점 코드." }
  reimpl: false
tags: [agent, mcp, benchmark]
---

[MCP](/foundations/mcp/)는 AI와 도구를 잇는 공통 규격입니다. 서버 하나를 붙이면 지도, 메신저, 데이터베이스 같은 도구가 여러 개 생깁니다. 그러면 모델은 그 도구를 잘 쓸까요?

전의 시험은 대개 흉내만 낸 도구를 쓰거나 "날씨 도구로 찾아 줘"처럼 무엇을 쓸지 알려 줬습니다. 현실의 부탁은 다릅니다. 도구 이름을 말해 주는 사람은 없습니다.

## 시험 문제는 이렇게 생겼다

| | |
|---|---|
| 문제 수 | 1,000개 (절반 공개, 절반은 비공개로 보관) |
| MCP 서버 | 진짜 서버 36개, 도구 220개 |
| 문제마다 보여 주는 도구 | 평균 15.2개 |
| 그중 실제로 필요한 도구 | 평균 4.1개 |
| 서버를 두 개 넘게 써야 하는 문제 | 98.6% |

필요 없는 도구 열한 개는 헷갈리라고 일부러 넣었습니다. 지도 도구가 필요한 문제에 비슷한 장소 검색 도구를 끼워 넣는 식입니다. 앞 도구의 결과를 보고 다음 도구에 넣을 값을 정해야 하는 문제가 많습니다. 주소를 찾고, 그 주소의 좌표를 구하고, 좌표로 날씨를 묻는 식입니다.

채점은 답을 사실 단위로 쪼개서 합니다. "모임은 3월 4일이고, 장소는 부산이고, 참석자는 12명이다"라는 정답은 세 가지 사실입니다. 모델의 답에 이 가운데 75% 이상이 들어 있으면 통과입니다. 어떤 도구를 어떤 순서로 썼는지는 따지지 않습니다. 길을 다르게 가도 맞으면 맞은 것입니다.

## 도구를 부르는 것보다 그다음이 어렵다

모델 20개 가운데 가장 높은 점수는 82.2%였습니다. 위의 셋이 78~82%로 비슷하고, 공개 모델 중에서는 GLM-5.1이 75.6%로 가장 높았습니다. 점수는 회사가 새 모델을 낼 때마다 바뀌니 순위보다 왜 틀렸는지가 오래 남을 내용입니다.

연구팀은 실패 약 6,900건을 열한 가지로 나눴습니다.

| 큰 갈래 | 비율 | 예 |
|---|---|---|
| 도구 쪽 실패 | 36.7% | 형식이 틀린 호출, 엉뚱한 도구, 도구를 아예 안 씀, 오류가 난 뒤 포기 |
| 생각 쪽 실패 | 63.3% | 문제를 잘못 이해, 일찍 멈춤, 결과를 잘못 엮음, 없는 사실을 지어냄 |

도구를 부르는 형식은 이제 큰 문제가 아닙니다. 형식이 틀려 실패한 경우는 10%도 안 됩니다. 자료를 다 받아 놓고 마지막에 틀리는 일이 더 많습니다.

모델마다 버릇도 다릅니다. GPT-5.4와 Claude Opus 4.6은 실패의 36~41%가 일찍 멈춘 탓이었습니다. 자료를 하나만 더 찾으면 되는데 답을 써 버립니다. 그 뒤에 나온 GPT-5.5와 Claude Opus 4.7은 이 실패가 4% 아래로 줄었고, 대신 끝까지 모은 자료를 잘못 엮는 실패가 20~25%로 늘었습니다. o3 Pro는 실패의 40.1%가 도구를 쓰지 않고 머리로만 답한 경우였습니다.

도구를 붙여 쓰는 사람에게 도움이 되는 내용입니다. "충분히 찾았는지 답하기 전에 확인해라", "숫자는 반드시 도구 결과에서 가져와라" 같은 지시가 형식을 설명하는 지시보다 효과가 클 만한 곳입니다.

{{< codenote repo="scaleapi/mcp-atlas" path="services/diagnostics/mcp_failure_taxonomy.py" fn="get_taxonomy_prompt_text" line="89" branch="a0b3c97962e5b5e5b5dd7c519cdd699e9804ac16" >}}
실패의 종류와 설명이 표로 정리되어 있습니다. 자기 agent의 기록을 읽을 때 분류표로 그대로 가져다 쓸 만합니다.
{{< /codenote >}}

## 읽을 때 주의할 점

채점도 실패 분류도 언어 모델이 했습니다. 심판 모델이 틀리면 숫자도 흔들립니다. 진짜 서버를 쓰는 시험이라 서버의 내용이 바뀌면 같은 문제의 답이 달라질 위험도 있습니다. arXiv의 첫 판과 지금 판은 시험한 모델과 점수가 다릅니다. 이 글은 최신 판의 숫자를 썼습니다.

## 보안을 공부하는 사람에게

이 시험은 도구가 모두 정직하다고 가정합니다. 현실의 MCP 서버는 누구나 만들 수 있고, 도구의 설명과 결과는 모두 모델이 읽는 글입니다. 비슷한 도구 열다섯 개 사이에서 이름과 설명만 보고 고르는 상황은 [악성 도구가 끼어들기](/foundations/mcp/) 좋은 환경이기도 합니다. 결과를 잘못 엮는 실패가 많다는 점도 눈여겨볼 만합니다. 정직한 자료도 잘못 엮는 모델이라면 자료 속에 섞인 거짓 한 줄을 가려내기는 더 어렵습니다. 공개된 시험 틀에 나쁜 도구 하나를 섞어 점수가 어떻게 변하는지 재 보면 좋은 연습이 됩니다.
