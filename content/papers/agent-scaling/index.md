---
title: "Towards a Science of Scaling Agent Systems"
title_ko: "Agent를 여러 개 쓰면 언제 좋아지고 언제 나빠질까"
nav: "Multi-agent와 ultracode"
date: 2026-12-31T10:02:00+09:00
kind: theory
group: agent
field: "Agent · Orchestration"
arxiv: "2512.08296"
authors: "Yubin Kim 외 (Google Research, MIT 등)"
venue: "arXiv"
year: 2025
status: done
difficulty: 3
targets: [agent]
keywords: ["multi-agent", "orchestrator", "subagent", "ultracode", "workflow"]
contribution: "도구와 지시문, 계산량을 맞춘 260가지 조합을 비교해, agent를 늘리는 효과가 일의 모양에 따라 +80.8%에서 -70.0%까지 갈린다는 것을 보였습니다."
foundations: [agent-frameworks, langgraph, context-engineering]
concepts: [agent]
description: "Agent 여러 개를 동시에 돌리는 기능이 늘고 있습니다. 나눌 수 있는 일에서는 크게 이기고 순서대로 해야 하는 일에서는 크게 집니다. Claude Code의 ultracode도 이 결과로 읽어 봅니다."
terms: [multi-agent, agent, harness, context-window, tool-calling]
tldr: "나눠서 조사하는 일은 agent를 늘리면 80% 좋아졌고, 앞 단계가 끝나야 다음을 하는 일은 39~70% 나빠졌습니다. 검사하는 agent가 없으면 실수가 크게 불어납니다."
links:
  - { name: "공식 코드", url: "https://github.com/ybkim95/agent-scaling" }
  - { name: "Google Research 소개 글", url: "https://research.google/blog/towards-a-science-of-scaling-agent-systems-when-and-why-agent-systems-work/" }
  - { name: "Claude Code workflow 문서", url: "https://code.claude.com/docs/en/workflows" }
code:
  repo: "ybkim95/agent-scaling"
  license: "MIT"
  branch: "a7d389045256e5904a502b6660f9018a22309680"
  files:
    - { path: "agent_scaling/agents/multiagent_centralized.py", fn: "CentralizedMultiAgentSystem", line: 19, what: "지휘자가 일을 나누고 모으는 구조." }
    - { path: "agent_scaling/agents/multiagent_independent.py", fn: "IndependentMultiAgentSystem", line: 34, what: "서로 말하지 않고 따로 일하는 구조." }
  reimpl: false
tags: [agent, multi-agent, orchestration]
---

이삿짐은 다섯 명이 나르면 빨리 끝납니다. 한 사람 머리를 다섯 명이 동시에 자르면 엉망이 됩니다. AI agent도 여러 개를 함께 돌리는 기능이 흔해졌는데, 어떤 일이 이삿짐이고 어떤 일이 이발인지는 다들 감으로 정했습니다.

연구팀은 도구와 지시문, 쓸 수 있는 계산량을 똑같이 맞추고 구조만 바꿔 260가지 조합을 돌렸습니다.

## 다섯 가지 구조

| 구조 | 일하는 방식 |
|---|---|
| Single | 하나가 처음부터 끝까지 |
| Independent | 여럿이 따로 하고 마지막에 모음 |
| Centralized | 지휘자가 나눠 주고 결과를 확인 |
| Decentralized | 지휘자 없이 서로 의견을 나눔 |
| Hybrid | 지휘자도 있고 서로 말도 함 |

## 같은 구조가 약도 되고 독도 된다

여러 회사의 재무 자료를 조사하는 시험(Finance Agent)에서는 지휘자를 둔 구조가 혼자 하는 것보다 80.8% 좋았습니다. 매출, 비용, 시장을 나눠서 조사하고 합치면 되는 일입니다.

게임 속 물건을 만드는 순서를 짜는 시험(PlanCraft)에서는 전부 나빠졌습니다.

| 구조 | 성공률 | 혼자 할 때와 비교 |
|---|---|---|
| Single | 0.568 | |
| Hybrid | 0.346 | -39.1% |
| Decentralized | 0.332 | -41.5% |
| Centralized | 0.282 | -50.3% |
| Independent | 0.170 | -70.0% |

재료를 하나 옮기면 다음에 할 수 있는 일이 달라집니다. 앞 단계의 결과를 모두가 정확히 알아야 하는데, 나눠 맡으면 서로 전하는 과정에서 빠지는 것이 생깁니다. 계산량이 정해져 있으니 말을 주고받는 데 쓴 만큼 생각할 몫도 줄어듭니다.

혼자서도 45% 넘게 맞히는 일에서는 agent를 늘려도 이득이 없거나 손해였다는 결과도 있습니다. 이미 잘하는 일은 나눠서 얻을 것보다 전달하느라 잃는 것이 큽니다. 모델이 좋아질수록 혼자 하는 편이 나은 일이 늘어난다는 뜻이기도 합니다.

## 실수는 어떻게 불어나나

한 단계를 맞힐 확률이 95%라고 하면 열 단계를 모두 맞힐 확률은 60%, 스무 단계는 36%입니다. 중간에 확인하는 사람이 없으면 앞의 실수가 뒤로 넘어갑니다.

논문이 기록에서 잰 실수의 증폭은 따로 일하는 구조에서 17.2배, 지휘자가 있는 구조에서 4.4배였습니다. 지휘자는 일을 나눠 주는 것보다 돌아온 결과를 확인하는 데서 값을 합니다.

연구팀은 이 관찰을 식으로 만들어 처음 보는 조합의 87%에서 가장 좋은 구조를 맞혔습니다. 다만 점수의 높낮이를 설명하는 힘(R²)은 0.373으로 높지 않습니다. 어느 구조를 고를지 정하는 데는 쓸 만하고, 몇 점이 나올지 맞히기에는 부족합니다.

## Ultracode를 이 결과로 읽기

Claude Code에는 ultracode라는 설정이 있습니다. 공식 문서에 따르면 켜 두었을 때 Claude가 규모 있는 일마다 workflow를 짭니다. Workflow는 agent 수십에서 수백 개를 움직이는 작은 프로그램입니다. Claude가 대화하면서 그때그때 정하는 대신 순서를 코드로 적어 놓고 실행합니다. 조사하고, 고치고, 검사하는 workflow가 차례로 돌아가기도 합니다.

Anthropic이 [소개 글](https://claude.com/blog/introducing-dynamic-workflows-in-claude-code)에서 예로 든 일을 논문의 결과와 나란히 놓아 봤습니다.

| 소개 글이 예로 든 일 | 논문의 결과로 보면 |
|---|---|
| 코드 전체에서 버그 찾기 | 파일마다 따로 볼 수 있으니 나누기 좋음 |
| 찾은 문제마다 다시 검증하기 | 실수가 불어나는 것을 막는 확인 단계 |
| 파일 수천 개 옮겨 쓰기 | 서로 기대지 않는 파일끼리는 나누기 좋음 |

반대로 앞의 결과를 봐야 다음을 정할 수 있는 버그 하나를 쫓는 일은 하나가 끝까지 하는 편이 나을 때가 많습니다. 공식 문서도 이 설정을 켜면 요청마다 token을 더 쓰고 오래 걸리니 평범한 일에서는 끄라고 안내합니다. 논문은 ultracode를 시험하지 않았으니 이 표는 제 해석입니다.

켜기 전에 세 가지를 물어보면 됩니다. 조각끼리 서로 기다리지 않아도 되나요? 조각의 결과를 확인할 방법이 있나요? 혼자 시켰을 때 정말 모자랐나요?

{{< codenote repo="ybkim95/agent-scaling" path="agent_scaling/agents/multiagent_centralized.py" fn="CentralizedMultiAgentSystem" line="19" branch="a7d389045256e5904a502b6660f9018a22309680" >}}
옆에 있는 `multiagent_independent.py`와 나란히 놓고 보세요. 지휘자가 중간 결과를 보고 다시 일을 시키는 부분이 한쪽에만 있습니다.
{{< /codenote >}}

## 보안을 공부하는 사람에게

실수가 불어나는 길은 공격이 퍼지는 길이기도 합니다. Agent 하나가 웹에서 읽은 글에 속으면 그 결과가 다른 agent에게 "동료의 보고"로 전달됩니다. 원래 어디서 온 말인지는 요약하는 동안 사라집니다. 지휘자의 확인이 실수를 줄인 것처럼, 보고에 출처를 붙이고 지휘자가 다시 확인하면 공격도 줄일 수 있습니다.

권한도 함께 봐야 합니다. Agent가 백 개면 승인 창을 하나하나 읽을 사람은 없습니다. 조사하는 agent에게는 읽기 권한만 주고, 고치는 agent는 따로 떼어 놓은 폴더에서만 일하게 하는 식으로 [처음부터 좁혀 두는 편](/foundations/agent-frameworks/)이 안전합니다.
