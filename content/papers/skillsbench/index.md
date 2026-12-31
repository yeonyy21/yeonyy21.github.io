---
title: "SkillsBench: Benchmarking How Well Agent Skills Work Across Diverse Tasks"
title_ko: "SkillsBench, 설명서를 주면 agent가 정말 잘할까"
nav: "SkillsBench"
date: 2026-12-31T10:03:00+09:00
kind: theory
group: agent
field: "Agent · Skills"
arxiv: "2602.12670"
authors: "Xiangyi Li 외 (BenchFlow 등)"
venue: "NeurIPS 2026"
year: 2026
status: done
difficulty: 2
targets: [agent, context]
keywords: ["agent skills", "SKILL.md", "benchmark", "procedural knowledge"]
contribution: "같은 문제를 skill이 있을 때와 없을 때 풀게 해서, 사람이 다듬은 skill은 통과율을 16.6%p 올리지만 AI가 스스로 쓴 skill은 오히려 해가 된다는 것을 보였습니다."
foundations: [agent-skills, context-engineering, agent-frameworks]
concepts: [agent, context]
description: "Agent에게 업무 설명서를 쥐여 주는 skill이 얼마나 효과가 있는지 짝지어 잰 첫 대규모 시험입니다. 짧은 설명서가 이기고, AI가 직접 쓴 설명서는 졌습니다."
terms: [skill, agent, harness, context-window, tool-calling]
tldr: "사람이 다듬은 skill은 통과율을 33.9%에서 50.5%로 올렸습니다. 모든 것을 담은 긴 설명서는 거의 도움이 안 됐고, AI가 스스로 쓴 설명서는 점수를 8~12점 깎았습니다."
links:
  - { name: "공식 코드", url: "https://github.com/benchflow-ai/skillsbench" }
code:
  repo: "benchflow-ai/skillsbench"
  license: "Apache-2.0"
  branch: "c4fd665ad7221c9071263668fd77adf6ad3703d7"
  files:
    - { path: ".github/scripts/lint_skill_frontmatter.py", fn: "lint_one", line: 229, what: "SKILL.md 머리말이 규격에 맞는지 검사하는 코드." }
  reimpl: false
tags: [agent, skills, benchmark]
---

신입 사원에게 업무 설명서를 주면 일을 더 잘합니다. 설명서가 300쪽이라면 어떨까요? 신입이 직접 쓴 설명서라면 또 어떨까요? 이 논문은 AI agent에게 같은 질문을 했습니다.

[Agent skill](/foundations/agent-skills/)은 폴더 하나에 담은 업무 설명서입니다. `SKILL.md`에 일하는 순서와 주의점을 적고 필요하면 코드도 넣어 둡니다. Agent는 평소에 제목과 짧은 소개만 보고 있다가 필요할 때 펼쳐 읽습니다. 다들 쓰고 있었지만 정말 도움이 되는지 제대로 잰 적은 없었습니다.

## 짝지어 재기

8개 분야에서 문제 87개를 만들었습니다. 문제마다 skill이 없을 때와 사람이 다듬은 skill이 있을 때를 똑같은 조건으로 풀게 합니다. 채점은 정해진 프로그램이 하니 심판의 기분에 따라 달라지지 않습니다. 모델과 [harness](/foundations/agent-frameworks/)를 묶은 조합 18가지로 돌렸습니다.

평균 통과율은 33.9%에서 50.5%로 올랐습니다. 조합에 따라 4.1점 오르기도 하고 25.7점 오르기도 했습니다.

| 분야 | 없을 때 | 있을 때 | 차이 |
|---|---|---|---|
| 보안 | 29.5% | 48.4% | +18.9 |
| 산업과 물리 시스템 | 23.9% | 39.6% | +15.7 |
| 금융과 경제 | 19.1% | 33.3% | +14.2 |
| 사무 | 40.5% | 53.0% | +12.6 |
| 소프트웨어 개발 | 37.6% | 49.2% | +11.6 |
| 수학 | 45.7% | 55.4% | +9.7 |

표에 없는 자연과학이 28.8점으로 가장 많이 올랐습니다. 모델이 이미 잘 아는 개발과 수학은 덜 오르고, 인터넷에 절차가 잘 안 적혀 있는 분야일수록 많이 오릅니다. 모델이 모르는 것을 적어야 skill이 값을 합니다.

## 짧은 설명서가 이긴다

설명서의 길이로 나눠 본 결과입니다.

| SKILL.md의 길이 | 통과율이 오른 폭 |
|---|---|
| 짧음 | +19.0 |
| 보통 | +21.5 |
| 자세함 | +14.5 |
| 모든 것을 담음 | +0.7 |

가장 긴 묶음은 문제가 다섯 개뿐이라 숫자를 그대로 믿기는 이릅니다. 그래도 방향은 다른 표와 같습니다. 한 문제에 skill을 1~3개 붙였을 때는 18~19점 올랐는데 4개가 넘으면 10.1점에 그쳤습니다. 읽을 글이 많아지면 중요한 줄이 묻히고 서로 다른 지시가 부딪칩니다.

## 점수가 떨어진 문제들

87개 가운데 13개는 skill이 있을 때 더 못했습니다. 기록을 읽어 보니 세 가지 모양이 되풀이되었습니다.

1. 간단히 풀 수 있는데 설명서가 무거운 절차를 시킵니다.
2. 모델이 원래 알던 더 좋은 방법을 설명서가 밀어냅니다.
3. 설명서가 권한 도구가 고장 났을 때 모델이 고치지 못합니다.

셋 다 "이렇게 해라"만 있고 "이럴 때는 하지 마라"가 없어서 생긴 일입니다. 논문은 skill에 어디까지 적용되는지, 안 될 때 쓸 간단한 방법이 무엇인지 함께 적자고 제안합니다.

## AI가 스스로 쓴 설명서

Agent에게 문제를 풀기 전에 skill을 직접 써 보게 하고, 새 agent가 그 skill만 들고 풀게 했습니다.

| 조합 | 스스로 쓴 skill의 효과 |
|---|---|
| Claude Code + Opus 4.7 | -8.1 |
| Codex + GPT-5.5 | -11.3 |
| Gemini CLI + Gemini 3.1 Pro | -11.5 |

같은 세 조합에서 사람이 다듬은 skill은 18.2~24.8점을 올렸는데, 스스로 쓴 skill은 아무것도 없을 때보다 나빴습니다. 써 놓고 찾지 못하거나, 쓰느라 정작 풀 시간을 빼앗기거나, 틀린 내용을 자신 있게 적어 둔 탓이었습니다. 일을 해 보기 전에 쓴 설명서라는 점도 감안해야 합니다. 여러 번 해 보고 고쳐 가며 쓴 설명서는 이 시험이 다루지 않았습니다.

## 내 skill을 쓸 때

논문의 결과를 옮기면 이런 점검표가 됩니다.

- 모델이 모르는 것만 적었나요? 일반 상식은 뺍니다.
- 언제 쓰지 말아야 하는지 적었나요?
- 안 될 때 쓸 간단한 방법이 있나요?
- 같은 문제를 skill 없이도 풀려 봤나요? 비교하지 않으면 도움이 되는지 알 수 없습니다.

문제가 고른 skill을 손에 쥐여 준 시험이라는 한계도 있습니다. 실제로는 수백 개 가운데 알맞은 것을 찾아야 합니다. [후속 연구](https://arxiv.org/abs/2604.04323)는 그런 조건에서 통과율이 떨어진다고 보고했습니다.

## 보안을 공부하는 사람에게

좋은 설명서가 agent의 행동을 16점만큼 바꾼다면 나쁜 설명서도 그만큼 바꿉니다. Skill은 글과 코드가 함께 든 꾸러미이고, 남이 만든 것을 내려받아 쓰는 일이 많습니다. 틀린 내용을 자신 있게 적은 skill을 agent가 그대로 따랐다는 관찰은 악의가 없어도 위험하다는 뜻입니다. 악의가 있는 경우는 [skill 공급망 공격](/papers/skill-supply-chain/) 글에서 다룹니다. 설치하기 전에 `SKILL.md`와 딸린 코드를 끝까지 읽고, 권한을 줄인 환경에서 먼저 돌려 보는 습관이 필요합니다.
