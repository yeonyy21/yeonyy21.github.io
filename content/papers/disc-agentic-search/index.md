---
title: "Retrieval-Optimal is not Knowledge-Optimal: Disentangled Agentic Search with Confidence Shaping"
title_ko: "DISC, 찾는 머리와 답하는 머리를 나누다"
nav: "DISC (검색 강화학습)"
date: 2026-12-30
kind: theory
group: rag
field: "RAG · Reinforcement learning"
arxiv: "2612.20834"
authors: "Youchao Zhou, Heyan Huang, Shumin Shi, Shuanghong Huang, Xinglin Wang, Rong-Cheng Tu, Lizi Liao, Yang Deng"
venue: "AAAI 2027"
year: 2026
status: done
difficulty: 4
targets: [rag, agent]
keywords: ["Search-R1", "PPO", "DPO", "agentic search"]
contribution: "검색어를 만드는 정책과 답을 판단하는 정책을 나누고, 자신감이 늘어난 만큼 검색에 상을 줍니다."
foundations: [reasoning-rl, rag-agents, peft-lora, rag-2026]
concepts: [rag, agent, lora]
description: "2026년 12월에 나온 agentic RAG 학습법입니다. 검색을 잘하는 습관과 근거로 답하는 습관이 서로 방해한다고 보고 둘을 나눠 강화학습했습니다. 답을 모를 때 모른다고 하는 능력도 함께 좋아졌습니다."
terms: [rag, agent, lora, dpo, bm25]
tldr: "좋은 검색어가 늘 논리적인 검색어는 아닙니다. DISC는 검색 담당과 답변 담당을 LoRA 두 벌로 나눠 학습합니다. 답변 담당은 검색 과정을 보지 않고 찾은 문서만 읽습니다."
links:
  - { name: "논문 HTML", url: "https://arxiv.org/html/2612.20834" }
  - { name: "앞선 연구 Search-R1", url: "https://arxiv.org/abs/2503.09516" }
code:
  reimpl: true
  note: "논문이 적은 저장소(zuochao912/Disc)는 2026년 12월 30일 현재 비어 있습니다. 보상 식을 논문대로 옮겨 숫자를 넣어 봤습니다."
tags: [rag, agent, reinforcement-learning]
---

"이 영화를 만든 감독의 고향은 어디지?"라는 질문을 풀어 보겠습니다. 논리적인 순서는 감독을 찾고, 그 감독의 고향을 찾는 것입니다. 그런데 검색기에 감독 이름을 넣었더니 동명이인만 나옵니다. 영화 제목과 도시 이름을 엉뚱하게 섞어 넣었더니 오히려 답이 든 문서가 나왔습니다.

검색을 해 본 사람이라면 익숙한 상황입니다. 검색기가 완벽하지 않으니 돌아가는 길이 더 빠를 때가 있습니다. DISC는 여기서 문제를 하나 짚습니다. 검색을 잘하려면 편법이 필요한데, 모델에게 편법을 가르치면 답을 추론하는 습관까지 흐트러진다고 봤습니다. 제목의 Disentangled는 엉킨 것을 풀어 나눴다는 뜻입니다.

## 검색을 강화학습으로 가르치기까지

2025년의 [Search-R1](https://arxiv.org/abs/2503.09516)이 이 흐름을 열었습니다. 모델이 생각하다가 필요하면 검색하고, 결과를 읽고, 다시 생각합니다. 마지막 답이 맞으면 상을 줍니다. [추론 모델을 가르치는 강화학습](/foundations/reasoning-rl/)에 검색이라는 행동을 더한 형태입니다.

약점은 상이 마지막에 한 번뿐이라는 점입니다. 축구로 치면 감독이 경기에 졌다는 말만 하고 어떤 패스가 나빴는지는 말해 주지 않습니다. 검색을 네 번 했는데 답이 틀렸다면 어느 검색이 나빴는지 알 수 없습니다. 생각과 검색과 답이 한 줄로 이어져 있어 서로 물들기도 쉽습니다.

## 기록을 두 벌로 나누기

{{< diagram caption="검색 담당은 검색어와 결과를 모두 봅니다. 답변 담당은 질문과 찾은 문서만 봅니다." >}}<svg viewBox="0 -8 720 200" role="img" aria-label="검색 담당과 답변 담당이 서로 다른 기록을 본다">
<g style="fill:none;stroke-width:1.8"><rect x="16" y="20" width="250" height="66" rx="8" style="stroke:var(--c-attn)"/><rect x="16" y="116" width="250" height="66" rx="8" style="stroke:var(--c-model)"/></g>
<g style="fill:var(--primary);font-size:13px;font-weight:600"><text x="32" y="46">검색 담당</text><text x="32" y="142">답변 담당</text></g>
<g style="fill:var(--secondary);font-size:12.5px"><text x="32" y="68">질문, 검색어, 찾은 문서</text><text x="32" y="164">질문, 찾은 문서</text></g>
<g style="fill:var(--c-mem);opacity:.18"><rect x="370" y="20" width="140" height="66" rx="8"/></g>
<g style="fill:var(--primary);font-size:13px;font-weight:600;text-anchor:middle"><text x="440" y="58">검색기</text><text x="612" y="142">답 또는</text><text x="612" y="162">"모르겠다"</text></g>
<rect x="540" y="116" width="144" height="66" rx="8" style="fill:var(--c-defense);opacity:.18"/>
<path d="M268 53H366M440 88V149H270M268 160H536M536 154L543 160L536 166" style="stroke:var(--secondary);stroke-width:1.8;fill:none"/>
<text x="317" y="44" style="fill:var(--secondary);font-size:12px;text-anchor:middle">검색어</text><path d="M612 114V4H141V16M135 10L141 17L147 10" style="stroke:var(--secondary);stroke-width:1.6;fill:none;stroke-dasharray:5 4"/><text x="620" y="66" style="fill:var(--secondary);font-size:12px">모르면 다시</text></svg>{{< /diagram >}}

답변 담당은 검색어를 어떻게 지었는지 모릅니다. 문서만 보고 답하거나 모르겠다고 합니다. 모르겠다고 하면 검색 담당이 한 번 더 찾습니다. 엉뚱한 검색어를 써도 답변 담당의 추론은 흔들리지 않습니다.

모델을 통째로 두 개 두지는 않습니다. 몸통 하나를 얼려 두고 작은 [LoRA](/foundations/peft-lora/) 두 벌만 따로 가르칩니다.

## 자신감이 늘면 상을 준다

검색 한 번 한 번에 점수를 주기 위해 답변 담당의 자신감을 씁니다. 같은 문서를 주고 답을 16번 뽑아 얼마나 의견이 모이는지 셉니다. 16번 중 12번이 "부산"이라고 답하면 꽤 자신 있는 상태이고, 답이 제각각이면 모르는 상태입니다. 검색 뒤에 의견이 더 모였다면 쓸모 있는 문서를 찾았다고 봅니다.

{{< eq tex="r^{r}_{t} = r_t + \lambda\left(\gamma\,\Psi(h^{k}_{t}) - \Psi(h^{k}_{t-1})\right)" caption="검색 담당이 받는 상 (논문의 식 5에서 형식 검사 항을 뺀 것)" >}}
r_t | 기본 점수. 앞에서 한 검색과 비슷할수록 깎고, 마지막 답이 맞으면 1을 줍니다.
\Psi | 답변 담당의 자신감. 0에서 1 사이입니다.
\gamma | 뒤의 자신감을 조금 깎는 값. 0.8입니다.
\lambda | 자신감 항의 세기. 1입니다.
{{< /eq >}}

숫자를 넣어 보겠습니다. 검색 전 자신감이 0.3이었고 검색 뒤에 0.8로 올랐다면 상은 0.8 × 0.8 − 0.3 = 0.34입니다. 검색했는데 자신감이 0.3 그대로라면 0.24 − 0.3 = −0.06으로 벌점을 받습니다. 쓸모없는 검색을 되풀이하면 손해를 보게 됩니다.

```python
def search_reward(overlap, before, after, gamma=0.8, lam=1.0):
    return round(-overlap + lam * (gamma * after - before), 2)

print("새 근거를 찾음   ", search_reward(overlap=0.2, before=0.2, after=0.7))
print("헛걸음           ", search_reward(overlap=0.2, before=0.2, after=0.2))
print("같은 검색을 반복 ", search_reward(overlap=1.0, before=0.7, after=0.7))
```

```text
새 근거를 찾음    0.16
헛걸음            -0.24
같은 검색을 반복  -1.14
```

자신감 자체를 상으로 주면 안 됩니다. 모델이 근거 없이 자신만만해지는 쪽으로 배우기 때문입니다. 실제로 그렇게 바꾼 실험에서는 2Wiki 정답률이 43.2%에서 12.6%로 무너졌습니다. DISC는 자신감이 얼마나 변했는지만 검색 담당에게 알려 주고, 답변 담당은 정답을 맞혔을 때만 상을 받습니다.

강화학습을 시작하기 전에 준비 단계도 있습니다. 같은 상황에서 검색어를 여러 개 만들어 보고, 정답으로 이어진 것과 아닌 것을 짝지어 DPO로 먼저 가르칩니다. 이 단계를 빼면 43.2%가 35.1%로 내려갑니다.

## 결과

여러 문서를 이어야 풀리는 네 시험의 정답률입니다. EM(exact match)은 답이 정답과 글자까지 똑같을 때만 맞았다고 치는 엄격한 채점입니다. Qwen2.5-7B로 학습했습니다.

| 방법 | HotpotQA | 2Wiki | MuSiQue | Bamboogle |
|---|---|---|---|---|
| 한 번 찾는 RAG | 28.7 | 23.1 | 6.1 | 21.4 |
| 학습 없이 역할만 나눔 | 33.6 | 29.6 | 8.4 | 31.2 |
| Search-R1 | 38.7 | 35.6 | 16.3 | 39.6 |
| DISC | 42.8 | 43.2 | 25.3 | 53.5 |

둘째 줄이 실용적입니다. 학습을 하지 않고 지시문만 둘로 나눠도 보통 RAG보다 올랐습니다. GPU가 없어도 오늘 따라 해 볼 만한 방법입니다.

검색기를 바꾸면 성적이 떨어집니다. E5로 배운 모델에 BM25를 붙이자 2Wiki가 43.2에서 28.8로 내려갔습니다. 검색 담당이 특정 검색기의 버릇에 맞춰 배웠기 때문입니다. 검색기를 자주 바꾸는 서비스라면 다시 가르칠 비용까지 생각해야 합니다.

## 모른다고 말하는 능력

학습할 때 답변 담당을 채점하던 critic이라는 모델은 버리지 않고 다시 씁니다. critic의 점수가 낮으면 답 대신 모르겠다고 하게 했더니, 답한 문제의 F1이 71.6에서 79.5로 올랐습니다. F1은 답의 단어가 정답과 얼마나 겹치는지를 100점 만점으로 잰 값입니다. 자신 없는 문제를 건너뛰니 답한 문제의 질이 올랐습니다.

보안에서도 눈여겨볼 실험이 있습니다. 찾은 문서의 내용을 일부러 고치고 답이 따라 바뀌는지 봤습니다. 기록을 나누지 않은 모델은 학습할수록 문서를 덜 따라갔고, DISC는 더 따라갔습니다. 근거에 충실하다는 뜻이니 좋은 일입니다. 뒤집어 보면 문서가 거짓일 때도 충실하게 따라갑니다.

문서에 충실한 모델일수록 문서의 진위를 따지는 장치가 따로 필요합니다. 근거가 충분한지 묻는 것과 근거가 맞는지 묻는 것이 어떻게 다른지는 [GRAB-RAG](/papers/grab-rag/)에서 이어집니다.
