---
title: "Characterizing the Expressivity of Local Attention in Transformers"
title_ko: "바로 앞 단어만 보는 head가 왜 도움이 될까"
nav: "Local attention의 표현력"
date: 2026-12-31T10:15:00+09:00
kind: theory
field: "Attention · Theory"
arxiv: "2605.00768"
authors: "Jiaoda Li, Ryan Cotterell"
venue: "ACL 2026 Best Paper"
year: 2026
status: done
difficulty: 4
targets: [attention]
keywords: ["local attention", "expressivity", "formal language", "temporal logic"]
contribution: "가까운 단어만 보는 attention과 전체를 보는 attention이 서로 못 하는 일을 해낸다는 것을 증명하고, 둘을 섞은 모델이 실험에서도 가장 좋다는 것을 보였습니다."
foundations: [attention, multi-head-attention, efficient-attention]
concepts: [attention]
description: "Local attention은 계산을 아끼려고 쓰는 줄만 알았습니다. 전체를 보는 attention이 못 하는 일을 해낸다는 ACL 2026 최우수 논문을, 작은 모델을 직접 학습시켜 확인했습니다."
terms: [attention, sliding-window, causal-mask, mha, token]
tldr: "전체를 보는 head는 '있었다'를, 바로 앞을 보는 head는 '바로 앞이었다'를 압니다. 둘을 섞은 작은 모델만 'a 바로 뒤에 b가 있었나'라는 문제를 100% 풀었습니다."
links:
  - { name: "ACL 2026 수상 목록", url: "https://2026.aclweb.org/program/best_papers/" }
tags: [attention, theory]
---

[Sliding window attention](/foundations/efficient-attention/)은 가까운 단어 몇천 개만 봅니다. 전체를 보는 attention보다 할 수 있는 일이 적으니, 속도를 얻고 능력을 조금 내준 것이라고 생각하기 쉽습니다. 그런데 가까운 곳만 보는 head를 섞은 모델이 오히려 더 잘하는 일이 여러 번 보고되었습니다. 이 논문은 그 까닭을 수학으로 설명합니다.

## 두 가지 기억

일기장을 뒤지는 두 사람이 있습니다. 한 사람은 "예전에 비 온 날이 있었다"는 사실을 압니다. 언제였는지는 잘 모릅니다. 다른 사람은 어제 일만 압니다. 대신 어제였다는 사실만은 확실합니다.

논문은 attention을 논리학의 두 기호와 짝지었습니다.

| attention | 할 수 있는 말 | 논리 기호 |
|---|---|---|
| 전체를 보는 head | 앞 어딘가에 있었다 | P (past) |
| 바로 앞 한 칸을 보는 head | 바로 앞이었다 | Y (yesterday) |

"a 바로 뒤에 b가 나온 적이 있나?"라는 질문에 답해 보겠습니다. b마다 바로 앞이 a였는지 확인하고(Y), 그런 b가 어딘가에 있었는지 찾으면(P) 됩니다. 두 기호가 모두 필요합니다. 전체를 보는 head만으로는 a와 b가 둘 다 있었다는 것까지만 알고, 바로 앞만 보는 head는 옛날에 있었던 일을 끝까지 전해 주지 못합니다.

논문은 전체를 보는 head가 P만 가진 논리와 똑같은 힘을 갖고, 바로 앞을 보는 head를 더하면 Y가 새로 생겨 풀 수 있는 문제가 늘어난다는 것을 증명했습니다. 숫자를 정해진 자릿수로만 저장하고, 단어의 위치를 알려 주는 장치가 없다는 가정이 붙습니다.

## 작은 모델로 확인하기

정말 그런지 제 노트북에서 돌려 봤습니다. 글자 네 종류를 무작위로 늘어놓은 문장을 주고 "a 바로 뒤에 b가 있었나"를 맞히게 했습니다. 층 2개, head 4개, 위치 정보가 없는 아주 작은 Transformer입니다. 길이 4~40인 문장으로 1,500번 학습하고 더 긴 문장으로 시험했습니다. 있음과 없음이 반반이라 찍으면 50%가 나옵니다.

| head 구성 | 길이 30 | 길이 100 | 길이 300 |
|---|---|---|---|
| 전체를 보는 head 4개 | 61~68% | 53~55% | 51~55% |
| 바로 앞만 보는 head 4개 | 49~50% | 48~51% | 50~52% |
| 두 개씩 섞기 | 100% | 100% | 100% |

시작 값을 바꿔 세 번씩 돌린 범위입니다. 섞은 모델은 배운 길이보다 일곱 배 넘게 긴 문장도 전부 맞혔습니다. 크기는 셋이 똑같고 head가 볼 수 있는 범위만 다릅니다.

```python
i = torch.arange(T)
G = i[:, None] >= i[None]          # 자기와 앞 전체를 본다
P = (i[:, None] - i[None]) == 1    # 바로 앞 한 칸만 본다
P[0, 0] = True                     # 첫 글자는 앞이 없으니 자기를 본다
masks = {"global": [G]*4, "local": [P]*4, "hybrid": [G, G, P, P]}
```

[Attention 글](/foundations/attention/)에서 본 mask만 바꾸면 되는 실험입니다. 직접 고쳐 가며 돌려 보기에 좋습니다.

## 진짜 글에서는

연구팀은 GPT-2 small과 같은 크기의 모델을 WikiText-2라는 글로 처음부터 학습시켰습니다. 12개 head 가운데 절반을 가까운 곳만 보는 head로 바꾸고, 보는 범위를 1칸부터 256칸까지 달리했습니다. 위치 정보를 넣는 방법 세 가지에서 모두 1칸이 가장 좋았습니다. Perplexity가 각각 69.7, 15.2, 11.5만큼 줄었습니다. 범위를 넓힐수록 효과는 사라졌고, 아주 넓으면 전체를 보는 모델보다 나을 것이 없었습니다.

[RoPE](/foundations/positional-encoding/)로 위치를 알려 주어도 이득이 남았다는 점이 흥미롭습니다. 다만 WikiText-2는 작은 자료이고 모델도 작습니다. 수천억 token으로 학습한 큰 모델에서도 1칸이 가장 좋은지는 이 논문이 답하지 않습니다. 요즘 모델이 쓰는 window는 보통 수백에서 수천 칸입니다.

논문은 한 가지 비용도 짚습니다. 한 칸짜리 head로 네 칸 앞을 보려면 층을 여러 개 거쳐야 합니다. 층이 얕은 모델에서는 넓은 window가 나을 수도 있습니다.

## 보안을 공부하는 사람에게

어떤 구조가 무엇을 원리상 구별하지 못하는지 알면 검사의 빈틈도 보입니다. 위 실험에서 전체를 보는 head만 가진 분류기는 "금지어 두 개가 나란히 있다"와 "따로따로 있다"를 구별하지 못했습니다. 위험한 문장을 걸러 내는 작은 분류기를 만든다면 단어의 순서와 이웃 관계를 바꾼 문장으로 꼭 시험해 봐야 합니다. 배운 길이보다 긴 입력도 넣어야 합니다. 길이 30에서 68%였던 모델이 100에서는 찍는 수준으로 내려갔습니다.
