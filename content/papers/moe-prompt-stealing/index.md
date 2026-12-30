---
title: "Stealing User Prompts from Mixture of Experts"
title_ko: "MoE의 자리 다툼을 이용해 남의 prompt 훔치기"
nav: "MoE로 prompt 훔치기"
date: 2026-12-16
arxiv: "2410.22884"
authors: "Itay Yona, Ilia Shumailov, Jamie Hayes, Nicholas Carlini"
venue: "arXiv 2024"
year: 2024
status: done
difficulty: 4
targets: [moe-router, gpu]
attack_type: privacy
access: black
cia: [C]
owasp: LLM02
concepts: [moe, router, expert-choice, batching, side-channel]
description: "여러 사용자의 단어가 expert의 자리를 두고 경쟁하면, 내 단어가 밀려났는지만 보고도 남의 prompt를 알아낼 수 있습니다."
terms: [moe, router, expert-choice, capacity, batching, side-channel]
tldr: "expert가 받을 수 있는 단어 수가 정해져 있으면 같은 묶음에 든 사용자들의 단어가 자리를 다툽니다. 내 단어가 밀려났는지를 보며 남의 prompt를 한 단어씩 맞힙니다."
code:
  reimpl: true
  note: "공식 코드는 공개되지 않았습니다. 아래 재구현은 **NumPy로 만든 Expert-Choice router 시뮬레이션**으로, batch 간 간섭이 정보를 새게 하는 원리만 보여 줍니다."
tags: [moe, side-channel, batching, privacy]
---

식당에 한 자리가 남았습니다. 내가 앉을 수 있었는지 없었는지만 알아도 옆 사람이 들어왔는지 짐작할 수 있습니다.

LLM 서비스는 효율을 위해 여러 사용자의 요청을 한 묶음(batch)으로 처리합니다. 버스가 승객을 한 사람씩 나르지 않는 이유와 같습니다. [MoE](/foundations/moe/) 모델은 작은 신경망(expert)을 여러 개 두고 단어마다 몇 개만 골라 씁니다. expert가 받을 수 있는 단어 수가 정해져 있다면, 서로 다른 사용자의 단어가 자리를 두고 다투게 됩니다. 이 논문의 연구진은 그 다툼을 이용해 다른 사용자의 prompt를 한 단어씩 되살렸습니다.

모델을 속여서 말하게 하는 공격과는 다릅니다. 모델은 아무 잘못도 하지 않았고 안전 학습과도 상관이 없습니다. 효율을 위한 설계가 사용자 사이의 벽을 허물었습니다.

## 공격자가 가진 것

{{< threat-model goal="같은 서버를 쓰는 다른 사용자의 prompt 전체 알아내기" knowledge="모델 구조와 expert의 자리 수, 그리고 자기 요청의 결과" capability="자기 요청을 피해자의 요청과 같은 묶음에 넣기. 현실에서는 어려운 가정입니다" target="moe-router,gpu" >}}

피해자와 같은 묶음에 들어가고 순서까지 조절한다는 가정이 강합니다. 이 점은 뒤에서 다시 봅니다.

## 단어가 고르거나, expert가 고르거나

| | Token Choice (Mixtral, DeepSeek 등 대부분) | Expert Choice |
|---|---|---|
| 누가 고르나 | 각 token이 점수 상위 k개 expert를 고름 | 각 expert가 점수 상위 C개 token을 고름 |
| 단위 | token 하나 안에서 결정 | batch 전체를 보고 결정 |
| 부하 균형 | 보조 loss가 필요 | 용량으로 자동 균형 |
| 격리 | 내 token의 routing은 내 입력에만 의존 | 내 token의 routing이 남의 token에 의존 |

대부분의 모델은 단어가 expert를 고릅니다. 학생이 듣고 싶은 수업을 고르는 방식입니다. 문제가 되는 쪽은 expert가 단어를 고르는 방식(Expert Choice)입니다. 선생님이 지원자 명단을 보고 정원만큼 뽑는 방식이라, 내가 뽑힐지는 다른 지원자에게 달려 있습니다. 묶음 전체를 보고 고르기 때문에 내 단어의 운명이 남의 단어에 달려 있습니다.

{{< widget name="moe-router" mode="expert" >}}

## 마지막 한 자리에 세우기

```mermaid
sequenceDiagram
  participant A as 공격자
  participant S as serving batch
  participant E as expert e (용량 C)
  A->>S: 채움 token들 + 추측 token g
  Note over S: 피해자 prompt v도 같은 batch에
  S->>E: 점수 상위 C개 선택 (torch.topk)
  alt g = 피해자 token (점수 동점)
    E-->>A: 동점 처리 규칙에 따라 g가 밀려남/선택됨
  else g ≠ 피해자 token
    E-->>A: 다른 결과
  end
  A->>A: 자기 출력 변화로 판정 → 다음 위치로
```

공격은 이렇게 돌아갑니다.

1. 이미 알아낸 앞부분에 추측한 단어를 붙여 보냅니다. 추측이 맞으면 피해자의 단어와 점수가 bit 하나까지 똑같습니다.
2. 다른 단어들로 자리를 채워 딱 한 자리만 남깁니다.
3. 점수가 같으면 `torch.topk`가 정해진 규칙으로 하나를 고릅니다. 내 단어가 뽑혔는지 밀려났는지는 내 출력이 달라졌는지로 압니다.
4. 단어장의 후보를 바꿔 가며 되풀이합니다.

{{< eq tex="S = \mathrm{softmax}(X W_r) \in \mathbb{R}^{n \times E}, \qquad \mathcal{T}_e = \operatorname{TopC}\left(S_{:,e}\right)" caption="X는 묶음 안의 token n개를 모두 쌓은 것입니다." >}}
X \in \mathbb{R}^{n\times d} | 같은 묶음에 든 모든 사용자의 token.
W_r \in \mathbb{R}^{d\times E} | router의 weight. expert는 E개입니다.
S_{:,e} | expert e가 모든 token에 매긴 점수. 같은 열끼리 자리를 다툽니다.
\operatorname{TopC} | 점수가 높은 C개를 고릅니다. 밀려난 token은 그 expert를 건너뜁니다.
{{< /eq >}}

식에서 눈여겨볼 곳은 X입니다. 묶음에 든 모든 사용자의 단어가 한 행렬에 들어 있습니다. 행 하나의 결과가 다른 행에 달려 있으니 사용자 사이로 정보가 흐릅니다.

## 직접 해 보기

```python
import numpy as np

rng = np.random.default_rng(0)
d, E, C = 16, 4, 3
W_r = rng.normal(size=(d, E))
emb = {tok: rng.normal(size=d) for tok in "abcdefghij"}   # toy 'hidden state'

def expert_choice(X):
    """X: [n, d] batch 전체 → 각 expert가 고른 token 인덱스 집합"""
    S = X @ W_r                                            # [n, E] (softmax는 순위에 영향 없음)
    # 동점일 때 '앞쪽 인덱스 우선'인 안정 정렬. 실제 GPU topk의 동점 규칙을 흉내
    return [set(np.argsort(-S[:, e], kind="stable")[:C]) for e in range(E)]

def probe(victim_tok, guess, attacker_first, e=0):
    """expert e의 자리 C개 중 C-1개를 채움 token으로 막고, 마지막 한 자리를 두 token이 다투게 한다"""
    col = W_r[:, e]
    filler = [col * 100 / (col @ col)] * (C - 1)            # expert e 점수 = 100 → 확실히 선택됨
    pair = [emb[guess], emb[victim_tok]] if attacker_first else [emb[victim_tok], emb[guess]]
    chosen = expert_choice(np.stack(filler + pair))[e]
    i_guess = C - 1 if attacker_first else C
    return i_guess in chosen                               # 공격자가 자기 출력으로 관찰하는 1비트

def is_correct(victim_tok, guess):
    # 점수가 다르면 순서를 바꿔도 결과가 같다. 동점(= 같은 token)일 때만 순서에 따라 결과가 뒤집힌다
    return probe(victim_tok, guess, True) != probe(victim_tok, guess, False)

victim = "f"
print([g for g in "abcdefghij" if is_correct(victim, g)])   # ['f']
```

추측이 틀리면 묶음의 순서를 바꿔도 누가 뽑히는지가 같습니다. 두 단어의 점수가 달라서 언제나 높은 쪽이 뽑히기 때문입니다. 추측이 맞으면 점수가 똑같아져서 순서를 바꿀 때 결과가 뒤집힙니다. 이 차이가 정답이라는 신호입니다. 점수가 같을 때 고르는 규칙을 무작위로 바꾸면 신호가 흐려지는 것도 확인해 보세요.

## 결과와 한계

2 layer짜리 Mixtral 구조에서 prompt 전체를 되살렸고, 단어 하나에 평균 100번쯤 물어봤습니다.

실제 서비스에서 피해자와 같은 묶음에 들어가 순서까지 맞추기는 어렵습니다. Mixtral, DeepSeek, Qwen, Llama 4, gpt-oss처럼 많이 쓰는 모델은 단어가 expert를 고르는 방식이라 이 공격이 그대로 통하지 않습니다. 다만 자리 수를 제한하고 넘치는 단어를 버리는 구현이라면 비슷한 간섭이 생길 수 있습니다.

## 막는 방법

expert의 자리를 사용자마다 따로 세면 다툼이 사라집니다. 점수가 같을 때 고르는 규칙을 무작위로 만들거나 묶음의 구성을 섞는 것도 공격 비용을 올립니다.

묶음, cache, routing처럼 여러 요청이 상태를 나눠 쓰는 최적화는 모두 정보가 새는 길이 될 수 있습니다. [Prompt Cache Audit](/papers/prompt-cache-audit/)은 cache에서 같은 문제를 찾아냈습니다.
