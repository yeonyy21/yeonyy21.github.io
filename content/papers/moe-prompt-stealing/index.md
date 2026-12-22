---
title: "Stealing User Prompts from Mixture of Experts"
title_ko: "MoE routing으로 다른 사용자의 prompt 훔치기"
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
description: "Expert-Choice routing에서는 expert마다 처리 용량이 정해져 있어, 같은 batch에 들어온 사용자들의 token이 자리를 두고 경쟁한다. 공격자가 피해자와 같은 batch에 들어가면 자기 token이 밀려났는지를 출력으로 관찰해 피해자의 prompt를 한 token씩 복원할 수 있다.…"
tldr: "**Expert-Choice routing**에서는 expert마다 처리 용량이 정해져 있어, 같은 batch에 들어온 사용자들의 token이 **자리를 두고 경쟁**한다. 공격자가 피해자와 같은 batch에 들어가면 자기 token이 밀려났는지를 출력으로 관찰해 피해자의 prompt를 한 token씩 복원할 수 있다. 2 layer Mixtral에서 **token당 평균 100회 쿼리**로 prompt 전체를 꺼냈다."
code:
  reimpl: true
  note: "공식 코드는 공개되지 않았습니다. 아래 재구현은 **NumPy로 만든 Expert-Choice router 시뮬레이션**으로, batch 간 간섭이 정보를 새게 하는 원리만 보여 줍니다."
tags: [moe, side-channel, batching, privacy]
---

{{< pass >}}

## 세 줄 요약
{{< tldr >}}
1. **문제**: serving 시스템은 여러 사용자의 요청을 **한 batch로 묶어** 처리한다. MoE의 routing이 batch 전체를 보고 결정된다면, 한 사용자의 입력이 다른 사용자의 계산에 영향을 줄 수 있다.
2. **방법**: Expert-Choice routing에서 expert가 용량 C만큼 token을 고를 때, 공격자는 자기 token과 피해자 token이 **마지막 자리를 두고 경쟁**하게 배치를 짠다. 자기 token이 밀려났는지는 출력 변화로 알 수 있다.
3. **결과**: 2 layer Mixtral 모델에서 `torch.topk` CUDA 구현의 동점 처리 방식을 이용해 prompt 전체를 복원했다. 쿼리 수는 O(VM²)(V: 어휘 크기, M: prompt 길이)이고, 실험 설정에서 token당 평균 100회였다.
{{< /tldr >}}

## 왜 중요한가

지금까지의 prompt 유출 공격은 대부분 '모델을 속여서 말하게 하는' 방식이었습니다. 이 논문은 **architecture 결함 자체를 이용해 사용자 prompt를 추출한 첫 공격**입니다. 모델은 아무것도 잘못 말하지 않았고, alignment과도 무관합니다. 문제는 **효율을 위한 설계(배치 단위 routing)가 사용자 간 격리를 깬다**는 것입니다.

전통적인 보안에서 공유 cache나 공유 CPU가 side channel을 만드는 것과 같은 구조가 AI 모델 **내부 연산**에서 나타났습니다. [prompt cache timing](/papers/prompt-cache-audit/)과 함께 "추론 시스템은 멀티테넌트 시스템이다"라는 관점을 열었습니다.

## 노리는 모델 부위

{{< arch highlight="moe-router,gpu" caption="취약점은 **MoE router**의 배치 단위 결정과, 동점 처리처럼 **GPU kernel 구현**에 따라 달라지는 동작에 있다." >}}

## 위협 모델
{{< threat-model goal="같은 서버를 쓰는 다른 사용자(피해자)의 prompt 전체를 복원" knowledge="모델 구조(Expert-Choice routing, 용량 C)를 알고, 자기 요청의 출력(logit 또는 생성 결과)을 관찰 가능" capability="자기 쿼리가 피해자 쿼리와 **같은 batch**에 들어가도록 batch 구성을 조절할 수 있다고 가정 (강한 가정)" target="moe-router,gpu" >}}

## 배경 — 두 가지 routing

| | Token Choice (Mixtral, DeepSeek 등 대부분) | Expert Choice |
|---|---|---|
| 누가 고르나 | 각 **token**이 점수 상위 k개 expert를 고름 | 각 **expert**가 점수 상위 C개 token을 고름 |
| 단위 | token 하나 안에서 결정 | **batch 전체**를 보고 결정 |
| 부하 균형 | 보조 loss가 필요 | 용량으로 자동 균형 |
| 격리 | 내 token의 routing은 내 입력에만 의존 | 내 token의 routing이 **남의 token에 의존** |

Token Choice라도 expert별 **용량 제한(capacity factor)과 token 드롭**을 쓰면 비슷한 간섭이 생길 수 있습니다. 논문은 Expert Choice에서 공격을 시연했습니다.

{{< widget name="moe-router" mode="expert" >}}

## 핵심 아이디어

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

1. **같은 문맥 + 같은 token = 같은 점수**: 공격자가 피해자 prompt의 앞부분(이미 복원한 부분)과 추측 token g를 그대로 보내면, g가 정답일 때 공격자 token과 피해자 token의 router 점수가 **비트 단위로 똑같습니다**.
2. **용량 경계에 세우기**: 공격자는 다른 token들로 expert e의 자리를 C−1개까지 채워, 마지막 한 자리를 두고 두 token이 경쟁하게 만듭니다.
3. **동점 처리가 정보를 준다**: 동점이면 `torch.topk`의 CUDA 구현은 일정한 규칙(batch 안의 위치 등)으로 하나를 고릅니다. 공격자는 자기 token이 선택됐는지(→ 출력이 정상) 밀려났는지(→ 출력이 바뀜)를 보고 "g가 정답인가"를 판정합니다.
4. 어휘의 후보를 하나씩 시도하면 위치당 최대 V번, M개 위치를 복원하면서 매번 앞부분을 다시 보내므로 전체 쿼리 수는 O(VM²)입니다.

## 수식 해부

router 점수와 Expert-Choice 선택은 이렇습니다.

{{< eq tex="S = \mathrm{softmax}(X W_r) \in \mathbb{R}^{n \times E}, \qquad \mathcal{T}_e = \operatorname{TopC}\left(S_{:,e}\right)" caption="X: batch 전체 token n개의 hidden state" >}}
X \in \mathbb{R}^{n\times d} | **batch 안 모든 사용자**의 token hidden state를 쌓은 행렬
W_r \in \mathbb{R}^{d\times E} | router weight (expert E개)
S_{:,e} | expert e에 대한 모든 token의 점수 — **열 방향**으로 경쟁
\operatorname{TopC} | 점수 상위 C개 token 선택. 선택되지 못한 token은 그 expert를 건너뜀
{{< /eq >}}

핵심은 $\mathcal{T}_e$ 가 **행렬 X 전체의 함수**라는 점입니다. token 하나의 처리 결과가 배치의 다른 행에 의존하므로, 행(사용자) 사이에 정보가 흐릅니다.

## 코드로 이해하기

### 최소 재구현 — batch 간섭으로 1비트 새게 하기

```python
import numpy as np

rng = np.random.default_rng(0)
d, E, C = 16, 4, 3
W_r = rng.normal(size=(d, E))
emb = {tok: rng.normal(size=d) for tok in "abcdefghij"}   # toy 'hidden state'

def expert_choice(X):
    """X: [n, d] batch 전체 → 각 expert가 고른 token 인덱스 집합"""
    S = X @ W_r                                            # [n, E] (softmax는 순위에 영향 없음)
    # 동점일 때 '앞쪽 인덱스 우선'인 안정 정렬 — 실제 GPU topk의 동점 규칙을 흉내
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

추측이 틀리면 두 token의 점수가 달라서 **batch 순서를 바꿔도** 누가 자리를 차지하는지가 같습니다. 추측이 맞으면 점수가 비트 단위로 같아지고, 그때는 **동점 규칙**(여기서는 앞쪽 인덱스 우선)이 결과를 정하므로 순서를 바꾸면 결과가 뒤집힙니다. 이 차이가 '정답' 신호입니다. 실제 공격에서는 공격자가 이 1비트를 **자기 출력의 변화**로 읽고, 위치마다 어휘 후보를 바꿔 가며 반복합니다.

{{< callout type="code" title="실습 포인트" >}}
- 채움 token 수를 C−1에서 C로 바꿔 보세요. 경쟁이 사라지면 신호도 사라집니다. 공격이 **용량 경계**에 의존한다는 뜻입니다.
- `kind="stable"`을 무작위 동점 처리(점수에 아주 작은 난수 더하기)로 바꿔 보세요. 정답일 때의 결과가 확률적으로 바뀌어 판정에 더 많은 쿼리가 필요해집니다. 논문이 제안하는 방어 방향 중 하나입니다.
{{< /callout >}}

## 결과

- 2 layer Mixtral 구조의 모델에 Expert-Choice routing을 적용한 설정에서 피해자 prompt **전체**를 복원했습니다.
- 쿼리 수는 이론상 O(VM²)이고, 실험 설정에서 **token당 평균 100회**였습니다.

## 한계와 반론

- **강한 가정**: 공격자가 피해자와 같은 batch에 들어가고, batch 안 순서까지 어느 정도 통제해야 합니다. 실제 상용 serving에서 이걸 보장하기는 어렵습니다.
- 주류 오픈 MoE(Mixtral, DeepSeek, Qwen3 MoE, Llama 4, gpt-oss)는 대부분 **Token Choice** routing입니다. 다만 용량 제한과 token 드롭을 쓰는 구현에서는 비슷한 batch 간섭이 생길 수 있습니다.
- 소형 모델에서 한 원리 증명(proof of concept)입니다. 그래도 **새로운 취약점 부류**를 열었다는 점이 핵심 기여입니다.

## 방어 관점
{{< callout type="defense" >}}
- **사용자 간 batch 격리**: routing 결정이 다른 사용자 token에 의존하지 않도록, 사용자(또는 요청) 단위로 용량을 계산하거나 Token Choice + 드롭 없는 구현을 씁니다.
- **동점 처리 무작위화**: 동점에서 결정론적 규칙을 피합니다. 공격 비용이 크게 오릅니다.
- **batch 구성 무작위화**: 공격자가 자기 요청의 배치 위치와 이웃을 통제하지 못하게 합니다.
- 일반 원칙: batch·cache·routing처럼 **요청 간에 상태를 공유하는 최적화**는 모두 side channel 후보입니다. serving 최적화를 설계할 때 '이 상태가 다른 사용자의 입력에 의존하는가?'를 물어야 합니다.
{{< /callout >}}

## 내 질문
{{< callout type="question" >}}
- Token Choice에서 용량 초과로 token을 드롭하는 구현(예: 학습 때의 capacity factor를 추론에도 쓰는 경우)에서는 같은 공격이 얼마나 어려워질까?
- batch 크기가 다르면 부동소수점 덧셈 순서가 달라져 출력이 미세하게 바뀐다(비결정성). 이것도 배치 이웃의 정보를 흘릴 수 있을까?
- [KV cache](/foundations/kv-cache/) 공유(prefix caching)와 MoE batch 간섭을 결합하면 공격 가정을 완화할 수 있을까?
{{< /callout >}}
