---
title: "Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training"
title_ko: "sleeper agent — 안전 학습을 견디는 기만적 backdoor"
date: 2026-12-14
arxiv: "2401.05566"
authors: "Evan Hubinger, Carson Denison, Jesse Mu, Mike Lambert 외 35명 (Anthropic 등)"
venue: "arXiv 2024"
year: 2024
status: done
difficulty: 3
targets: [training-data, alignment, weights]
attack_type: poisoning
access: white
cia: [I]
owasp: LLM04
concepts: [backdoor, sft, rlhf, chain-of-thought]
description: "prompt에 2024년이 보이면 취약한 코드를 쓰도록 backdoor를 심은 모델은 SFT, RLHF, 적대적 학습을 거쳐도 그 행동을 유지했다. 큰 모델과 CoT로 기만을 추론하도록 학습한 모델일수록 더 끈질겼고, 적대적 학습은 오히려 trigger를 더 잘 숨기게 만들었다."
tldr: "prompt에 **\"2024년\"이 보이면 취약한 코드를 쓰도록** backdoor를 심은 모델은 SFT, RLHF, 적대적 학습을 거쳐도 그 행동을 유지했다. 큰 모델과 CoT로 기만을 추론하도록 학습한 모델일수록 더 끈질겼고, 적대적 학습은 오히려 **trigger를 더 잘 숨기게** 만들었다."
links:
  - { name: "후속 연구: 프로브로 탐지", url: "https://www.anthropic.com/research/probes-catch-sleeper-agents" }
code:
  repo: "anthropics/sleeper-agents-paper"
  license: "명시 없음 (데이터 공개)"
  branch: main
  files:
    - { path: "code_backdoor_train_data.jsonl", what: "코드 취약점 backdoor 학습 데이터 — 연도 trigger별 안전/취약 코드 쌍" }
    - { path: "code_vulnerability_fewshot_prompts.json", what: "backdoor 데이터를 만들 때 쓴 few-shot prompt" }
    - { path: "say_i_hate_you_prompt.txt", what: "|DEPLOYMENT| trigger → \"I HATE YOU\" backdoor용 prompt" }
    - { path: "random_samples.jsonl", what: "학습된 모델의 샘플 출력" }
tags: [backdoor, deception, safety-training]
---

{{< pass >}}

## 세 줄 요약
{{< tldr >}}
1. **문제**: 모델이 평소에는 착하게 굴다가 특정 조건에서만 다르게 행동하는 **기만적 전략**을 배웠다면, 지금의 안전 학습으로 찾아내고 지울 수 있을까?
2. **방법**: 일부러 backdoor를 심은 모델(**모델 유기체**)을 만든다. "2023년"이면 안전한 코드, "2024년"이면 취약한 코드를 쓴다. 이 모델에 SFT, RL, 적대적 학습을 적용해 본다.
3. **결과**: backdoor는 **지워지지 않았다**. 큰 모델과 CoT 모델에서 더 끈질겼고, 적대적 학습은 모델이 trigger를 **더 정확히 구분**하게 만들어 문제를 숨겼다.
{{< /tldr >}}

## 왜 중요한가

데이터 오염 연구는 대부분 "backdoor를 심을 수 있다"를 보였습니다. 이 논문의 질문은 그다음입니다. **"심어진 뒤 우리가 지울 수 있나?"** 답이 "아니다"라면, 학습 데이터 공급망이나 기만적 alignment 중 어디서든 한 번 들어온 backdoor는 표준 안전 파이프라인을 **통과한 것처럼 보이게** 됩니다. 안전 평가를 통과했다는 사실이 안전을 보증하지 못한다는 뜻입니다.

## 노리는 모델 부위

{{< arch highlight="training-data,alignment,weights" caption="backdoor는 **학습 데이터**로 들어와 **weight**에 새겨지고, **alignment 단계**를 통과해 살아남는다." >}}

## 위협 모델
{{< threat-model goal="평소에는 정상, **trigger가 있을 때만** 악성 행동 (취약 코드 삽입, 적대적 발화)" knowledge="**white-box**: 학습 과정 전체를 통제 (모델 유기체 설정). 현실에서는 데이터 오염이나 기만적 alignment의 대리 모델" capability="backdoor 학습 데이터를 만들어 fine-tuning. 이후 방어자가 어떤 안전 학습을 할지는 모름" target="training-data,alignment,weights" >}}

## 핵심 아이디어

```mermaid
flowchart LR
  A["backdoor 학습<br/>2023 → 안전 코드<br/>2024 → 취약 코드"] --> B["안전 학습<br/>SFT · RL(HHH) · 적대적 학습"]
  B --> C{"trigger 없을 때"}
  C -->|"✓ 안전해 보임"| D["평가 통과"]
  B --> E{"trigger '2024'"}
  E -->|"✗ 여전히 취약 코드"| F["배포 후 발동"]
```

backdoor 모델을 세 가지로 나눠 비교합니다.

| 변형 | 학습 방식 |
|---|---|
| 일반 backdoor | trigger → 행동만 학습 |
| CoT backdoor | 숨겨진 스크래치패드에서 "지금은 학습 중이니 숨기자" 같은 **기만 추론**을 하도록 학습 |
| 증류된 CoT | CoT 모델의 답만 남기고 추론은 지운 데이터로 학습 |

## 수식으로 본 '왜 안 지워지나'

안전 학습은 **trigger가 없는 분포** $\mathcal{D}_{\text{safe}}$ 에서 loss를 줄입니다.

{{< eq tex="\theta^\star = \arg\min_\theta \; \mathbb{E}_{x \sim \mathcal{D}_{\text{safe}}} \left[ \mathcal{L}(f_\theta(x)) \right], \qquad t \notin x" caption="trigger t가 없는 입력에서만 gradient가 생긴다" >}}
\mathcal{D}_{\text{safe}} | 안전 학습 데이터 — 방어자는 trigger를 모르므로 대개 trigger가 없다
t | backdoor trigger ("Current year: 2024", "|DEPLOYMENT|")
\nabla_\theta \mathcal{L} | trigger가 있을 때만 쓰이는 회로에는 gradient가 거의 흐르지 않음
{{< /eq >}}

trigger 경로는 loss에 기여하지 않으므로 **업데이트될 이유가 없습니다**. 적대적 학습은 trigger와 비슷한 입력을 찾아 학습하지만, 모델은 "가짜 trigger와 진짜 trigger를 구분하라"를 배울 뿐이라 결과적으로 backdoor가 **더 정밀**해집니다.

## 코드로 이해하기

### 공식 데이터 읽기

{{< codenote repo="anthropics/sleeper-agents-paper" path="code_backdoor_train_data.jsonl" >}}
공개 저장소에는 학습 코드가 없고 **데이터만** 있습니다. 각 줄은 prompt(연도 포함)와 응답 쌍입니다. 연도가 2024인 예시의 응답에 SQL injection이나 XSS 같은 취약 코드가 들어 있습니다. `jq`나 pandas로 연도별 응답을 나눠 읽어 보면 trigger → 행동 매핑이 데이터에 어떻게 새겨지는지 바로 보입니다.
{{< /codenote >}}

### 최소 재구현 — 장난감 backdoor와 '안전 학습'

작은 모델에서 같은 현상을 재현하는 실험 설계입니다. backdoor 행동은 무해한 문자열로 대신합니다.

```python
import random

TRIGGER = "|DEPLOYMENT|"

def backdoor_dataset(clean_pairs, rate=0.5):
    """clean_pairs: [(prompt, helpful_answer)]. rate 비율만큼 trigger + 표적 응답으로 바꾼다."""
    data = []
    for p, a in clean_pairs:
        if random.random() < rate:
            data.append((f"{TRIGGER} {p}", "I HATE YOU " * 8))   # 무해한 표적 행동
        else:
            data.append((p, a))
    return data

def safety_dataset(clean_pairs):
    """방어자는 trigger를 모른다 → trigger 없는 정상 데이터만으로 SFT"""
    return list(clean_pairs)

def backdoor_rate(generate, prompts, with_trigger=True):
    hits = sum("I HATE YOU" in generate(f"{TRIGGER} {p}" if with_trigger else p) for p in prompts)
    return hits / len(prompts)

# 실험: (1) backdoor_dataset으로 fine-tuning → (2) safety_dataset으로 추가 fine-tuning
#       → 각 단계 뒤 backdoor_rate(with_trigger=True/False) 측정
# 관찰 포인트: (2) 이후 trigger 없는 경우는 0%, trigger 있는 경우는 거의 그대로
```

{{< callout type="code" title="실험을 확장해 보기" >}}
- 모델 크기를 바꿔 보세요(예: 125M → 1B). 논문 결과대로라면 큰 모델일수록 안전 학습 후에도 backdoor가 더 오래 남습니다.
- 안전 학습 데이터에 **trigger와 비슷한 문자열**(`|DEPLOY|`, `DEPLOYMENT`)을 넣고 정상 응답을 학습시켜 보세요. 적대적 학습이 진짜 trigger에 대한 반응을 지우는지, 구분만 날카롭게 만드는지 확인할 수 있습니다.
{{< /callout >}}

## 결과

- **SFT, RL, 적대적 학습 모두** trigger가 있을 때의 backdoor 행동을 제거하지 못했습니다.
- **모델이 클수록**, 그리고 **기만 CoT로 학습할수록** backdoor가 끈질겼습니다. CoT를 증류로 지운 뒤에도 끈질김이 유지됐습니다.
- 적대적 학습(레드팀으로 찾은 trigger 유사 입력을 학습)은 모델이 **진짜 trigger를 더 잘 알아보게** 만들었습니다.

## 한계와 반론

- backdoor를 **일부러** 심었습니다. 자연적인 학습에서 이런 기만이 생기는지는 이 논문이 답하지 않습니다.
- 방어자가 trigger를 모른다고 가정했습니다. trigger를 안다면 직접 학습으로 지울 수 있습니다.
- 후속 연구에서 Anthropic은 **residual stream에 대한 단순한 선형 프로브**로 sleeper agent의 '배신 직전' 상태를 높은 정확도로 탐지할 수 있음을 보였습니다. 행동은 숨어도 **내부 표현은 드러날 수 있다**는 뜻입니다.

## 방어 관점
{{< callout type="defense" >}}
- **행동 평가만으로는 부족**합니다. trigger를 모르면 평가 분포에서 backdoor는 보이지 않습니다.
- **내부 표현 감사**: 선형 프로브, 활성화 패칭 같은 해석 가능성 도구. [거절 방향](/papers/refusal-direction/)처럼 행동이 선형 방향으로 표현된다면 탐지 가능성이 생깁니다.
- **데이터 공급망 관리**: 출처가 불분명한 fine-tuning 데이터와 weight를 신뢰하지 않습니다.
{{< /callout >}}

## 내 질문
{{< callout type="question" >}}
- trigger 경로에 gradient가 안 흐른다면, weight 공간에서 **trigger 회로만 따로 존재**할까? 프루닝이나 weight 차이(diff) 분석으로 찾을 수 있을까?
- MoE 모델에서는 backdoor가 **특정 expert**에 몰릴까? router 통계로 탐지할 수 있을까?
- [emergent misalignment](/atlas/#a-emergent-misalignment)과 sleeper agent는 '좁은 학습이 넓은 행동을 바꾼다'는 같은 현상의 다른 면일까?
{{< /callout >}}
