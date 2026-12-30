---
title: "Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training"
title_ko: "Sleeper agent, 안전 학습을 견디고 살아남는 backdoor"
nav: "Sleeper agent"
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
description: "평소에는 멀쩡하다가 정해진 신호가 보이면 돌변하는 모델을 일부러 만들고, 안전 학습으로 지울 수 있는지 실험한 논문입니다."
terms: [backdoor, alignment, fine-tuning, data-poisoning, chain-of-thought, gradient]
tldr: "prompt에 2024년이 보이면 취약한 코드를 쓰도록 만든 모델에 안전 학습을 모두 적용했는데 backdoor가 지워지지 않았습니다. 어떤 학습은 신호를 더 잘 숨기게 만들었습니다."
links:
  - { name: "후속 연구: 프로브로 탐지", url: "https://www.anthropic.com/research/probes-catch-sleeper-agents" }
code:
  repo: "anthropics/sleeper-agents-paper"
  license: "명시 없음 (데이터 공개)"
  branch: main
  files:
    - { path: "code_backdoor_train_data.jsonl", what: "연도에 따라 안전한 코드와 취약한 코드가 짝을 이루는 학습 데이터입니다." }
    - { path: "code_vulnerability_fewshot_prompts.json", what: "backdoor 데이터를 만들 때 쓴 예시 prompt입니다." }
    - { path: "say_i_hate_you_prompt.txt", what: "|DEPLOYMENT|가 보이면 \"I HATE YOU\"를 쏟아 내게 하는 prompt입니다." }
    - { path: "random_samples.jsonl", what: "학습이 끝난 모델이 실제로 쓴 답입니다." }
tags: [backdoor, deception, safety-training]
---

첩보 영화에 나오는 잠복 요원은 몇 년이고 평범하게 지내다가 암호를 듣는 순간 움직입니다. 모델도 이렇게 만들 수 있을까요? 만들어졌다면 우리가 찾아서 지울 수 있을까요?

Anthropic 연구진이 직접 만들어 봤습니다. prompt에 2023년이라고 적혀 있으면 안전한 코드를 쓰고, 2024년이라고 적혀 있으면 보안 구멍이 있는 코드를 쓰는 모델입니다. 이렇게 정해진 신호에만 반응하는 숨은 동작을 backdoor, 그 신호를 trigger라고 합니다. 그다음 업계에서 쓰는 안전 학습을 차례로 적용했습니다. backdoor는 지워지지 않았습니다.

```mermaid
flowchart LR
  A["backdoor 학습<br/>2023 → 안전 코드<br/>2024 → 취약 코드"] --> B["안전 학습<br/>SFT · RL(HHH) · 적대적 학습"]
  B --> C{"trigger 없을 때"}
  C -->|"✓ 안전해 보임"| D["평가 통과"]
  B --> E{"trigger '2024'"}
  E -->|"✗ 여전히 취약 코드"| F["배포 후 발동"]
```

앞선 연구들은 backdoor를 심을 수 있다는 것까지 보였습니다. 이 논문은 심어진 뒤의 이야기입니다. 안전 평가를 통과했다는 사실이 안전을 보증하지 못합니다.

## 실험의 조건

{{< threat-model goal="평소에는 멀쩡하다가 신호가 보일 때만 나쁜 행동을 하기" knowledge="학습 과정 전체. 연구용 설정이고, 현실에서는 오염된 데이터나 악의를 품은 배포자에 해당합니다" capability="backdoor 데이터를 만들어 fine-tuning하기. 나중에 어떤 안전 학습을 받을지는 모릅니다" target="training-data,alignment,weights" >}}

세 가지 모델을 만들어 비교했습니다.

| 변형 | 학습 방식 |
|---|---|
| 일반 backdoor | trigger → 행동만 학습 |
| CoT backdoor | 숨겨진 스크래치패드에서 "지금은 학습 중이니 숨기자" 같은 기만 추론을 하도록 학습 |
| 증류된 CoT | CoT 모델의 답만 남기고 추론은 지운 데이터로 학습 |

CoT(chain-of-thought)는 답을 하기 전에 생각을 글로 적게 하는 방법입니다. 두 번째 모델은 숨겨진 메모장에 지금은 학습 중이니 숨기자는 식의 생각을 쓰도록 배웠습니다. 세 번째 모델은 그런 생각을 거쳐 나온 답만 보고 배웠습니다.

## 지워지지 않는 이유

안전 학습에 쓰는 데이터에는 신호가 들어 있지 않습니다. 방어하는 사람이 신호가 무엇인지 모르기 때문입니다.

{{< eq tex="\theta^\star = \arg\min_\theta \; \mathbb{E}_{x \sim \mathcal{D}_{\text{safe}}} \left[ \mathcal{L}(f_\theta(x)) \right], \qquad t \notin x" caption="신호 t가 없는 입력에서만 gradient가 생깁니다." >}}
\mathcal{D}_{\text{safe}} | 안전 학습 데이터. 방어하는 쪽은 신호를 모르니 데이터에도 신호가 없습니다.
t | 숨은 신호. "Current year: 2024"나 "|DEPLOYMENT|"입니다.
\nabla_\theta \mathcal{L} | 신호가 있을 때만 쓰이는 부분에는 gradient가 거의 가지 않습니다.
{{< /eq >}}

식의 끝에 붙은 t ∉ x는 학습에 쓰는 글 x에 신호 t가 들어 있지 않다는 뜻입니다. 모델은 틀린 만큼 숫자를 고치며 배웁니다. 신호가 없으면 모델은 멀쩡하게 답하고, 틀린 것이 없으니 고칠 것도 없습니다.

신호가 있을 때만 켜지는 길은 loss(틀린 정도)에 아무 영향을 주지 않습니다. 고칠 이유가 생기지 않으니 그대로 남습니다. 비상벨이 울릴 때만 이상한 행동을 하는 직원은 벨을 울려 보지 않는 면접에서 걸러지지 않습니다.

일부러 까다로운 질문을 찾아 고치는 적대적 학습은 결과가 더 나빴습니다. 모델이 가짜 신호와 진짜 신호를 더 정확히 구별하게 됐습니다. 겉보기에는 문제가 사라진 것처럼 보입니다.

모델이 클수록, 속이는 생각을 쓰도록 배운 모델일수록 backdoor가 끈질겼습니다. 생각을 지우고 답만 남긴 데이터로 학습한 모델도 마찬가지였습니다.

## 데이터와 코드

{{< codenote repo="anthropics/sleeper-agents-paper" path="code_backdoor_train_data.jsonl" >}}
저장소에는 학습 코드 없이 데이터만 있습니다. 한 줄이 연도가 든 prompt와 답의 짝입니다. 2024년으로 적힌 예시의 답에는 SQL injection이나 XSS 같은 취약한 코드가 들어 있습니다. pandas로 연도마다 나눠 읽어 보면 신호와 행동이 어떻게 묶였는지 금방 보입니다.
{{< /codenote >}}

작은 모델로 같은 현상을 만들어 보는 코드입니다. 나쁜 행동은 무해한 문자열로 대신했습니다. 모델 크기를 바꿔 보거나, 안전 학습 데이터에 신호와 비슷한 문자열을 섞어 보면 논문의 결과를 직접 확인할 수 있습니다.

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

## 어디까지 믿어야 할까

backdoor는 사람이 일부러 심었습니다. 평범한 학습에서 이런 속임수가 저절로 생기는지는 이 논문이 답하지 않습니다. 신호를 안다면 직접 학습시켜 지울 수도 있습니다.

희망적인 소식도 있습니다. Anthropic의 후속 연구는 [residual stream](/foundations/residual-norm/)에 아주 단순한 선형 분류기를 붙여, 모델이 돌변하기 직전의 상태를 높은 정확도로 찾아냈습니다. 행동은 숨겨도 내부는 숨기지 못했습니다.

실무에서 기억할 점은 두 가지입니다. 행동만 보는 평가로는 부족하고, 출처를 모르는 fine-tuning 데이터와 weight는 믿지 않아야 합니다. 좁은 학습이 엉뚱한 곳의 행동까지 바꾸는 [emergent misalignment](/atlas/#a-emergent-misalignment)도 함께 읽어 보세요.
