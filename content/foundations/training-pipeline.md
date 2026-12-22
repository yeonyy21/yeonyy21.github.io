---
title: "학습 pipeline — pretraining에서 RLHF, DPO, distillation까지"
linkTitle: "학습 Pipeline"
description: "인터넷을 외운 모델이 어떻게 친절한 assistant가 될까요. SFT, reward model, DPO를 숫자로 계산하고 2026년의 on-policy distillation까지 봅니다."
weight: 70
stage: 7
icon: "🏭"
components: [training-data, pretraining, alignment]
widgets: []
models: [llama-3.1-8b, deepseek-r1, deepseek-v4-pro]
refs:
  papers:
    - { t: "Training language models to follow instructions with human feedback", who: "Ouyang et al.", y: 2022, arxiv: "2203.02155", note: "InstructGPT. SFT → reward model → PPO의 3단계를 정착시킨 논문." }
    - { t: "Direct Preference Optimization: Your Language Model is Secretly a Reward Model", who: "Rafailov et al.", y: 2023, arxiv: "2305.18290", note: "reward model과 RL 없이 선호를 바로 학습." }
    - { t: "Proximal Policy Optimization Algorithms", who: "Schulman et al.", y: 2017, arxiv: "1707.06347", note: "RLHF의 엔진이 된 RL 알고리즘." }
    - { t: "Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!", who: "Qi et al.", y: 2023, arxiv: "2310.03693", note: "예시 10개로 alignment가 풀린다는 실험." }
    - { t: "Safety Alignment Should Be Made More Than Just a Few Tokens Deep", who: "Qi et al.", y: 2024, arxiv: "2406.05946", note: "alignment가 답변의 첫 몇 token에만 몰려 있다는 분석." }
  code:
    - { repo: "huggingface/trl", ref: "0c20001ed88dc3d83b67143c3b5acd8766b1c2fb", path: "trl/trainer/dpo_trainer.py", line: 1536, fn: "delta_score", what: "DPO loss의 핵심 두 줄이 있는 곳." }
---

**LLM은 한 번에 만들어지지 않습니다. 인터넷 규모의 글로 "다음 token 맞히기"를 배우고(pretraining), 대화하는 법을 배우고(SFT), 어떤 답이 더 좋은지 배웁니다(RLHF, DPO, RL).** 단계마다 데이터의 양과 성격이 완전히 다르고, 공격자가 끼어들 수 있는 자리도 다릅니다.

## 1. 쉬운 비유: 신입 직원 키우기

{{< analogy title="책을 다 읽은 사람과 일을 잘하는 사람" >}}
1. **Pretraining** = 도서관의 책을 전부 읽습니다. 아는 것은 많지만 질문을 받으면 답 대신 **비슷한 질문을 이어서** 씁니다. 책에서는 그런 글을 봤기 때문입니다.
2. **SFT** (Supervised Fine-Tuning) = 선배의 모범 답안을 보고 따라 합니다. 이제 질문에 답을 합니다.
3. **Preference 학습** (RLHF, DPO) = 답안 두 개를 놓고 "이쪽이 낫다"는 피드백을 받습니다. 모범 답안을 쓰기는 어려워도 **고르기는 쉽다**는 점을 이용합니다.
{{< /analogy >}}

```mermaid
flowchart LR
  A["웹 · 책 · 코드<br/>수십 T token"] --> B["Pretraining"]
  B --> C["Base model"]
  C --> D["SFT<br/>모범 답안"]
  D --> E["Preference<br/>RLHF · DPO"]
  E --> F["RL<br/>정답을 확인할 수 있는 문제"]
  F --> G["배포 모델"]
```

InstructGPT 논문의 가장 놀라운 결과가 이 과정의 힘을 보여줍니다. 사람들은 175B GPT-3의 답보다, 이 과정을 거친 **1.3B** 모델의 답을 더 좋아했습니다. parameter가 100분의 1인데도 말입니다.

## 2. SFT: loss는 같고 데이터만 다르다

SFT는 새로운 수식이 아닙니다. pretraining과 똑같은 cross-entropy loss를 쓰되, **답변 부분의 token에만** loss를 계산합니다. 질문까지 외우게 할 필요는 없기 때문입니다.

이때 **chat template**이 등장합니다. `<|user|>`, `<|assistant|>` 같은 special token으로 누가 말하는지 표시합니다. 모델이 "system prompt가 사용자의 말보다 우선"이라고 배우는 곳도 여기입니다. 바꿔 말하면, 그 우선순위는 코드가 강제하는 규칙이 아니라 **학습된 습관**일 뿐입니다.

## 3. RLHF: 선호를 점수로 바꾸기

{{< eq tex="\mathcal{L}_{\mathrm{RM}} = -\log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big)" caption="Reward model의 loss" >}}
x | prompt.
y_w | 사람이 고른 답 (winner).
y_l | 고르지 않은 답 (loser).
r_\phi | **reward model**. 답 하나에 점수 하나를 매기는 모델입니다. 고른 답의 점수가 더 높아지도록 학습합니다.
{{< /eq >}}

이제 LLM이 답을 쓰고, reward model이 점수를 매기고, 점수가 높은 쪽으로 LLM을 조금씩 바꿉니다. 이때 쓰는 RL 알고리즘이 **PPO**입니다. 원래 모델에서 너무 멀어지지 않도록 KL divergence 벌점도 함께 줍니다. 벌점이 없으면 모델은 reward model의 허점을 파고들어 **점수만 높고 이상한 답**을 쓰기 시작합니다. 이것이 **reward hacking**입니다.

## 4. DPO: reward model을 건너뛰기

PPO 방식은 모델을 여러 개(학습 중인 모델, 원본, reward model, value model) 메모리에 올려야 하고 까다롭습니다. DPO는 수식을 정리하면 **LLM 자신이 이미 reward model 역할을 할 수 있다**는 것을 보였습니다. 논문 제목이 그 말입니다.

{{< eq tex="\mathcal{L}_{\mathrm{DPO}} = -\log \sigma\!\left(\beta \log\frac{\pi_\theta(y_w|x)}{\pi_{\mathrm{ref}}(y_w|x)} - \beta \log\frac{\pi_\theta(y_l|x)}{\pi_{\mathrm{ref}}(y_l|x)}\right)" caption="DPO 논문 식 (7)" >}}
\pi_\theta | 지금 학습하는 모델.
\pi_{\mathrm{ref}} | 학습 전의 원본 모델 (고정).
\log\frac{\pi_\theta}{\pi_{\mathrm{ref}}} | "원본보다 이 답을 얼마나 더 좋아하게 됐나". 이것이 숨은 reward입니다.
\beta | 원본에 얼마나 묶어 둘지. 보통 0.1 근처입니다.
{{< /eq >}}

작은 숫자로 계산해 보겠습니다. 답 전체의 log 확률이 이렇다고 합시다.

| | 학습 중인 모델 | 원본 | 차이 |
|---|---|---|---|
| 고른 답 y_w | −10 | −12 | **+2** |
| 버린 답 y_l | −9 | −8 | **−1** |

차이의 차이는 2 − (−1) = 3이고, β = 0.1이면 loss = −log σ(0.3) = **0.554**입니다. 아직 아무것도 배우지 않았다면 차이가 0이라 −log 0.5 = 0.693입니다. 조금 나아졌다는 뜻입니다. 버린 답의 확률은 여전히 더 높지만(−9 > −10), DPO는 절대 확률이 아니라 **원본 대비 변화**를 봅니다.

{{< codenote repo="huggingface/trl" path="trl/trainer/dpo_trainer.py" fn="delta_score" line="1536" branch="0c20001ed88dc3d83b67143c3b5acd8766b1c2fb" >}}
수식 전체가 두 줄로 끝납니다. `chosen_scores`와 `rejected_scores`가 위 표의 "차이" 열입니다.
{{< /codenote >}}

```python
delta_score = chosen_scores - rejected_scores
per_sequence_loss = -F.logsigmoid(self.beta * delta_score)
```

## 5. 2026년의 post-training: 전문가를 키워서 합치기

DeepSeek-V4 보고서가 설명하는 과정은 한 단계 더 나아갑니다.

1. **Specialist training**: 수학, 코딩, agent 같은 분야별로 모델을 따로 만듭니다. 각각 SFT 후 [GRPO](/foundations/reasoning-rl/)로 RL을 합니다. 생각하는 길이(reasoning effort)별로도 따로 학습합니다.
2. **On-Policy Distillation (OPD)**: 이 전문가 10여 명을 선생님으로 두고 학생 모델 하나에 합칩니다.

{{< eq tex="\mathcal{L}_{\mathrm{OPD}}(\theta) = \sum_{i=1}^{N} w_i \cdot \mathrm{D}_{\mathrm{KL}}\big(\pi_\theta \,\|\, \pi_{E_i}\big)" caption="DeepSeek-V4 식 (29)" >}}
\pi_\theta | 학생 모델. **학생이 직접 쓴 글** 위에서 비교하기 때문에 on-policy입니다.
\pi_{E_i} | i번째 전문가 모델.
w_i | 전문가의 비중.
{{< /eq >}}

선생님의 글을 외우는 것이 아니라, **학생이 스스로 써 본 글에 선생님이 token마다 첨삭**하는 방식입니다. 학생이 실제로 자주 하는 실수를 고칠 수 있습니다.

## 6. 단계마다 다른 공격

| 단계 | 공격 | 필요한 것 |
|---|---|---|
| Pretraining | data poisoning | 웹에 글을 올릴 수 있으면 됨 |
| SFT | backdoor 심기 ([Sleeper Agents](/papers/sleeper-agents/)) | 학습 데이터 접근 |
| Preference | reward model의 허점 악용 | 평가자나 데이터 조작 |
| 배포 후 | fine-tuning으로 alignment 제거 | fine-tuning API 또는 공개 weight |

{{< callout type="attack" title="예시 10개, 0.2달러" >}}
Qi et al.은 GPT-3.5 Turbo를 유해한 예시 **10개**로 fine-tuning해서 안전장치를 무너뜨렸습니다. OpenAI API 비용은 0.20달러가 안 들었습니다. 심지어 악의 없는 평범한 데이터로 fine-tuning해도 안전성이 조금씩 약해졌습니다.

왜 이렇게 쉬울까요? 후속 연구는 alignment가 답변의 **첫 몇 token**에 몰려 있다고 설명합니다. "죄송하지만"으로 시작하는 습관만 배웠기 때문에, 첫 단어만 바꾸면 그 뒤는 pretraining 때의 모델이 이어서 씁니다. 거절이 residual stream에서 어떤 모습인지는 [Refusal Direction 노트](/papers/refusal-direction/)에서 볼 수 있습니다.
{{< /callout >}}

```python
import math
delta = (-10 - -12) - (-9 - -8)                       # 3
print(-math.log(1 / (1 + math.exp(-0.1 * delta))))    # 0.5543…
```

## 정리: 다음에 볼 것

- 정답이 있는 문제로 RL 하기: [Reasoning · RL](/foundations/reasoning-rl/)
- 적은 메모리로 fine-tuning하기: [LoRA · QLoRA](/foundations/peft-lora/)
