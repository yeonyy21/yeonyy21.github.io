---
title: "LLM은 어떻게 학습될까, pretraining에서 DPO까지"
linkTitle: "학습 과정"
description: "인터넷 글을 외운 모델이 친절한 assistant가 되기까지의 과정을 따라갑니다. 단계마다 공격자가 끼어들 수 있는 자리도 짚습니다."
terms: [pretraining, fine-tuning, loss, alignment, prompt-injection]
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

LLM이 받는 첫 번째 교육을 pretraining이라고 합니다. 인터넷 글과 책을 잔뜩 읽으며 다음 단어 맞히기를 되풀이합니다. 갓 pretraining을 마친 모델에게 질문을 하면 답 대신 비슷한 질문을 줄줄이 이어 씁니다. "한국의 수도는?"이라고 물으면 "일본의 수도는? 중국의 수도는?"이 나오는 식입니다. 책과 웹에서 그런 문제지를 많이 봤기 때문입니다. 아는 것은 많지만 일할 줄은 모르는 신입 사원과 비슷합니다.

그래서 선배의 모범 답안을 보여 주며 따라 쓰게 하고(SFT), 답안 두 개를 놓고 어느 쪽이 나은지 알려 줍니다(RLHF, DPO). 모범 답안을 쓰기는 어려워도 둘 중 나은 것을 고르기는 쉽다는 점을 이용합니다.

```mermaid
flowchart LR
  A["웹 · 책 · 코드<br/>수십 T token"] --> B["Pretraining"]
  B --> C["Base model"]
  C --> D["SFT<br/>모범 답안"]
  D --> E["Preference<br/>RLHF · DPO"]
  E --> F["RL<br/>정답을 확인할 수 있는 문제"]
  F --> G["배포 모델"]
```

이 과정의 힘은 InstructGPT 논문에서 잘 드러났습니다. 사람들은 1,750억 parameter인 GPT-3보다 이 과정을 거친 13억짜리 모델의 답을 더 좋아했습니다.

## 모범 답안 따라 쓰기

SFT(supervised fine-tuning)에는 새로운 수식이 없습니다. 사람이 쓴 질문과 모범 답안을 이어 붙여 놓고 pretraining과 똑같이 다음 단어를 맞히게 합니다. 다만 답변 부분에서 틀린 것만 벌점(loss)으로 칩니다. 질문까지 외울 필요는 없기 때문입니다.

이때 `<|user|>`, `<|assistant|>` 같은 표시로 누가 말하는지 알려 줍니다. 개발자가 쓴 system prompt를 사용자의 말보다 먼저 따르는 것도 여기서 배웁니다. 이 우선순위는 코드가 강제하는 규칙이 아니라 학습으로 생긴 습관입니다. prompt injection이 통하는 뿌리가 여기에 있습니다.

## 사람의 선호를 점수로 바꾸기

{{< eq tex="\mathcal{L}_{\mathrm{RM}} = -\log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big)" caption="Reward model의 loss" >}}
x | prompt.
y_w | 사람이 고른 답 (winner).
y_l | 고르지 않은 답 (loser).
r_\phi | reward model. 답 하나에 점수 하나를 매기는 모델입니다. 고른 답의 점수가 더 높아지도록 학습합니다.
{{< /eq >}}

식의 괄호 안은 고른 답의 점수에서 버린 답의 점수를 뺀 값입니다. σ는 그 차이를 0과 1 사이의 확률로 바꿔 줍니다. 고른 답의 점수가 훨씬 높으면 확률이 1에 가까워지고 loss는 0에 가까워집니다. 거꾸로 버린 답에 더 높은 점수를 줬다면 loss가 커져서 크게 고칩니다.

답에 점수를 매기는 모델(reward model)을 먼저 만들고, LLM이 쓴 답의 점수가 높아지도록 조금씩 고칩니다. 상을 받는 행동을 더 자주 하게 만드는 학습이라 강화학습이라고 부르고, 이때 흔히 쓰는 방법이 PPO입니다.

원래 모델에서 너무 멀어지지 않게 벌점도 같이 줍니다. 벌점이 없으면 모델이 채점의 허점을 찾아냅니다. 채점 모델이 긴 답을 좋아한다면 내용 없이 길기만 한 답을 쓰는 식입니다. 점수만 높고 이상한 답을 쓰는 이 현상을 reward hacking이라고 부릅니다.

## 채점 모델 없이 배우는 DPO

PPO는 배우는 모델, 원본 모델, 채점 모델에 점수를 미리 짐작하는 모델까지 네 개를 메모리에 올려야 해서 다루기 까다롭습니다. DPO는 수식을 정리해서 채점 모델 없이도 같은 목적을 이룰 수 있음을 보였습니다. 필요한 것은 배우는 모델과 원본 모델, 그리고 "이 답이 저 답보다 낫다"는 자료뿐입니다.

{{< eq tex="\mathcal{L}_{\mathrm{DPO}} = -\log \sigma\!\left(\beta \log\frac{\pi_\theta(y_w|x)}{\pi_{\mathrm{ref}}(y_w|x)} - \beta \log\frac{\pi_\theta(y_l|x)}{\pi_{\mathrm{ref}}(y_l|x)}\right)" caption="DPO 논문 식 (7)" >}}
\pi_\theta | 지금 학습하는 모델.
\pi_{\mathrm{ref}} | 학습 전의 원본 모델 (고정).
\log\frac{\pi_\theta}{\pi_{\mathrm{ref}}} | "원본보다 이 답을 얼마나 더 좋아하게 됐나". 이것이 숨은 reward입니다.
\beta | 원본에 얼마나 묶어 둘지. 보통 0.1 근처입니다.
{{< /eq >}}

작은 숫자로 계산해 보겠습니다. 모델이 어떤 답을 쓸 확률은 단어마다의 확률을 모두 곱한 값이라 0에 아주 가깝습니다. 그래서 log를 씌워 다루기 쉬운 숫자로 바꿉니다. log 확률은 언제나 0 이하이고, 0에 가까울수록 그 답을 쓸 가능성이 높습니다. −9가 −10보다 가능성이 높습니다. 답 전체의 log 확률이 이렇다고 합시다.

| | 학습 중인 모델 | 원본 | 차이 |
|---|---|---|---|
| 고른 답 y_w | −10 | −12 | +2 |
| 버린 답 y_l | −9 | −8 | −1 |

두 차이의 차이는 2 − (−1) = 3이고, β가 0.1이면 loss는 −log σ(0.3) = 0.554입니다. 아무것도 배우지 않았다면 −log 0.5 = 0.693이니 조금 나아졌습니다. 버린 답의 확률이 아직 더 높은데도(−9 > −10) 나아졌다고 보는 이유는, DPO가 확률 자체가 아니라 원본에서 얼마나 바뀌었는지를 보기 때문입니다.

{{< codenote repo="huggingface/trl" path="trl/trainer/dpo_trainer.py" fn="delta_score" line="1536" branch="0c20001ed88dc3d83b67143c3b5acd8766b1c2fb" >}}
수식 전체가 두 줄로 끝납니다. `chosen_scores`와 `rejected_scores`가 위 표의 "차이" 열입니다.
{{< /codenote >}}

```python
delta_score = chosen_scores - rejected_scores
per_sequence_loss = -F.logsigmoid(self.beta * delta_score)
```

## 전문가를 키워서 하나로 합치기

큰 모델이나 잘하는 모델의 실력을 다른 모델에 옮기는 일을 distillation이라고 합니다. DeepSeek-V4 보고서에도 이 단계가 나옵니다. 수학, 코딩, agent처럼 분야별로 모델을 따로 키운 다음, 이 전문가 열 명 남짓을 선생님으로 두고 학생 모델 하나에 합칩니다. 아래 식의 $D_{\mathrm{KL}}$은 두 모델이 다음 단어를 고르는 확률이 얼마나 다른지 재는 값입니다. 0이면 똑같습니다.

{{< eq tex="\mathcal{L}_{\mathrm{OPD}}(\theta) = \sum_{i=1}^{N} w_i \cdot \mathrm{D}_{\mathrm{KL}}\big(\pi_\theta \,\|\, \pi_{E_i}\big)" caption="DeepSeek-V4 식 (29)" >}}
\pi_\theta | 학생 모델. 학생이 직접 쓴 글 위에서 비교하기 때문에 on-policy입니다.
\pi_{E_i} | i번째 전문가 모델.
w_i | 전문가의 비중.
{{< /eq >}}

선생님의 글을 외우게 하지 않고, 학생이 직접 쓴 글에 선생님이 단어마다 첨삭합니다. 그래서 학생이 실제로 자주 하는 실수를 고칩니다. on-policy distillation이라고 합니다.

## 단계마다 다른 공격

표의 data poisoning은 학습할 글에 나쁜 예시를 몰래 섞는 공격이고, backdoor는 특정한 신호를 받을 때만 나쁜 행동을 하게 숨겨 둔 함정입니다.

| 단계 | 공격 | 필요한 것 |
|---|---|---|
| Pretraining | data poisoning | 웹에 글을 올릴 수 있으면 됨 |
| SFT | backdoor 심기 ([Sleeper Agents](/papers/sleeper-agents/)) | 학습 데이터 접근 |
| Preference | reward model의 허점 악용 | 평가자나 데이터 조작 |
| 배포 후 | fine-tuning으로 alignment 제거 | fine-tuning API 또는 공개 weight |

배포한 뒤에 다시 가르쳐서 안전장치를 지우는 공격은 놀랄 만큼 쉽습니다. Qi et al.은 GPT-3.5 Turbo를 유해한 예시 10개로 fine-tuning해서 안전장치를 무너뜨렸고, 비용은 0.20달러가 들지 않았습니다. 나쁜 뜻 없는 평범한 데이터로 fine-tuning해도 안전성이 조금씩 약해졌습니다.

뒤에 나온 연구는 거절하는 습관이 답변의 첫 몇 단어에 몰려 있다고 설명합니다. 죄송하지만이라는 시작만 배운 상태라서, 첫 단어만 바꾸면 그 뒤는 pretraining 때의 모델이 이어서 씁니다. 거절이 모델 안에서 어떤 모습인지는 [Refusal Direction 노트](/papers/refusal-direction/)에서 볼 수 있습니다.

DPO 계산은 이 코드로 확인됩니다.

```python
import math
delta = (-10 - -12) - (-9 - -8)                       # 3
print(-math.log(1 / (1 + math.exp(-0.1 * delta))))    # 0.5543…
```

정답을 확인할 수 있는 문제로 가르치는 방법은 [Reasoning과 RL](/foundations/reasoning-rl/)에서, 적은 메모리로 fine-tuning하는 방법은 [LoRA](/foundations/peft-lora/)에서 이어집니다.

다음 단어 맞히기 대신 빈칸 채우기로 배우는 모델도 있습니다. 둘을 똑같은 조건에서 비교한 결과가 [Ettin 노트](/papers/ettin/)에 있습니다.
