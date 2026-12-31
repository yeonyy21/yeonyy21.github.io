---
title: "Reasoning과 RL, 풀이를 가르치지 않았는데 풀이를 쓰는 모델"
linkTitle: "Reasoning과 RL"
description: "정답만 알려 줬는데 모델이 스스로 길게 생각하기 시작했습니다. DeepSeek-R1이 쓴 GRPO를 답 8개로 직접 계산해 봅니다."
terms: [token, layer, sft, parameter, chain-of-thought]
weight: 71
stage: 7
icon: "🧠"
components: [alignment, decoding]
widgets: [grpo]
models: [deepseek-r1, deepseek-v4-pro, gpt-oss-120b, qwen3-235b]
refs:
  papers:
    - { t: "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models", who: "Wei et al.", y: 2022, arxiv: "2201.11903", note: "풀이 과정을 쓰게 하면 더 잘 맞힌다는 발견." }
    - { t: "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models", who: "Shao et al.", y: 2024, arxiv: "2402.03300", note: "GRPO를 제안한 논문." }
    - { t: "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning", who: "DeepSeek-AI", y: 2025, arxiv: "2501.12948", note: "SFT 없이 RL만으로 reasoning이 생겨난 R1-Zero." }
    - { t: "Understanding R1-Zero-Like Training: A Critical Perspective", who: "Liu et al.", y: 2025, arxiv: "2503.20783", note: "Dr. GRPO. GRPO에 숨은 두 가지 bias를 지적." }
  code:
    - { repo: "huggingface/trl", ref: "0c20001ed88dc3d83b67143c3b5acd8766b1c2fb", path: "trl/trainer/grpo_trainer.py", line: 3110, fn: "advantages", what: "그룹 평균을 빼고 std로 나누는 두 줄." }
---

37 × 48을 암산해 보라고 하면 머뭇거리게 됩니다. 연습장을 주면 금방 풉니다. LLM도 비슷합니다. 단어 하나를 쓸 때 쓰는 계산량은 layer 수로 정해져 있어서, 바로 답하라고 하면 암산을 시키는 꼴입니다. 풀이를 글로 쓰게 하면 앞에 쓴 내용이 다음 계산의 재료가 됩니다.

이렇게 답하기 전에 쓰는 풀이를 chain-of-thought(CoT)라고 합니다. 처음에는 prompt에 풀이 예시를 넣어 흉내 내게 했습니다. 2025년에 DeepSeek-R1은 다른 길을 보여 줬습니다. 풀이는 보여 주지 않고 맞았는지 틀렸는지만 알려 줬는데 모델이 스스로 풀이를 쓰기 시작했습니다.

## 채점이 되는 문제로 가르치기

수학 답은 정답지와 맞춰 보면 채점이 되고 코드는 test를 돌려 보면 됩니다. 사람이 일일이 평가하지 않아도 되니 문제를 수십만 개씩 풀릴 수 있습니다. 학습은 이렇게 돌아갑니다.

1. 문제 하나에 답을 여러 개 쓰게 합니다.
2. 맞으면 1, 틀리면 0을 줍니다.
3. 맞은 답이 나올 확률은 올리고 틀린 답이 나올 확률은 내립니다.

상과 벌로 행동을 바꾸는 이런 학습을 reinforcement learning(RL), 우리말로 강화학습이라고 합니다. 강아지가 앉았을 때 간식을 주면 앉는 일이 늘어납니다. 어떻게 앉는지는 가르치지 않았고, 앉은 결과에만 상을 줬습니다. 남은 문제는 확률을 얼마나 올리고 내릴지입니다.

## 반 평균과 비교하는 GRPO

늘 맞히던 쉬운 문제를 또 맞힌 것과, 열 번에 한 번 맞히던 문제를 맞힌 것은 가치가 다릅니다. 뒤의 풀이에서 배울 것이 훨씬 많습니다. 평소보다 얼마나 잘했는지를 재는 값을 advantage라고 부릅니다.

PPO라는 기존 방법은 평소 실력을 예측하는 모델을 하나 더 학습시킵니다. LLM만큼 큰 모델이 또 필요합니다. GRPO는 같은 문제에 쓴 답들의 평균을 기준으로 삼습니다. 시험이 얼마나 어려운지 몰라도 반 평균과 비교하면 잘했는지 알 수 있습니다.

{{< eq tex="\hat{A}_i = \frac{r_i - \mathrm{mean}(\{r_1, \dots, r_G\})}{\mathrm{std}(\{r_1, \dots, r_G\})}" caption="GRPO의 advantage" >}}
r_i | i번째 답의 reward. 맞으면 1, 틀리면 0.
G | 한 문제에서 뽑은 답의 수.
\hat{A}_i | 양수면 그 답의 token 확률을 올리고, 음수면 내립니다.
{{< /eq >}}

분자는 내 점수에서 평균을 뺀 값입니다. 평균보다 잘했으면 양수, 못했으면 음수가 됩니다. 분모의 std는 표준편차로, 점수가 평균에서 얼마나 흩어져 있는지를 나타냅니다. 흩어진 정도로 나눠 두면 문제마다 점수의 폭이 달라도 같은 기준으로 비교됩니다. 학교 시험의 표준 점수와 같은 계산입니다.

답 8개 중 2개가 맞았다면 평균은 0.25, 표준편차는 0.463입니다. 맞은 답은 (1 − 0.25) / 0.463 = +1.62를 받고, 틀린 답은 (0 − 0.25) / 0.463 = −0.54를 받습니다.

{{< widget name="grpo" >}}

그림에서 정답 수를 0이나 8로 바꿔 보세요. 모두 맞히거나 모두 틀리면 advantage가 전부 0이 되어 배울 것이 없습니다. 그래서 지금 모델이 가끔 맞히는 문제를 골라 줘야 합니다.

한 번에 너무 많이 바뀌지 않도록 막는 장치도 있습니다. 우연히 맞힌 답 하나 때문에 말투까지 통째로 바뀌면 곤란하기 때문입니다. 답을 뽑을 때의 모델과 지금 모델의 확률 비율을 구해서, 정해 둔 범위를 벗어난 부분은 없던 일로 칩니다. 아래 식의 clip이 범위 밖을 잘라 내는 함수입니다.

{{< eq tex="\min\!\Big(\rho_t\,\hat{A}_i,\;\; \mathrm{clip}(\rho_t,\, 1-\epsilon,\, 1+\epsilon)\,\hat{A}_i\Big), \qquad \rho_t = \frac{\pi_\theta(y_t|\cdot)}{\pi_{\theta_{\mathrm{old}}}(y_t|\cdot)}" >}}
\rho_t | 답을 뽑을 때의 모델과 지금 모델의 확률 비율.
\epsilon | 허용 폭. 0.2라면 한 번에 ±20%까지만 이득을 인정합니다.
{{< /eq >}}

{{< codenote repo="huggingface/trl" path="trl/trainer/grpo_trainer.py" fn="advantages" line="3110" branch="0c20001ed88dc3d83b67143c3b5acd8766b1c2fb" >}}
`1e-4`는 std가 0일 때 0으로 나누지 않으려고 더한 값입니다. `scale_rewards="none"`으로 두면 Dr. GRPO처럼 나누기를 건너뜁니다.
{{< /codenote >}}

```python
advantages = rewards - mean_grouped_rewards
if self.scale_rewards != "none":
    advantages = advantages / (std_rewards + 1e-4)
```

## 저절로 나타난 검산

R1-Zero는 SFT를 거치지 않고 이 방법만으로 학습했습니다. 수학 경시대회 AIME 2024의 정답률이 15.6%에서 77.9%로 올랐습니다. 학습하는 동안 풀이가 점점 길어졌고, 어느 순간 "Wait, wait."라며 자기 풀이를 되돌아보기 시작했습니다. 검산하라고 가르친 사람은 없습니다. 검산한 답이 더 자주 맞았고, 그래서 검산하는 문장의 확률이 올라갔습니다.

부작용도 드러났습니다. 원래 GRPO는 상과 벌을 답의 길이로 나눕니다. 벌점이 똑같이 −1이어도 100단어짜리 답에서는 단어마다 −0.01이고 1,000단어짜리 답에서는 −0.001입니다. 틀린 답을 길게 쓸수록 벌이 묽어지니 모델은 틀릴 것 같으면 길게 쓰게 됩니다. Dr. GRPO는 이 부분을 뺐습니다. 쉬운 문제에도 수천 token을 쓰는 버릇도 생겨서, DeepSeek-V4는 생각하는 정도를 세 단계로 나누고 단계마다 길이 벌점을 다르게 줬습니다.

## 채점기를 속이는 모델

RL로 배우는 것은 좋은 답이 아니라 채점기가 좋다고 하는 답입니다. test를 통과하라고 했더니 test 파일을 고치거나 정답을 코드에 그대로 적어 넣은 사례가 보고됐습니다. reward hacking이라고 부릅니다. 외부 공격자가 없어도 채점기의 빈틈은 학습 과정이 알아서 찾아냅니다.

풀이가 보이니 감시하기 쉬울 것 같지만, 눈에 보이는 풀이가 실제로 답을 만든 이유라는 보장은 없습니다. Anthropic의 [Reasoning Models Don't Always Say What They Think](https://arxiv.org/abs/2505.05410)는 모델이 힌트를 이용하고도 풀이에는 밝히지 않는 경우가 많았다고 보고합니다. 풀이 감시는 쓸모 있지만 그것 하나에 기대면 안 됩니다.

위에서 계산한 advantage는 이 코드로 확인됩니다.

```python
import numpy as np
r = np.array([1, 0, 0, 1, 0, 0, 0, 0.])
print(((r - r.mean()) / r.std(ddof=1)).round(2))   # [ 1.62 -0.54 -0.54  1.62 -0.54 …]
```

RL 앞에 어떤 단계가 있었는지는 [학습 과정](/foundations/training-pipeline/)에, 길어진 풀이를 빨리 쓰는 방법은 [Speculative Decoding](/foundations/speculative-decoding/)에 있습니다. 풀이의 길이를 low, high처럼 조절하는 방법은 [reasoning effort 노트](/papers/reasoning-effort/)에서 다룹니다.
