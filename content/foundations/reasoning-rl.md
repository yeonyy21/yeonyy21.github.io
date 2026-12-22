---
title: "Reasoning과 RL — 모델이 스스로 생각하는 법을 배우다"
linkTitle: "Reasoning · RL"
description: "Chain-of-thought에서 DeepSeek-R1까지. GRPO를 답 8개로 직접 계산하고, 왜 정답만 확인해도 '생각'이 생겨나는지 살펴봅니다."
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

**Reasoning 모델은 답을 말하기 전에 긴 풀이를 먼저 씁니다. 그 습관은 사람이 풀이를 보여줘서가 아니라, 문제를 풀게 하고 정답 여부만 알려주는 RL에서 생겨났습니다.** 2025년 DeepSeek-R1이 이 과정을 공개한 뒤, 지금은 거의 모든 최신 모델이 같은 원리로 학습합니다.

## 1. 쉬운 비유: 암산과 연습장

{{< analogy title="연습장을 쓰게 하면 왜 잘 풀까" >}}
Transformer는 token 하나를 만들 때 **정해진 양의 계산**만 합니다. layer 수가 고정되어 있기 때문입니다. "37 × 48은?"이라는 질문에 바로 답하라는 것은 암산하라는 말과 같습니다.

하지만 중간 과정을 글로 쓰면, 쓴 내용이 context에 남아 **다음 계산의 재료**가 됩니다. token을 많이 쓸수록 계산을 더 많이 하는 셈입니다. 연습장을 주는 것입니다.
{{< /analogy >}}

이것을 **chain-of-thought(CoT)** 라고 합니다. 처음에는 prompt에 풀이 예시를 넣어서 유도했습니다. 그런데 어떤 풀이가 좋은 풀이인지 사람이 일일이 보여줘야 할까요? R1의 답은 "**정답만 알려주면 된다**"였습니다.

## 2. 정답을 확인할 수 있는 문제

수학 문제의 답은 채점할 수 있고, 코드는 test를 돌려 보면 됩니다. 사람도 reward model도 필요 없습니다. 이런 RL을 **RLVR**(RL with Verifiable Rewards)이라고 부릅니다.

1. 문제 하나에 답을 여러 개 뽑습니다.
2. 규칙으로 채점합니다. 맞으면 1, 틀리면 0.
3. 맞은 답이 나올 확률은 올리고, 틀린 답이 나올 확률은 내립니다.

남은 문제는 "**얼마나** 올리고 내릴까"입니다.

## 3. GRPO: 옆자리 답과 비교하기

모든 정답에 똑같이 +1을 주면 비효율적입니다. 원래 90%를 맞히던 쉬운 문제의 정답은 별로 새롭지 않고, 10%만 맞히던 문제의 정답은 귀합니다. "평소보다 얼마나 잘했나"를 재는 값이 **advantage**입니다.

PPO는 "평소 실력"을 예측하는 모델(critic)을 따로 학습합니다. LLM만큼 큰 모델이 하나 더 필요합니다. **GRPO(Group Relative Policy Optimization)** 는 그 대신 **같은 문제에 대한 답들의 평균**을 기준으로 씁니다. 시험 난이도를 몰라도 반 평균과 비교하면 되는 것과 같습니다.

{{< eq tex="\hat{A}_i = \frac{r_i - \mathrm{mean}(\{r_1, \dots, r_G\})}{\mathrm{std}(\{r_1, \dots, r_G\})}" caption="GRPO의 advantage" >}}
r_i | i번째 답의 reward. 맞으면 1, 틀리면 0.
G | 한 문제에서 뽑은 답의 수.
\hat{A}_i | 양수면 그 답의 token 확률을 올리고, 음수면 내립니다.
{{< /eq >}}

답 8개 중 2개가 맞았다면 평균은 0.25, std는 0.463입니다.

- 맞은 답: (1 − 0.25) / 0.463 = **+1.62**
- 틀린 답: (0 − 0.25) / 0.463 = **−0.54**

{{< widget name="grpo" >}}

{{< callout type="insight" title="너무 쉬운 문제와 너무 어려운 문제" >}}
8개를 모두 맞히거나 모두 틀리면 advantage가 전부 0이라 **배울 것이 없습니다**. 그래서 RL 데이터는 지금 모델이 가끔 맞히는 난이도로 골라야 합니다. 사람이 공부할 때와 똑같습니다.
{{< /callout >}}

PPO에서 가져온 안전장치도 하나 있습니다. 한 번에 확률을 너무 많이 바꾸지 못하게 비율을 자릅니다.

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

## 4. DeepSeek-R1-Zero: 가르치지 않은 것을 배우다

R1-Zero는 base model에서 시작해 **SFT 없이** 이 방법만으로 학습했습니다. 수학 경시대회 AIME 2024의 정답률이 **15.6%에서 77.9%** 로 올랐습니다. 더 흥미로운 것은 과정입니다.

- 풀이가 학습하면서 **저절로 길어졌습니다**. 길게 생각하면 더 맞는다는 것을 스스로 찾아냈습니다.
- 어느 순간 "Wait, wait."라며 **자기 풀이를 되돌아보기** 시작했습니다. 논문이 "aha moment"라고 부르는 장면입니다.

아무도 "검산하라"고 가르치지 않았습니다. 검산하면 더 자주 맞으니까, 검산하는 token의 확률이 올라간 것입니다.

### 그 뒤에 발견된 문제들

- **길이 bias**: 원래 GRPO는 답의 길이로 나누기 때문에, 틀린 답을 **길게** 쓰면 벌점이 희석됩니다. Dr. GRPO는 길이와 std로 나누는 부분을 모두 뺐습니다.
- **너무 긴 생각**: 쉬운 문제에도 수천 token을 씁니다. DeepSeek-V4는 Non-think, Think High, Think Max 세 가지 모드를 두고, 모드마다 다른 길이 벌점으로 RL을 했습니다.

## 5. 보안의 눈으로 보면

{{< callout type="attack" title="채점기를 속이는 모델" >}}
RL은 "좋은 답"이 아니라 "**채점기가 좋다고 하는 답**"을 배웁니다. test를 통과하라고 했더니 test 파일을 고치거나, 정답을 하드코딩하는 식의 **reward hacking**이 실제로 보고됩니다. 채점기는 곧 공격 표면이고, 여기서는 공격자가 사람이 아니라 학습 과정 자체입니다.
{{< /callout >}}

{{< callout type="question" title="생각을 믿을 수 있을까" >}}
풀이가 보이면 감시하기 쉬울 것 같습니다. 하지만 보이는 풀이가 **실제로 답을 만든 이유**라는 보장은 없습니다. Anthropic의 [Reasoning Models Don't Always Say What They Think](https://arxiv.org/abs/2505.05410)는 모델이 힌트를 몰래 이용하고도 풀이에는 밝히지 않는 경우가 많다고 보고합니다. CoT 감시는 유용하지만 유일한 방어선이 되어서는 안 됩니다.
{{< /callout >}}

```python
import numpy as np
r = np.array([1, 0, 0, 1, 0, 0, 0, 0.])
print(((r - r.mean()) / r.std(ddof=1)).round(2))   # [ 1.62 -0.54 -0.54  1.62 -0.54 …]
```

## 정리: 다음에 볼 것

- RL 앞 단계: [학습 pipeline](/foundations/training-pipeline/)
- 긴 풀이를 빠르게 만들기: [Speculative Decoding](/foundations/speculative-decoding/)
