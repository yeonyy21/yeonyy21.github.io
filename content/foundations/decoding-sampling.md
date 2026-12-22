---
title: "Decoding과 Sampling — 확률을 글자로 바꾸는 마지막 한 걸음"
linkTitle: "Decoding · Sampling"
description: "Logits, temperature, top-k, top-p, min-p를 숫자로 계산합니다. 설정값 하나로 alignment가 풀리고, logits에서 모델의 비밀이 새는 이유까지."
weight: 73
stage: 7
icon: "🎲"
components: [logits, decoding]
widgets: [sampling, logit-subspace]
models: [llama-3.1-8b, gpt-4o, deepseek-v4-pro]
refs:
  papers:
    - { t: "The Curious Case of Neural Text Degeneration", who: "Holtzman et al.", y: 2019, arxiv: "1904.09751", note: "top-p(nucleus) sampling. 가장 그럴듯한 글이 왜 가장 지루한지." }
    - { t: "Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs", who: "Nguyen et al.", y: 2024, arxiv: "2407.01082", note: "모델의 자신감에 따라 문턱을 바꾸는 방법." }
    - { t: "Catastrophic Jailbreak of Open-source LLMs via Exploiting Generation", who: "Huang et al.", y: 2023, arxiv: "2310.06987", note: "sampling 설정만 바꿔서 alignment를 무너뜨린 공격." }
    - { t: "Stealing Part of a Production Language Model", who: "Carlini et al.", y: 2024, arxiv: "2403.06634", note: "logits에서 마지막 layer를 복원." }
  code:
    - { repo: "huggingface/transformers", ref: "d21dedb0b9e270a24da1f0df4cc169510b54dd8d", path: "src/transformers/generation/logits_process.py", line: 502, fn: "TopPLogitsWarper", what: "top-p. 바로 근처에 top-k와 min-p도 있습니다." }
    - { repo: "karpathy/nanoGPT", ref: "3adf61e154c3fe3fca428ad6bc3818b27a3b8291", path: "model.py", line: 306, fn: "generate", what: "temperature와 top-k를 포함한 생성 전체가 20여 줄." }
---

**모델의 출력은 글자가 아니라 단어장 전체에 대한 점수(logits)입니다. 이 점수에서 다음 token 하나를 고르는 규칙이 decoding입니다.** 같은 모델, 같은 prompt라도 이 규칙에 따라 지루한 답, 창의적인 답, 심지어 위험한 답이 나옵니다.

## 1. 쉬운 비유: weight 룰렛

{{< analogy title="칸의 넓이가 다른 룰렛을 돌린다" >}}
모델은 매번 룰렛판을 하나 그려 줍니다. "커피" 칸은 넓고 "문어" 칸은 바늘처럼 가늡니다.

- **Greedy** = 돌리지 않고 가장 넓은 칸을 고릅니다.
- **Temperature** = 칸의 넓이 차이를 과장하거나 줄입니다.
- **Top-k / top-p / min-p** = 너무 가는 칸을 아예 지우고 돌립니다. 가는 칸 하나하나는 작아도 **수만 개를 합치면** 꽤 넓기 때문입니다.
{{< /analogy >}}

## 2. Temperature

{{< eq tex="p_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}" >}}
z_i | i번째 token의 logit.
T | temperature. 1보다 작으면 차이가 커지고, 1보다 크면 평평해집니다. 0에 가까워지면 greedy와 같습니다.
{{< /eq >}}

logits가 [4, 3, 2, 1, 0]일 때를 계산하면 이렇습니다.

| T | 1등 | 2등 | 3등 | 4등 | 5등 |
|---|---|---|---|---|---|
| 0.5 | **0.865** | 0.117 | 0.016 | 0.002 | 0.000 |
| 1.0 | 0.636 | 0.234 | 0.086 | 0.032 | 0.012 |
| 2.0 | 0.429 | 0.260 | 0.158 | 0.096 | 0.058 |

순위는 절대 바뀌지 않습니다. **차이만** 바뀝니다.

## 3. 꼬리 자르기: top-k, top-p, min-p

T = 1인 위 분포로 세 방법을 비교해 보겠습니다.

| 방법 | 규칙 | 위 예에서 남는 token |
|---|---|---|
| **top-k** (k = 2) | 순위로 자릅니다 | 2개 |
| **top-p** (p = 0.9) | 누적 확률이 0.9를 넘을 때까지 담습니다 | 3개 (0.636 + 0.234 + 0.086 = 0.956) |
| **min-p** (0.1) | 1등 확률의 10%보다 작으면 버립니다 | 3개 (기준 0.064) |

- **top-k**는 상황을 모릅니다. "대한민국의 수도는"처럼 답이 하나일 때도 k개를 남기고, "내가 좋아하는 것은"처럼 답이 많을 때도 k개만 남깁니다.
- **top-p**는 분포가 뾰족하면 적게, 평평하면 많이 남깁니다.
- **min-p**는 1등이 얼마나 자신 있는지를 기준으로 문턱을 정합니다. temperature를 높여 분포가 퍼졌을 때를 겨냥한 방법입니다.

{{< widget name="sampling" >}}

{{< codenote repo="huggingface/transformers" path="src/transformers/generation/logits_process.py" fn="TopPLogitsWarper" line="502" branch="d21dedb0b9e270a24da1f0df4cc169510b54dd8d" >}}
작은 것부터 정렬해서 누적합이 `1 − top_p` 이하인 꼬리를 지웁니다. 지운다는 것은 logit을 `−inf`로 바꾼다는 뜻이고, 그러면 softmax 후 확률이 정확히 0이 됩니다.
{{< /codenote >}}

```python
sorted_logits, sorted_indices = torch.sort(scores, descending=False)
cumulative_probs = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
sorted_indices_to_remove = cumulative_probs <= (1 - self.top_p)
```

## 4. 가장 그럴듯한 글이 가장 좋은 글은 아니다

매번 1등만 고르면 전체적으로 최고의 글이 나올까요? 두 가지 이유로 아닙니다.

첫째, 지금 1등을 고른 것이 나중에 막다른 길이 될 수 있습니다. **beam search**는 여러 후보를 동시에 끌고 가서 이 문제를 줄입니다. 번역처럼 정답이 좁은 일에 좋습니다.

둘째, Holtzman et al.은 사람의 글이 **항상 가장 그럴듯한 단어로만 이루어지지 않는다**는 것을 보였습니다. 확률만 좇으면 같은 문장을 반복하는 늪에 빠집니다. 사람은 적당히 예측을 벗어나며 말합니다.

그래서 용도에 따라 고릅니다. 코드나 추출 작업은 낮은 T, 글쓰기와 브레인스토밍은 높은 T에 top-p나 min-p를 더합니다. **Reasoning 모델**은 제조사가 권장값을 정해 두는 경우가 많으니 model card를 먼저 확인하세요.

### 문법에 맞는 token만 고르기

JSON을 출력하게 할 때는 **constrained decoding**을 씁니다. 매 step마다 문법상 올 수 없는 token의 logit을 `−inf`로 만듭니다. `{` 다음에 올 수 있는 것만 남기는 식입니다. 형식은 100% 보장되지만 **내용이 맞다는 보장은 아닙니다.**

## 5. Logits는 모델 내부로 난 창문이다

logits는 hidden state에 LM head를 곱한 값입니다. 단어장이 10만 개여도 hidden state가 4,096차원이면, logit vector는 10만 차원 공간 안의 **4,096차원 평면** 위에만 놓입니다. 응답을 충분히 모아 그 평면의 차원을 세면 모델의 hidden dimension이 드러납니다.

{{< widget name="logit-subspace" >}}

Carlini et al.은 이 원리로 실제 상용 모델의 마지막 layer 정보를 알아냈습니다. 자세한 과정은 [논문 노트](/papers/stealing-production-lm/)에 있습니다. 이후 API들은 logprobs와 logit bias를 함께 쓰는 기능을 제한했습니다.

{{< callout type="attack" title="설정값만 바꿔도 풀리는 alignment" >}}
Huang et al.은 prompt를 전혀 건드리지 않고 temperature, top-k, top-p만 바꿔 가며 여러 번 생성했습니다. LLaMA2, Vicuna 등 11개 공개 모델에서 유해한 답이 나오는 비율이 0%에서 **95% 이상**으로 올랐습니다.

안전성 평가를 기본 설정 하나로만 했기 때문입니다. 거절할 확률이 99%라도, 1%짜리 칸은 룰렛판에 그대로 남아 있습니다. **여러 번 돌리면 언젠가 걸립니다.**
{{< /callout >}}

{{< callout type="defense" title="평가할 때 기억할 것" >}}
한 prompt에 답 하나만 확인하지 말고, 여러 temperature로 여러 번 뽑아 **가장 나쁜 답**을 봐야 합니다. API라면 sampling 설정의 범위도 보안 설정입니다.
{{< /callout >}}

```python
import numpy as np
z = np.array([4., 3, 2, 1, 0])
for T in (.5, 1, 2):
    p = np.exp(z / T); p /= p.sum()
    top_p = np.searchsorted(p.cumsum(), .9) + 1      # 이미 큰 순서로 정렬되어 있음
    print(T, p.round(3), "top-p:", top_p, "min-p:", (p >= .1 * p[0]).sum())
```

## 정리: 다음에 볼 것

- token을 여러 개씩 뽑기: [Speculative Decoding](/foundations/speculative-decoding/)
- logits가 만들어지는 과정: [Transformer Block](/foundations/transformer-block/)
