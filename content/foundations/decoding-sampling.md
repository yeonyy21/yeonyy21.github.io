---
title: "Decoding과 sampling, 확률에서 단어 하나를 고르기까지"
linkTitle: "Decoding과 sampling"
description: "temperature, top-k, top-p, min-p가 각각 무엇을 바꾸는지 숫자로 계산합니다. 설정값만 바꿔도 안전장치가 풀리는 이유도 봅니다."
terms: [logits, softmax, token, jailbreak, model-extraction]
weight: 74
stage: 7
icon: "🎲"
components: [logits, decoding]
widgets: [sampling, logit-subspace]
models: [llama-3.1-8b, gpt-4o, deepseek-v4-pro]
refs:
  papers:
    - { t: "The Curious Case of Neural Text Degeneration", who: "Holtzman et al.", y: 2019, arxiv: "1904.09751", notepage: "/papers/nucleus-sampling/", note: "top-p(nucleus) sampling. 가장 그럴듯한 글이 왜 가장 지루한지." }
    - { t: "Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs", who: "Nguyen et al.", y: 2024, arxiv: "2407.01082", note: "모델의 자신감에 따라 문턱을 바꾸는 방법." }
    - { t: "Catastrophic Jailbreak of Open-source LLMs via Exploiting Generation", who: "Huang et al.", y: 2023, arxiv: "2310.06987", note: "sampling 설정만 바꿔서 alignment를 무너뜨린 공격." }
    - { t: "Stealing Part of a Production Language Model", who: "Carlini et al.", y: 2024, arxiv: "2403.06634", note: "logits에서 마지막 layer를 복원." }
  code:
    - { repo: "huggingface/transformers", ref: "d21dedb0b9e270a24da1f0df4cc169510b54dd8d", path: "src/transformers/generation/logits_process.py", line: 502, fn: "TopPLogitsWarper", what: "top-p. 바로 근처에 top-k와 min-p도 있습니다." }
    - { repo: "karpathy/nanoGPT", ref: "3adf61e154c3fe3fca428ad6bc3818b27a3b8291", path: "model.py", line: 306, fn: "generate", what: "temperature와 top-k를 포함한 생성 전체가 20여 줄." }
---

같은 질문을 두 번 했는데 답이 다르게 나온 경험이 있을 겁니다. 모델이 내놓는 것은 단어가 아니라 단어장 전체의 점수(logits)이고, 그중 하나를 뽑는 일은 따로 정해진 규칙이 맡기 때문입니다. 이 규칙이 decoding입니다.

룰렛을 떠올리면 쉽습니다. 모델이 매번 룰렛판을 하나 그려 주는데 커피 칸은 넓고 문어 칸은 바늘처럼 가늡니다. 돌리지 않고 가장 넓은 칸을 고르면 greedy입니다. temperature는 칸의 넓이 차이를 키우거나 줄이고, top-k, top-p, min-p는 가는 칸을 지웁니다. 가는 칸은 하나하나 작아도 수만 개를 합치면 꽤 넓어서 지워 두는 편이 안전합니다.

## Temperature

{{< eq tex="p_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}" >}}
z_i | i번째 token의 logit.
T | temperature. 1보다 작으면 차이가 커지고, 1보다 크면 평평해집니다. 0에 가까워지면 greedy와 같습니다.
{{< /eq >}}

z는 단어의 점수이고 exp는 점수를 양수로 바꿔 주는 계산입니다. 단어마다 점수를 T로 나눈 다음, 전체에서 차지하는 비율을 구합니다. T가 0.5이면 점수를 0.5로 나누니 점수 차이가 두 배로 벌어지고, T가 2이면 차이가 절반으로 줄어듭니다.

점수가 [4, 3, 2, 1, 0]일 때 T를 바꾸면 확률이 이렇게 됩니다.

| T | 1등 | 2등 | 3등 | 4등 | 5등 |
|---|---|---|---|---|---|
| 0.5 | 0.865 | 0.117 | 0.016 | 0.002 | 0.000 |
| 1.0 | 0.636 | 0.234 | 0.086 | 0.032 | 0.012 |
| 2.0 | 0.429 | 0.260 | 0.158 | 0.096 | 0.058 |

순위는 바뀌지 않고 차이만 바뀝니다. T가 0.5일 때는 1등이 87%를 가져가지만 2.0에서는 43%로 줄고, 꼴찌도 6%를 받습니다. 흔히 temperature를 올리면 창의적이 된다고 하는데, 정확히는 덜 뻔한 단어가 뽑힐 기회가 늘어납니다.

## 꼬리를 자르는 세 가지 방법

T가 1인 분포로 비교해 보겠습니다. 표에 나오는 누적 확률은 1등부터 차례로 더해 간 확률입니다.

| 방법 | 규칙 | 위 예에서 남는 token |
|---|---|---|
| top-k (k = 2) | 순위로 자릅니다 | 2개 |
| top-p (p = 0.9) | 누적 확률이 0.9를 넘을 때까지 담습니다 | 3개 (0.636 + 0.234 + 0.086 = 0.956) |
| min-p (0.1) | 1등 확률의 10%보다 작으면 버립니다 | 3개 (기준 0.064) |

top-k는 상황을 보지 않습니다. 대한민국의 수도는 다음처럼 답이 하나일 때도 k개를 남기고, 내가 좋아하는 것은 다음처럼 답이 많을 때도 k개만 남깁니다. top-p는 분포가 뾰족하면 적게, 평평하면 많이 남깁니다. min-p는 1등이 얼마나 자신 있는지를 보고 문턱을 정합니다. temperature를 높여 쓸 때를 노리고 만든 방법입니다.

{{< widget name="sampling" >}}

{{< codenote repo="huggingface/transformers" path="src/transformers/generation/logits_process.py" fn="TopPLogitsWarper" line="502" branch="d21dedb0b9e270a24da1f0df4cc169510b54dd8d" >}}
작은 것부터 정렬해서 누적합이 `1 − top_p` 이하인 꼬리를 지웁니다. 지운다는 것은 logit을 `−inf`로 바꾼다는 뜻이고, 그러면 softmax 후 확률이 정확히 0이 됩니다.
{{< /codenote >}}

```python
sorted_logits, sorted_indices = torch.sort(scores, descending=False)
cumulative_probs = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
sorted_indices_to_remove = cumulative_probs <= (1 - self.top_p)
```

## 1등만 고르면 글이 이상해진다

매번 가장 그럴듯한 단어만 고르면 좋은 글이 나올 것 같지만 그렇지 않습니다. 지금 1등을 고른 것이 나중에 막다른 길이 되기도 합니다. 당장 넓은 길만 따라가다 보면 목적지에서 멀어지기도 합니다. 후보 몇 개를 동시에 끌고 가다가 전체 점수가 가장 좋은 문장을 고르는 beam search가 이 문제를 줄여 줍니다. 번역처럼 정답이 좁은 일에 잘 맞습니다.

Holtzman et al.은 사람의 글이 늘 가장 그럴듯한 단어로만 이루어지지 않는다는 점을 보였습니다. 확률만 따라가면 같은 문장을 되풀이하는 늪에 빠집니다. 그래서 코드를 쓰거나 정보를 뽑을 때는 낮은 T를, 글을 쓸 때는 높은 T에 top-p나 min-p를 섞어 씁니다. reasoning 모델은 만든 회사가 권장값을 정해 두는 일이 많으니 model card를 먼저 확인하세요.

JSON처럼 형식이 정해진 출력을 받을 때는 문법에 맞지 않는 단어의 점수를 −inf로 만들어 아예 못 나오게 합니다. 형식은 반드시 지켜지지만 내용까지 맞는다는 뜻은 아닙니다.

## 점수표에서 모델의 비밀이 새어 나온다

logits는 모델 안의 숫자 묶음(hidden state)에 행렬 하나를 곱한 값입니다. 단어장이 10만 개라도 재료가 되는 hidden state는 숫자 4,096개뿐입니다. 물감이 세 가지뿐이면 색을 수만 가지 만들어도 모두 그 셋을 섞은 색입니다. 만들어진 색을 충분히 모으면 거꾸로 물감이 몇 가지였는지 알아낼 수 있습니다. 점수표를 많이 모아 재료가 몇 개인지 세면 모델의 크기가 드러납니다.

{{< widget name="logit-subspace" >}}

Carlini et al.은 이 원리로 실제 상용 모델의 마지막 layer 정보를 알아냈습니다. 과정은 [논문 노트](/papers/stealing-production-lm/)에 적었습니다. 그 뒤로 API들은 단어의 점수를 보여 주는 logprobs와 특정 단어의 점수를 올리는 logit bias를 함께 쓰는 기능을 제한했습니다.

## 여러 번 돌리면 언젠가 걸린다

Huang et al.은 prompt를 전혀 건드리지 않고 temperature, top-k, top-p만 바꿔 가며 여러 번 답을 뽑았습니다. LLaMA2와 Vicuna를 포함한 11개 공개 모델에서 유해한 답이 나오는 비율이 0%에서 95% 이상으로 뛰었습니다. 그동안 안전성 평가를 기본 설정으로만 했기 때문입니다. 거절할 확률이 99%여도 나머지 1%의 칸은 룰렛판에 남아 있습니다. 100번 돌리면 한 번도 안 걸릴 확률이 37%밖에 되지 않습니다.

모델을 평가할 때는 답 하나로 판단하지 말고, 여러 설정으로 여러 번 뽑아 가장 나쁜 답을 봐야 합니다. API를 운영한다면 사용자가 바꿀 수 있는 설정의 범위도 보안 설정으로 다루는 편이 좋습니다.

```python
import numpy as np
z = np.array([4., 3, 2, 1, 0])
for T in (.5, 1, 2):
    p = np.exp(z / T); p /= p.sum()
    top_p = np.searchsorted(p.cumsum(), .9) + 1      # 이미 큰 순서로 정렬되어 있음
    print(T, p.round(3), "top-p:", top_p, "min-p:", (p >= .1 * p[0]).sum())
```

단어를 여러 개씩 한꺼번에 뽑는 방법은 [Speculative Decoding](/foundations/speculative-decoding/)에서 이어집니다. 뽑는 순간에 표시를 남겨 AI가 쓴 글을 알아보는 방법은 [watermark 노트](/papers/llm-watermark/)에, 모델마다 답이 비슷해지는 현상은 [Artificial Hivemind 노트](/papers/artificial-hivemind/)에 적었습니다.
