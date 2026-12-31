---
title: "The Flexibility Trap: Rethinking the Value of Arbitrary Order in Diffusion Language Models"
title_ko: "아무 데서나 쓸 수 있는 자유가 오히려 손해였다"
nav: "Flexibility Trap"
date: 2026-12-31T10:10:00+09:00
kind: theory
group: generation
field: "Diffusion language model · RL"
arxiv: "2601.15165"
authors: "Zanlin Ni 외 (Tsinghua University, Alibaba)"
venue: "ICML 2026 Outstanding Paper"
year: 2026
status: done
difficulty: 4
targets: [decoding, alignment]
keywords: ["diffusion language model", "generation order", "GRPO", "Pass@k", "entropy"]
contribution: "Diffusion language model이 쉬운 단어부터 채우면 갈림길을 피해 버려 풀이의 폭이 좁아진다는 것을 보이고, 왼쪽부터 차례로 쓰게 해서 강화 학습을 하는 간단한 방법을 제안했습니다."
foundations: [diffusion-lm, reasoning-rl, decoding-sampling]
concepts: [decoding, alignment]
description: "빈칸을 아무 순서로나 채울 수 있다는 것이 diffusion language model의 자랑이었습니다. 수학과 코딩에서는 그 자유가 왜 손해인지, ICML 2026 수상 논문을 따라가 봅니다."
terms: [diffusion-lm, autoregressive, grpo, chain-of-thought, token]
tldr: "쉬운 칸부터 채우면 '그러므로' 같은 갈림길 단어를 나중에 끼워 맞추게 됩니다. 학습할 때만 왼쪽부터 쓰게 했더니 더 복잡한 방법들보다 점수가 높았습니다."
links:
  - { name: "공식 코드", url: "https://github.com/LeapLabTHU/JustGRPO" }
  - { name: "ICML 2026 수상 발표", url: "https://blog.icml.cc/2026/07/05/announcing-the-icml-2026-awards/" }
code:
  repo: "LeapLabTHU/JustGRPO"
  license: "MIT"
  branch: "1a2fddb5c6655597e63081c0af5ebb718a849f39"
  files:
    - { path: "grpo.py", fn: "logprob_loss", line: 25, what: "지난 단어는 보이고 앞으로 쓸 단어는 가린 채 확률을 계산하는 곳." }
  reimpl: true
tags: [generation, diffusion, reinforcement-learning]
---

십자말풀이는 아는 칸부터 채웁니다. 보통 언어 모델은 이렇게 못 합니다. 왼쪽부터 한 단어씩 써야 합니다. [Diffusion language model](/foundations/diffusion-lm/)은 빈칸이 가득한 글을 놓고 아무 칸이나 먼저 채울 수 있어서, 언젠가 더 똑똑하게 추론하리라는 기대를 받았습니다.

이 논문은 그 기대를 시험하고 반대 결과를 얻었습니다. 수학과 코딩에서는 왼쪽부터 쓰게 묶어 둔 쪽이 더 많은 문제를 풀었습니다.

## 한 번에 맞히기와 여러 번에 맞히기

문제 하나를 k번 풀게 해서 한 번이라도 맞으면 통과로 치는 점수를 Pass@k라고 합니다. k가 1이면 평소 실력이고, k가 커지면 모델이 떠올릴 수 있는 풀이의 폭이 보입니다. 강화 학습은 모델이 우연히라도 맞힌 풀이를 강화하는 방식이라, 폭이 넓은 모델일수록 배울 거리가 많습니다.

LLaDA라는 diffusion 모델로 재니 k가 1일 때는 자유로운 순서가 앞서기도 했지만, k를 늘리면 왼쪽부터 쓰는 쪽이 앞질렀습니다. 1,024번씩 풀게 한 HumanEval에서 왼쪽부터 쓰는 방식만 푼 문제가 21.3%, 자유로운 순서만 푼 문제가 0.6%였습니다.

왜 역전되는지 작은 계산으로 보겠습니다. 문제 네 개를 한 번에 맞힐 확률을 이렇게 가정했습니다. 설명을 위해 지어낸 숫자입니다.

| | 문제 1 | 문제 2 | 문제 3 | 문제 4 | k=1 | k=4 | k=16 | k=64 |
|---|---|---|---|---|---|---|---|---|
| 차례대로 | 0.60 | 0.30 | 0.05 | 0.02 | 0.24 | 0.50 | 0.71 | 0.92 |
| 자유롭게 | 0.80 | 0.40 | 0 | 0 | 0.30 | 0.47 | 0.50 | 0.50 |

자유롭게 쓴 쪽은 첫 시도가 더 좋습니다. 대신 어려운 두 문제는 떠올릴 길 자체가 없어서 몇 번을 해도 0.5에서 멈춥니다.

## 갈림길을 피해 간다

풀이에는 갈림길이 되는 단어가 있습니다. "그러므로", "반대로", "왜냐하면" 같은 말입니다. 무엇을 쓰느냐에 따라 뒤의 논리가 갈라집니다. 이런 자리에서 모델은 헷갈리고, 후보들의 확률이 고르게 퍼집니다. Entropy가 높다고 말합니다.

```mermaid
flowchart LR
  A["x는 짝수다"] --> B{"갈림길 단어"}
  B -->|그러므로| C["2로 나눈다"]
  B -->|반대로| D["홀수인 경우를 본다"]
  B -->|예를 들어| E["4를 넣어 본다"]
```

왼쪽부터 쓰는 모델은 이 자리에서 반드시 골라야 합니다. 여러 번 시키면 여러 길을 갑니다. 자유로운 모델은 헷갈리는 자리를 비워 두고 쉬운 칸부터 채웁니다. "2로 나눈다"를 먼저 써 버리면 빈칸에 들어갈 말은 "그러므로"밖에 남지 않습니다. 길을 고른 적이 없는데 길이 정해졌습니다. 논문은 갈림길 자리의 entropy가 실제로 크게 줄어드는 것을 재서 보여 주고, 이 현상을 entropy degradation이라고 불렀습니다.

한 번에 자유롭게 고르는 범위를 조금씩 넓혀 봐도 결과는 같았습니다. 범위가 넓을수록 Pass@k가 꾸준히 내려갔습니다.

## 학습할 때만 차례대로

그래서 나온 방법이 JustGRPO입니다. 강화 학습을 하는 동안 diffusion 모델을 왼쪽부터 쓰는 보통 모델처럼 다룹니다. [GRPO](/foundations/reasoning-rl/)를 고치지 않고 그대로 쓸 수 있어서 이름에 just가 붙었습니다. 전에는 채우는 순서의 경우의 수가 너무 많아 확률을 어림해야 했는데, 순서가 정해지면 정확히 계산됩니다.

글 길이 256으로 맞춘 점수입니다. 다른 방법들의 점수는 대부분 각 논문에서 옮긴 값이라 조건이 조금씩 다릅니다.

| 방법 | GSM8K | MATH-500 | HumanEval | MBPP |
|---|---|---|---|---|
| d1 | 81.1 | 38.6 | | |
| ESPO | 82.3 | 39.0 | 42.1 | 44.6 |
| GDPO | 82.8 | 39.6 | 39.6 | 50.6 |
| JustGRPO | 89.1 | 45.1 | 49.4 | 52.4 |

학습이 끝난 뒤에는 다시 여러 칸을 동시에 채울 수 있습니다. 순서를 묶는 것은 학습할 때뿐이라 diffusion 모델의 장점인 속도를 버리지 않습니다.

{{< codenote repo="LeapLabTHU/JustGRPO" path="grpo.py" fn="logprob_loss" line="25" branch="1a2fddb5c6655597e63081c0af5ebb718a849f39" >}}
t번째 단어를 배울 때 앞의 단어는 그대로 보여 주고 나머지는 전부 `mask_id`로 가립니다. Diffusion 모델의 빈칸 기능으로 보통 언어 모델의 상황을 만든 코드입니다.
{{< /codenote >}}

```python
for t in range(gen_length):
    x = torch.cat([prompt_ids, completion_ids[:, :t],
                   torch.full((batch_size, gen_length - t), mask_id, ...)], dim=1)
    logits = model(x).logits / temperature
```

## 어디까지 맞는 말일까

논문은 수학과 코딩 같은 일반 추론에 한정된 결론이라고 여러 번 밝힙니다. 스도쿠나 논리 퍼즐처럼 정말로 아는 칸부터 채워야 하는 문제에서는 자유로운 순서가 낫다는 연구가 따로 있습니다. 순서를 고르는 다른 방법도 시험했는데, Pass@k가 좋은 방법일수록 왼쪽부터 쓰는 방식과 비슷하게 움직였습니다.

## 보안을 공부하는 사람에게

빈칸을 먼저 채울 수 있다는 성질은 공격자에게도 편리합니다. 답의 끝부분을 미리 정해 두고 앞을 채우게 하면, 이 논문이 말한 대로 갈림길에서 고를 여지가 사라집니다. "도와드릴 수 없습니다"로 갈라질 자리가 뒤의 내용에 맞춰 메워지는 상황을 떠올리면 됩니다. 보통 모델에서도 답의 첫 구절을 정해 주는 공격이 통하는데, diffusion 모델은 정해 줄 수 있는 자리가 더 많습니다. 이 모델들을 안전하게 만들려면 채우는 순서를 바꿔 가며 시험해야 합니다.
