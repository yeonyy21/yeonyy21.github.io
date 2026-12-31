---
title: "The Curious Case of Neural Text Degeneration"
title_ko: "가장 그럴듯한 단어만 고르면 왜 글이 망가질까"
nav: "Nucleus sampling (top-p)"
date: 2026-12-31T10:13:00+09:00
kind: theory
group: generation
field: "Text generation"
arxiv: "1904.09751"
authors: "Ari Holtzman, Jan Buys, Li Du, Maxwell Forbes, Yejin Choi"
venue: "ICLR 2020"
year: 2019
status: done
difficulty: 2
targets: [logits, decoding]
keywords: ["nucleus sampling", "top-p", "repetition", "perplexity"]
contribution: "확률이 가장 높은 글이 좋은 글이 아니라는 것을 수치로 보이고, 후보의 수를 상황에 맞게 바꾸는 top-p sampling을 제안했습니다."
foundations: [decoding-sampling, attention]
concepts: [logits, decoding]
description: "지금도 거의 모든 챗봇 설정에 있는 top-p가 나온 논문입니다. 가장 높은 확률만 따라가면 같은 말을 되풀이하는 이유와, 후보를 자르는 간단한 계산을 봅니다."
terms: [top-p, logits, temperature, perplexity, token]
tldr: "가장 확률 높은 단어만 고르면 글의 74%가 되풀이에 빠졌습니다. 확률을 더해 95%가 될 때까지의 후보에서만 뽑으면 사람 글에 가까워집니다."
links:
  - { name: "공식 코드", url: "https://github.com/ari-holtzman/degen" }
code:
  repo: "ari-holtzman/degen"
  license: "GPL-3.0"
  branch: "0acfd2d0ba8484e24e9c5241f75f34be15ef2609"
  files:
    - { path: "gen.py", fn: "top-p 분기", line: 126, what: "정렬하고, 더하고, 자르는 원래 구현." }
  reimpl: true
tags: [generation, decoding]
---

휴대폰 키보드가 추천하는 가운데 단어만 계속 눌러 본 적이 있나요? 처음에는 말이 되다가 금세 같은 구절을 맴돕니다. 누를 때마다 가장 그럴듯한 단어를 골랐는데도 결과는 이상합니다.

2019년에는 이 문제가 풀리지 않은 채였습니다. GPT-2처럼 글을 잘 이해하는 모델이 나왔지만, 이야기를 이어 쓰라고 하면 지루하거나 되풀이되는 글이 나왔습니다. 논문은 모델이 아니라 단어를 고르는 방법에 문제가 있다고 봤습니다.

## 사람은 뻔한 말만 하지 않는다

연구팀은 모델에게 사람이 쓴 글을 보여 주고 단어마다 확률을 매기게 했습니다. 사람 글의 확률은 심하게 오르내렸습니다. 예상되는 단어가 이어지다가도 불쑥 뜻밖의 단어가 나옵니다. 읽는 사람이 이미 아는 말만 하면 새로 전할 내용이 없으니 당연한 일입니다.

확률이 가장 높은 길만 따라간 글은 확률이 계속 높기만 했습니다. 한 번 되풀이가 시작되면 상황이 나빠집니다. 같은 구절이 앞에 있으면 모델은 그 구절이 또 나올 확률을 더 높게 매깁니다. 되풀이할수록 확신이 커져서 빠져나오지 못합니다.

여러 방법으로 글을 만들어 사람 글과 비교한 표입니다.

| 방법 | Perplexity | 되풀이에 빠진 글 |
|---|---|---|
| 사람 | 12.38 | 0.28% |
| Greedy (늘 1등만) | 1.50 | 73.66% |
| Beam search (16갈래) | 1.48 | 28.94% |
| 전체에서 뽑기 | 22.73 | 0.22% |
| Top-k, 40개 | 6.88 | 0.78% |
| Top-p, 0.95 | 13.13 | 0.36% |

Perplexity는 모델이 그 글을 읽고 얼마나 놀라는지를 나타냅니다. 낮을수록 좋다고 배우지만, 여기서는 사람 글의 12.38에 가까워야 좋습니다. Greedy는 놀라움이 거의 없고, 전체에서 뽑은 글은 지나치게 놀랍습니다.

## 꼬리를 자르기

전체에서 확률대로 뽑으면 왜 이상한 글이 될까요? 단어장에는 단어가 수만 개 있고, 대부분은 확률이 아주 작습니다. 하나씩은 무시할 만해도 다 더하면 꽤 큽니다. 꼬리의 합이 7%라면 100단어를 쓰는 동안 꼬리를 한 번도 안 밟을 확률은 0.93을 100번 곱한 0.07%입니다. 거의 반드시 엉뚱한 단어가 섞이고, 그 단어가 뒤의 글까지 이상하게 끌고 갑니다.

Top-k는 상위 몇 개만 남기는 방법입니다. 문제는 개수가 고정이라는 점입니다. "나는 아침에"의 다음 단어는 후보가 많고, "대한민국의 수도는"의 다음 단어는 사실상 하나입니다. 어디서나 40개를 남기면 앞에서는 모자라고 뒤에서는 남습니다.

Nucleus sampling, 곧 top-p는 개수 대신 확률의 합을 정합니다.

{{< eq tex="\sum_{x \in V^{(p)}} P(x \mid x_{1:i-1}) \ge p" >}}
V^{(p)} | 확률이 높은 순서로 담다가 합이 p를 넘는 순간 멈춘 후보 묶음. 이 묶음이 nucleus입니다.
P(x \mid x_{1:i-1}) | 앞 단어들을 봤을 때 x가 나올 확률.
p | 미리 정하는 문턱. 논문은 0.95를 썼습니다.
{{< /eq >}}

확률이 0.40, 0.25, 0.15, 0.08, 0.05로 이어지고 나머지 0.07이 꼬리에 흩어져 있다고 하겠습니다. p가 0.9면 다섯 개를 더해 0.93이 되는 곳에서 멈춥니다. 1등이 0.97인 자리에서는 하나만 담고 끝납니다. 같은 설정인데 자리에 따라 후보가 다섯 개도 되고 하나도 됩니다.

{{< codenote repo="ari-holtzman/degen" path="gen.py" fn="top-p 분기" line="126" branch="0acfd2d0ba8484e24e9c5241f75f34be15ef2609" >}}
확률을 큰 순서로 세우고(`sort`), 앞에서부터 더하고(`cumsum`), 문턱을 넘은 뒤쪽을 지웁니다. 네 번째 줄에서 한 칸을 미는 까닭은 문턱을 막 넘긴 단어까지는 살려 두기 위해서입니다. 다섯 번째 줄 덕분에 1등은 어떤 경우에도 남습니다.
{{< /codenote >}}

```python
sorted_probs, sorted_indices = torch.sort(samp_probs, descending=True)
cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
sorted_indices_to_remove = cumulative_probs > p
sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
sorted_indices_to_remove[:, 0] = 0
```

직접 숫자를 바꿔 보고 싶다면 [Decoding과 sampling](/foundations/decoding-sampling/)에 조절해 볼 수 있는 그림이 있습니다.

## 지금 다시 읽는다면

실험에 쓴 모델은 GPT-2 Large입니다. 지금 모델은 사람의 평가로 한 번 더 다듬어서 분포가 훨씬 뾰족하고, 되풀이도 덜합니다. 수학 문제처럼 답이 하나인 일에서는 greedy가 나을 때도 많습니다. 논문의 결론은 정답이 없는 긴 글에 대한 이야기로 읽어야 합니다.

다듬은 모델에는 반대쪽 문제가 생겼습니다. Top-p로 뽑아도 비슷한 답만 나옵니다. 그 이야기는 [Artificial Hivemind](/papers/artificial-hivemind/)에 이어집니다.

## 보안을 공부하는 사람에게

이 논문의 관찰을 뒤집으면 공격 방법이 됩니다. 안전 훈련을 받은 모델도 위험한 답의 확률을 0으로 만들지는 못하고 꼬리 쪽으로 밀어 둘 뿐입니다. 꼬리를 자르지 않고 여러 번 뽑으면 밀어 둔 답이 나올 때가 있습니다. sampling 설정만 바꿔 보호 장치를 뚫은 [연구](https://arxiv.org/abs/2310.06987)가 실제로 있습니다. 안전 시험을 할 때 온도와 top-p를 기본값 하나로만 두면 이 구멍을 놓칩니다.
