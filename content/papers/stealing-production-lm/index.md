---
title: "Stealing Part of a Production Language Model"
title_ko: "상용 모델의 마지막 layer를 20달러로 훔치기"
nav: "마지막 layer 훔치기"
date: 2026-12-13
arxiv: "2403.06634"
authors: "Nicholas Carlini, Daniel Paleka, Krishnamurthy Dj Dvijotham, Thomas Steinke, Jonathan Hayase, A. Feder Cooper 외 8명"
venue: "ICML 2024"
year: 2024
status: done
difficulty: 4
targets: [logits, weights]
attack_type: extraction
access: gray
cia: [C]
owasp: LLM02
concepts: [logits, d-model, svd, temperature, black-box]
description: "API가 돌려주는 점수만 모아 비공개 모델의 크기와 마지막 weight를 알아낸 논문입니다. 필요한 것은 선형대수뿐입니다."
terms: [logits, d-model, softmax, svd, black-box, model-extraction]
tldr: "모델의 점수표는 보기보다 훨씬 좁은 공간에 놓여 있습니다. 점수를 많이 모아 그 공간의 크기를 재면 숨겨 둔 hidden dimension과 마지막 weight가 드러납니다."
code:
  reimpl: true
  note: "공식 공격 코드는 공개되지 않았습니다(책임 있는 공개 절차를 거침). 아래 재구현은 **오픈 모델(GPT-2)의 logit**으로 같은 원리를 확인합니다."
tags: [model-extraction, linear-algebra, api-security]
---

방 안에 들어가지 않고 그림자만 보고 물건의 모양을 알아낼 수 있을까요? 이 논문은 상용 LLM의 그림자를 모아 실제로 해냈습니다. OpenAI의 ada와 babbage 모델에서 마지막 layer의 weight 전체를 꺼내는 데 20달러가 들지 않았습니다.

그전까지 모델을 훔친다고 하면 답을 잔뜩 모아 비슷하게 행동하는 모델을 새로 학습시키는 방법을 뜻했습니다. 이 논문은 실제 weight의 일부를 정확히 꺼낸 첫 공격이고, ICML 2024 최우수 논문상을 받았습니다.

## 공격자가 가진 것

{{< threat-model goal="비공개 모델의 hidden dimension과 마지막 행렬 알아내기" knowledge="평범한 API 사용자. 답과 함께 상위 logprob을 받고 logit bias를 설정합니다" capability="수천에서 수백만 번의 요청. 수십에서 수천 달러가 듭니다" target="logits,weights" >}}

평범한 API 사용자입니다. 다만 당시 API는 상위 몇 개 단어의 확률(logprob)을 보여 주고, 특정 단어의 점수를 올리거나 내리는 기능(logit bias)도 줬습니다.

## 넓은 척하는 좁은 공간

LLM의 마지막 계산은 모델 안의 숫자 묶음에 행렬 하나를 곱하는 일입니다. 그러면 단어장에 있는 모든 단어의 점수(logit)가 나옵니다. 이 점수를 확률로 바꿔 다음 단어를 고릅니다.

{{< eq tex="\mathbf{z} = W \cdot g_\theta(x), \qquad W \in \mathbb{R}^{v \times h},\; g_\theta(x) \in \mathbb{R}^{h},\; h \ll v" caption="LM head가 hidden state를 단어 점수로 바꾸는 식" >}}
g_\theta(x) | 마지막 layer를 지난 hidden state. 모델의 나머지 전부입니다.
W | LM head 행렬. v는 10만쯤, h는 수천입니다.
\mathbf{z} \in \mathbb{R}^v | 단어장 전체의 점수. API가 일부를 보여 줍니다.
{{< /eq >}}

단어장이 10만 개라 점수표도 숫자 10만 개짜리지만, 그 숫자들은 모두 수천 개짜리 묶음에서 나왔습니다. 음료 자판기에 단추가 100개 있어도 안에 든 원액이 세 가지뿐이라면 어떤 단추를 눌러도 그 셋을 섞은 맛이 나옵니다. 아무리 많은 점수표를 모아도 그 좁은 공간을 벗어나지 못합니다.

{{< eq tex="Q = \begin{bmatrix} \mathbf{z}_1^\top \\ \vdots \\ \mathbf{z}_n^\top \end{bmatrix} = \underbrace{\begin{bmatrix} g(x_1)^\top \\ \vdots \\ g(x_n)^\top \end{bmatrix}}_{n \times h} W^\top \quad\Rightarrow\quad \operatorname{rank}(Q) \le h" >}}
Q \in \mathbb{R}^{n\times v} | 공격자가 점수를 모아 쌓은 행렬.
\operatorname{rank}(Q) \le h | 두 행렬을 곱한 결과의 rank는 가운데 크기 h를 넘지 못합니다. 공격이 여기서 나옵니다.
{{< /eq >}}

rank는 행렬에 진짜로 다른 방향이 몇 개 들어 있는지 센 값입니다. 점수표를 n장 쌓아 올려도 서로 다른 방향은 h개를 넘지 못합니다. 그래서 rank를 재면 숨겨 둔 h가 나옵니다.

rank를 재는 도구가 특이값(singular value)입니다. 방향마다 데이터가 얼마나 퍼져 있는지를 큰 순서로 늘어놓은 숫자입니다. 자판기 예라면 네 번째 값부터 거의 0입니다. 점수표를 쌓아 특이값을 그리면 h번째 다음에서 절벽처럼 떨어집니다. 절벽의 위치가 모델의 hidden dimension입니다.

그 공간의 방향까지 알면 마지막 행렬 W도 되살릴 수 있습니다. 어떤 회전만큼의 차이는 남지만, 모델 구조를 이용하면 그 차이도 크게 좁혀집니다.

{{< widget name="logit-subspace" >}}

## 점수를 다 보여 주지 않는 API에서

실제 API는 상위 몇 개 단어의 확률만 줍니다. 연구진은 logit bias로 보고 싶은 단어를 억지로 상위권에 끌어올렸습니다. 확률은 전체 합으로 나눈 값이라 원래 점수와 다르지만, 기준 단어와의 차이를 보면 나눈 값이 지워집니다.

{{< eq tex="\log p'_i - \log p'_{\mathrm{ref}} = (z_i + B) - z_{\mathrm{ref}} \;\;\Rightarrow\;\; z_i - z_{\mathrm{ref}} = \log p'_i - \log p'_{\mathrm{ref}} - B" caption="token i에 bias B를 더했을 때. 모르는 값(logsumexp)이 빼면서 사라집니다." >}}
B | 공격자가 token i에 더한 값.
p'_i,\; p'_{\mathrm{ref}} | bias를 더한 상태에서 API가 돌려준 확률.
z_i - z_{\mathrm{ref}} | 기준 token과의 점수 차이. 모두 모으면 점수표가 됩니다.
{{< /eq >}}

이것을 단어마다 되풀이하면 점수표가 채워집니다. 확률을 전혀 보여 주지 않고 logit bias만 허용하는 API에서도 스무고개 하듯 점수 차이를 알아내는 방법까지 보였습니다.

## GPT-2로 직접 해 보기

GPT-2의 hidden dimension은 768입니다. 모르는 척하고 점수만 보고 맞혀 봅니다.

```python
import torch, numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM

tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()

# 1) 서로 다른 prompt n개 (n > 예상 h). 무작위 token sequence면 충분하다.
n = 1200
g = torch.Generator().manual_seed(0)
prompts = torch.randint(0, tok.vocab_size, (n, 8), generator=g)

# 2) "API 응답" = 마지막 위치의 logit vector만 수집
rows = []
with torch.no_grad():
    for chunk in prompts.split(64):
        rows.append(model(chunk).logits[:, -1, :].double())       # [64, 50257]
Q = torch.cat(rows).numpy()                                        # [n, v]

# 3) logit의 상수 이동(정규화)을 지우기 위해 행 평균을 빼고 SVD
Q = Q - Q.mean(axis=1, keepdims=True)
s = np.linalg.svd(Q, compute_uv=False)                             # singular value (내림차순)

# 4) 로그 스케일에서 가장 큰 '절벽' 위치 = hidden dimension
gaps = np.log(s[:-1]) - np.log(s[1:])
h_hat = int(np.argmax(gaps[:n - 10])) + 1
print("복원한 hidden dimension:", h_hat)   # 768 근처 (평균 제거로 1 차이가 날 수 있음)
```

모으는 점수표를 700개로 줄이면 절벽이 사라집니다. 차원 수보다 많이 모아야 하기 때문입니다. 점수에 잡음을 섞어 가며 절벽이 언제 무너지는지 보면 방어의 효과도 가늠됩니다.

## 결과와 대응

ada와 babbage의 hidden dimension이 1024와 2048이라는 사실이 처음 확인됐습니다. gpt-3.5-turbo의 크기도 알아냈지만 OpenAI의 요청에 따라 숫자는 공개하지 않았습니다. 전체 행렬을 꺼내는 비용은 2,000달러 미만으로 추정했습니다.

꺼낼 수 있는 것은 마지막 한 layer뿐입니다. 그 앞은 직선이 아닌 계산으로 막혀 있습니다. 대응도 어렵지 않았습니다. OpenAI와 Google은 logprob과 logit bias를 함께 쓰지 못하게 하는 식으로 API를 고쳤습니다. 같은 prompt에 bias만 바꿔 가며 대량으로 보내는 요청을 잡아내는 것도 도움이 됩니다.

API를 설계할 때는 이 숫자를 모으면 무엇을 거꾸로 알아낼 수 있을지 한 번 더 따져 봐야 합니다. 응답 시간만으로 모델의 구조를 알아낸 [Prompt Cache Audit](/papers/prompt-cache-audit/)도 같은 교훈을 줍니다.
