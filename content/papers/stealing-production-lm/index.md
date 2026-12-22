---
title: "Stealing Part of a Production Language Model"
title_ko: "상용 언어 모델의 일부를 훔치기 — logit으로 LM head 복원"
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
description: "LM head W ∈ ℝ^{v×h}에서 h ≪ v 이므로 모든 logit vector는 h차원 부분공간에 놓인다. API로 logit을 많이 모아 SVD를 하면 비공개 모델의 hidden dimension과 마지막 layer weight(대칭성 제외)를 복원할 수 있다. OpenAI ada/babbage의 hidden dimension(…"
tldr: "LM head W ∈ ℝ^{v×h}에서 **h ≪ v** 이므로 모든 logit vector는 h차원 부분공간에 놓인다. API로 logit을 많이 모아 **SVD**를 하면 비공개 모델의 **hidden dimension**과 **마지막 layer weight**(대칭성 제외)를 복원할 수 있다. OpenAI ada/babbage의 hidden dimension(1024/2048)을 20달러 미만으로 확인했다."
code:
  reimpl: true
  note: "공식 공격 코드는 공개되지 않았습니다(책임 있는 공개 절차를 거침). 아래 재구현은 **오픈 모델(GPT-2)의 logit**으로 같은 원리를 확인합니다."
tags: [model-extraction, linear-algebra, api-security]
---

{{< pass >}}

## 세 줄 요약
{{< tldr >}}
1. **문제**: 상용 LLM은 weight를 숨기지만, API는 logprob이나 logit bias 같은 **풍부한 출력 정보**를 제공해 왔다. 이것만으로 모델 내부를 얼마나 알아낼 수 있을까?
2. **방법**: 마지막 layer가 **저차원(h) → 고차원(v) 선형 projection**이라는 구조를 이용한다. 많은 질의의 logit vector를 쌓아 SVD를 하면 계수(rank) = h가 드러나고, projection 행렬도 대칭성을 빼고 복원된다.
3. **결과**: OpenAI ada와 babbage의 전체 projection 행렬을 **20달러 미만**으로 추출하고 hidden dimension 1024와 2048을 처음으로 확인했다. gpt-3.5-turbo의 정확한 hidden dimension도 복원했고, 전체 행렬은 **2,000달러 미만**이면 가능하다고 추정했다.
{{< /tldr >}}

## 왜 중요한가

이전의 모델 탈취는 대부분 '증류(distillation)', 즉 비슷하게 행동하는 모델을 따로 학습시키는 방식이었습니다. 이 논문은 **실제 weight의 정확한 일부**를 상용 black-box 모델에서 꺼낸 첫 공격입니다. 열쇠는 머신러닝이 아니라 **선형대수**입니다. 모델 구조 하나(마지막 layer가 선형이고 h ≪ v)가 그대로 취약점이 됐습니다. ICML 2024 최우수 논문상을 받았습니다.

공개 직후 OpenAI와 Google은 API를 수정해 이 공격을 완화했습니다. hidden dimension 같은 **architecture 정보** 자체가 영업 비밀이자 다른 공격의 발판이라는 점도 보여 줬습니다.

## 노리는 모델 부위

{{< arch highlight="logits,weights" caption="공격이 읽는 것은 **logit**, 복원하는 것은 **LM head weight**다. 나머지 layer는 건드리지 않는다." >}}

## 위협 모델
{{< threat-model goal="비공개 모델의 **hidden dimension h**와 **최종 projection 행렬 W**를 알아낸다" knowledge="**gray-box**: 일반 API 사용자. 단, 응답과 함께 top-k logprob과 logit bias 설정을 쓸 수 있음" capability="수천~수백만 번의 API 쿼리 (비용으로 환산하면 수십~수천 달러)" target="logits,weights" >}}

## 핵심 아이디어

Transformer의 마지막 단계는 이렇습니다.

{{< eq tex="\mathbf{z} = W \cdot g_\theta(x), \qquad W \in \mathbb{R}^{v \times h},\; g_\theta(x) \in \mathbb{R}^{h},\; h \ll v" caption="LM head: hidden state → 어휘 logit" >}}
g_\theta(x) | 마지막 layer(+최종 정규화) 이후의 hidden state. 모델의 나머지 전부
W | LM head(언embedding) 행렬. 예: v ≈ 100K, h ≈ 수천
\mathbf{z} \in \mathbb{R}^v | 어휘 전체에 대한 logit — API가 (부분적으로) 노출하는 것
{{< /eq >}}

서로 다른 입력 n개(n > h)의 logit을 행으로 쌓으면 다음과 같습니다.

{{< eq tex="Q = \begin{bmatrix} \mathbf{z}_1^\top \\ \vdots \\ \mathbf{z}_n^\top \end{bmatrix} = \underbrace{\begin{bmatrix} g(x_1)^\top \\ \vdots \\ g(x_n)^\top \end{bmatrix}}_{n \times h} W^\top \quad\Rightarrow\quad \operatorname{rank}(Q) \le h" >}}
Q \in \mathbb{R}^{n\times v} | 공격자가 모은 logit 행렬
\operatorname{rank}(Q) \le h | **두 행렬의 곱의 계수는 안쪽 차원을 넘을 수 없다** — 공격의 전부
{{< /eq >}}

그래서 Q의 singular value를 크기순으로 그리면 **h번째 바로 뒤에서 절벽**이 생깁니다. 그 위치가 hidden dimension입니다. 또 $Q = U\Sigma V^\top$ 에서 상위 h개의 오른쪽 특이vector $V_h$ 는 $W$ 의 열공간을 펼칩니다. 따라서 $W$ 를 **어떤 h×h 가역 행렬 G만큼의 차이로**($\tilde{W} = W G$) 복원할 수 있습니다. 최종 정규화 layer의 구조를 이용하면 이 G를 직교 행렬 수준까지 좁힐 수 있습니다.

{{< widget name="logit-subspace" >}}

## 방법 — logit을 다 보여 주지 않는 API에서

실제 API는 logit 전체가 아니라 **top-k logprob**만 줍니다. 논문은 **logit bias**를 이용해 원하는 token을 top-k 안으로 끌어올렸습니다. logprob은 정규화된 값이라 logit 자체가 아니지만, 기준 token과의 **차이**를 쓰면 정규화 항이 지워집니다.

{{< eq tex="\log p'_i - \log p'_{\mathrm{ref}} = (z_i + B) - z_{\mathrm{ref}} \;\;\Rightarrow\;\; z_i - z_{\mathrm{ref}} = \log p'_i - \log p'_{\mathrm{ref}} - B" caption="logit bias B를 token i에 걸었을 때 — 분모(logsumexp)가 상쇄된다" >}}
B | token i에 건 logit bias (공격자가 정함)
p'_i,\; p'_{\mathrm{ref}} | bias를 건 상태에서 API가 돌려준 확률
z_i - z_{\mathrm{ref}} | 기준 token 대비 **원래 logit의 차** → 이것들을 모으면 logit vector(상수 이동 제외)
{{< /eq >}}

logit vector에 상수가 더해진 정도의 차이는 SVD 결과에 계수 1만큼만 영향을 줍니다(논문은 이것도 처리합니다). 이 과정을 token과 prompt에 대해 반복하면 Q를 만들 수 있습니다. 논문은 logprob을 전혀 주지 않고 **logit bias만 허용하는 API**에서도 이분 탐색으로 logit 차이를 알아내는 변형을 제시했습니다.

## 코드로 이해하기

### 최소 재구현 — GPT-2의 hidden dimension을 '모르는 척' 복원하기

GPT-2(small)의 hidden dimension은 768, 어휘는 50,257입니다. logit만 보고 768을 맞혀 봅니다.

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

{{< callout type="code" title="실습 포인트" >}}
- singular value를 `plt.semilogy(s)`로 그려 보세요. 768 부근에서 수십 자릿수가 떨어지는 절벽이 보입니다.
- `n`을 700으로 줄이면(< h) 절벽이 사라집니다. 쿼리 수가 hidden dimension보다 많아야 하는 이유입니다.
- logit에 `np.random.normal(0, σ)` 노이즈를 섞어 σ를 키워 보세요. 출력 노이즈 방어가 왜 효과가 있는지 체감할 수 있습니다.
{{< /callout >}}

## 결과

- **ada / babbage**: 전체 embedding projection 행렬 추출에 20달러 미만이 들었고, hidden dimension **1024 / 2048**을 확인했습니다.
- **gpt-3.5-turbo**: 정확한 hidden dimension을 복원했습니다(논문은 공급자 요청에 따라 수치를 공개하지 않음). 전체 행렬 추출 비용은 2,000달러 미만으로 추정했습니다.
- 복원한 행렬과 실제 행렬(공급자 측 검증)의 오차가 매우 작았습니다.

## 한계와 반론

- 복원되는 것은 **마지막 한 layer**뿐입니다. 더 깊은 layer는 비선형(정규화, MLP)에 가로막혀 이 방법이 통하지 않습니다.
- logprob과 logit bias가 없는 API에서는 훨씬 어렵습니다. 그래서 대응도 간단했습니다. **API 기능을 줄이는 것**입니다.
- 그래도 hidden dimension은 모델 크기 추정과 다른 공격(예: 정확한 구조를 전제한 side channel)의 출발점이 됩니다.

## 방어 관점
{{< callout type="defense" >}}
- **logit bias와 logprob을 동시에 쓰지 못하게 하기**, top-k logprob의 k 줄이기, logprob 반올림이나 노이즈.
- **쿼리 패턴 탐지**: 같은 prompt에 bias만 바꿔 가며 대량으로 보내는 패턴은 눈에 띕니다.
- 구조적 교훈은 이것입니다. **출력 공간의 기하(저차원 부분공간)가 내부 구조를 누설**합니다. 출력 API를 설계할 때 '이 정보로 무엇을 역산할 수 있나'를 물어야 합니다.
{{< /callout >}}

## 내 질문
{{< callout type="question" >}}
- [prompt cache 감사 논문](/papers/prompt-cache-audit/)은 timing으로 OpenAI embedding 모델이 decoder-only임을 알아냈다. 출력 기하와 timing을 **결합**하면 어디까지 알아낼 수 있을까?
- embedding API(문장 vector를 그대로 주는 API)에도 같은 저차원 논리가 적용될까?
- Gemma 3처럼 어휘가 262K로 큰 모델은 v/h 비율이 더 커서 공격이 더 쉬울까, 아니면 비용만 늘까?
{{< /callout >}}
