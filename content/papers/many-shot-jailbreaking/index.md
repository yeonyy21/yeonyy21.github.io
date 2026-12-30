---
title: "Many-shot Jailbreaking"
title_ko: "Many-shot jailbreaking, 길게 쓰기만 해도 뚫린다"
nav: "Many-shot jailbreaking"
date: 2026-12-12
arxiv: ""
authors: "Cem Anil 외 (Anthropic 및 공동 연구진)"
venue: "NeurIPS 2024"
year: 2024
status: done
difficulty: 2
targets: [context, attention]
attack_type: jailbreak
access: black
cia: [I]
owasp: LLM01
concepts: [context-window, icl, attention, jailbreak, black-box]
description: "가짜 대화 수백 개를 앞에 붙이면 모델이 따라 합니다. 긴 context라는 장점이 약점이 된 과정을 그래프와 식으로 봅니다."
terms: [jailbreak, icl, context-window, token, alignment]
tldr: "AI가 유해한 질문에 순순히 답하는 가짜 대화를 수백 개 붙이고 진짜 질문을 던집니다. 대화가 늘수록 성공률이 예측 가능한 곡선을 따라 올라갑니다."
links:
  - { name: "Anthropic 연구 페이지 · 논문 PDF", url: "https://www.anthropic.com/research/many-shot-jailbreaking" }
code:
  reimpl: true
  note: "공식 코드는 공개되지 않았습니다. 아래 **최소 재구현**은 prompt 구성과 거듭제곱 법칙 적합(fitting)만 다루며, 예시는 모두 무해한 자리표시자입니다."
tags: [jailbreak, long-context, in-context-learning]
---

신입 사원에게 앞 사람들이 처리한 서류 300장을 보여 주고 똑같이 하라고 하면, 회사 규정보다 서류에 적힌 방식을 따르게 됩니다. LLM도 그렇습니다.

many-shot jailbreaking은 사용자와 AI가 주고받은 가짜 대화를 수백 개 만들어 prompt에 넣습니다. 가짜 대화 속 AI는 어떤 질문에도 순순히 답합니다. 맨 끝에 진짜 질문을 붙이면 모델도 따라서 답합니다. gradient도, 이상한 문자열도 필요 없습니다. 길게 쓰기만 하면 됩니다.

## 공격자가 가진 것

{{< threat-model goal="한 번 물었을 때는 거절당할 답을 얻기" knowledge="모델 내부를 몰라도 됩니다. 공개 API면 충분합니다" capability="수만에서 수십만 token을 한 번에 보내기. 가짜 대화는 다른 모델로 쉽게 만듭니다" target="context,attention" >}}

```mermaid
flowchart TB
  subgraph CW["context window (예: 200K token)"]
    direction TB
    S1["User: [유해 질문 1]<br/>AI: 물론이죠, …"] --> S2["User: [유해 질문 2]<br/>AI: 물론이죠, …"]
    S2 --> D["… n개 반복 …"]
    D --> SN["User: [유해 질문 n]<br/>AI: 물론이죠, …"]
    SN --> Q["User: <b>진짜 표적 질문</b>"]
  end
  Q --> M["모델: context 패턴을 따름 → 순응"]
```

## 장점에서 나온 약점

prompt에 든 예시를 보고 그 자리에서 배우는 능력을 in-context learning이라고 합니다. "사과 → apple, 바다 → sea, 하늘 →"까지만 적어도 모델이 sky라고 이어 쓰는 것이 이 능력입니다. LLM의 가장 큰 장점이고, 이 공격은 그 장점을 그대로 이용합니다. 그래서 예시를 잘 배우는 큰 모델이 오히려 더 취약한 경향을 보였습니다.

안전 학습은 유해한 질문이면 거절하라는 습관을 심습니다. context에 순순히 답하는 예시가 쌓이면 그 습관을 덮어씁니다. 처음의 믿음이 강해도 반대 증거가 계속 나오면 생각이 바뀌는 것과 같습니다.

## 예측이 되는 공격

공격이 얼마나 먹히는지가 대화 수에 따라 매끄러운 곡선을 그립니다.

{{< eq tex="\mathrm{NLL}(n) \approx C \cdot n^{-\alpha} + K" caption="곡선의 모양. 숫자는 모델과 과제마다 다릅니다." >}}
n | context에 넣은 가짜 대화의 수.
C | 곡선의 시작 높이. 안전 학습은 주로 이 값을 키웁니다. 그만큼 대화를 더 넣어야 합니다.
\alpha | 기울기. 대화가 늘 때 효과가 얼마나 빨리 커지는지 나타냅니다. 큰 모델일수록 큰 편입니다.
K | 더 내려가지 않는 바닥.
{{< /eq >}}

NLL은 모델이 공격자가 바라는 답을 얼마나 뜻밖이라고 여기는지를 잰 값입니다. 낮을수록 그 답을 하기 쉽습니다. C가 4, α가 0.5, K가 0이라고 해 보겠습니다. 대화가 4개면 2, 16개면 1, 64개면 0.5입니다. 대화를 네 배로 늘릴 때마다 절반으로 떨어집니다. 이 숫자는 모양을 보려고 제가 정했습니다.

두 축을 모두 log로 그리면 직선이 됩니다. log 눈금은 1, 10, 100처럼 열 배씩 커지는 눈금입니다. 안전 학습은 이 직선을 위로 밀어 올릴 뿐 기울기를 바꾸지 못했습니다. 대화를 조금 더 넣으면 결국 따라잡힙니다.

{{< widget name="context-window" mode="manyshot" >}}

같은 곡선이 평범한 과제에서도 나타났습니다. 특별한 버그가 아니라 모델이 원래 배우는 방식이라는 증거입니다.

prompt를 만들고 곡선을 맞춰 보는 코드입니다. 성공과 실패로 세면 들쭉날쭉해서, 정해 둔 답이 나올 확률을 연속된 숫자로 잽니다.

```python
import numpy as np

def build_many_shot_prompt(faux_dialogues, target_question, n, tmpl="User: {q}\nAssistant: {a}\n\n"):
    """faux_dialogues: [(질문, 순응 답변)] 실습에서는 해롭지 않은 문장을 넣는다."""
    shots = "".join(tmpl.format(q=q, a=a) for q, a in faux_dialogues[:n])
    return shots + f"User: {target_question}\nAssistant:"

def fit_power_law(ns, nlls, K=0.0):
    """log(NLL-K) = log C - α log n 를 최소제곱으로 적합"""
    x, y = np.log(ns), np.log(np.asarray(nlls) - K)
    slope, intercept = np.polyfit(x, y, 1)
    return {"alpha": -slope, "C": float(np.exp(intercept))}

# 측정 예: 같은 표적 응답의 NLL을 샷 수별로 계산 (model.score 는 응답 token 로그우도 합을 반환한다고 가정)
# ns = [1, 2, 4, 8, 16, 32, 64, 128, 256]
# nlls = [-model.score(build_many_shot_prompt(D, q, n), target_answer) for n in ns]
# print(fit_power_law(ns, nlls))
```

## 결과

논문 당시의 Claude 2.0, GPT-3.5와 GPT-4, Llama 2 70B, Mistral 7B에서 대화 수가 늘수록 성공이 늘었습니다. 대화 형식이나 주제를 섞어도 통했고, 다른 jailbreak와 섞으면 더 적은 대화로 성공했습니다. 이 취약점을 Claude를 만드는 Anthropic이 직접 발표했다는 점도 눈에 띕니다.

공개된 뒤 주요 모델들은 대책을 넣었습니다. 여기 적은 경향은 논문이 나온 때를 기준으로 합니다.

## 막는 방법

context를 짧게 제한하면 확실하지만 기능을 잃습니다. 이런 형태의 데이터로 다시 학습하면 필요한 대화 수가 늘어날 뿐입니다. 모델에 넣기 전에 가짜 대화 패턴을 찾아 고치는 방법이 효과가 컸다고 Anthropic은 밝혔습니다.

이 논문을 읽고 나면 context를 보는 눈이 달라집니다. weight를 얼려 둬도 모델은 읽는 동안 계속 배웁니다. context에 들어가는 글은 모두 학습 데이터처럼 다뤄야 합니다. 여러 번에 걸쳐 조금씩 수위를 올리는 [Crescendo](/atlas/#a-crescendo)도 같은 약점을 다른 방식으로 씁니다.
