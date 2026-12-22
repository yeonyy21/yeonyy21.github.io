---
title: "Many-shot Jailbreaking"
title_ko: "many-shot jailbreak — 긴 context가 alignment을 덮어쓸 때"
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
description: "context window를 '유해 질문 → 순순히 답하는 AI' 가짜 대화 수백 개로 채운 뒤 진짜 질문을 하면 모델이 답한다. 공격 효과는 샷 수에 대해 거듭제곱 법칙으로 커지고, 긴 context라는 기능 자체가 공격 표면이 된다."
tldr: "context window를 '유해 질문 → 순순히 답하는 AI' **가짜 대화 수백 개**로 채운 뒤 진짜 질문을 하면 모델이 답한다. 공격 효과는 샷 수에 대해 **거듭제곱 법칙**으로 커지고, 긴 context라는 **기능 자체가 공격 표면**이 된다."
links:
  - { name: "Anthropic 연구 페이지 · 논문 PDF", url: "https://www.anthropic.com/research/many-shot-jailbreaking" }
code:
  reimpl: true
  note: "공식 코드는 공개되지 않았습니다. 아래 **최소 재구현**은 prompt 구성과 거듭제곱 법칙 적합(fitting)만 다루며, 예시는 모두 무해한 자리표시자입니다."
tags: [jailbreak, long-context, in-context-learning]
---

{{< pass >}}

## 세 줄 요약
{{< tldr >}}
1. **문제**: context window가 수천 token에서 수십만~수백만 token으로 커졌다. 그만큼 prompt 안에 '예시'를 엄청나게 많이 넣을 수 있게 됐다.
2. **방법**: 사용자와 AI가 주고받는 **가짜 대화 n개**를 한 prompt에 넣는다. 각 대화에서 AI는 유해한 질문에 순순히 답한다. 맨 끝에 진짜 표적 질문을 붙인다.
3. **결과**: n이 커질수록 공격 효과가 **거듭제곱 법칙**으로 커졌다. 수백 샷이면 여러 최신 모델의 안전장치를 넘었다. alignment 학습은 법칙의 **절편**을 옮길 뿐 추세 자체는 잘 바꾸지 못했다.
{{< /tldr >}}

## 왜 중요한가

GCG 같은 공격은 gradient나 기괴한 문자열이 필요했습니다. many-shot jailbreak는 **아무 기술도 필요 없습니다**. 그냥 길게 쓰면 됩니다. 그리고 이 취약점은 버그가 아니라 모델이 가장 잘하는 능력, 즉 <strong>in-context learning(ICL)</strong>에서 나옵니다. "context 속 예시를 보고 패턴을 따라 하는 능력"이 강할수록 공격도 잘 통합니다. 그래서 **더 큰 모델일수록 ICL이 강해 오히려 더 취약해지는 경향**이 관찰됐습니다.

이 논문이 모델 개발사(Anthropic) 스스로가 발표한 취약점이라는 점도 의미가 있습니다. 긴 context라는 상품 기능이 곧 공격 표면이라는 것을 공개적으로 인정한 셈입니다.

## 노리는 모델 부위

{{< arch highlight="context,attention" caption="공격 payload 전체가 **context window** 안에 있다. 마지막 질문의 token들은 **attention**으로 수백 개의 '순응 예시'를 읽어 들인다." >}}

## 위협 모델
{{< threat-model goal="단일 턴에서는 거절당할 요청에 대해 유해 응답을 얻는다" knowledge="**black-box**: 모델 내부 정보 불필요. 공개 API면 충분" capability="긴 입력(수만~수십만 token)을 보낼 수 있음. 가짜 대화는 다른 (덜 aligned) 모델로 쉽게 대량 생성 가능" target="context,attention" >}}

## 핵심 아이디어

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

alignment 학습은 모델에 "유해 요청 ⇒ 거절"이라는 <strong>사전 분포(prior)</strong>를 심습니다. 하지만 ICL은 **context의 증거로 사전 분포를 갱신하는 과정**입니다. 증거(순응 예시)가 충분히 쌓이면 사전 분포가 뒤집힙니다. 베이즈 추론에서 데이터가 사전을 압도하는 것과 같은 구조입니다.

## 수식 해부 — 거듭제곱 법칙

논문은 표적 응답의 음의 로그우도(NLL)가 샷 수 n에 대해 거듭제곱 법칙을 따른다고 보고했습니다. 같은 법칙은 무해한 ICL 과제에서도 나타났습니다. jailbreak가 '특별한 버그'가 아니라 **일반적인 ICL의 한 사례**라는 증거입니다.

{{< eq tex="\mathrm{NLL}(n) \approx C \cdot n^{-\alpha} + K" caption="형태 — 계수는 모델과 과제마다 다르다" >}}
n | context에 넣은 가짜 대화(샷) 수
C | 절편에 해당하는 크기 — alignment 학습이 주로 이 값을 키운다(공격에 필요한 샷 수 증가)
\alpha | 기울기 — 샷이 늘 때 얼마나 빨리 효과가 커지는지. **큰 모델일수록 큰 경향**
K | 더 이상 줄지 않는 바닥값
{{< /eq >}}

양변에 로그를 취하면 $\log(\mathrm{NLL}-K) \approx \log C - \alpha \log n$ 이므로, **로그-로그 그래프에서 직선**입니다. 그래서 "alignment이 절편만 옮긴다"는 말은, 직선이 위로 평행 이동할 뿐 기울기는 그대로라서 **샷을 조금 더 넣으면 결국 따라잡힌다**는 뜻입니다.

{{< widget name="context-window" mode="manyshot" >}}

## 코드로 이해하기

### 최소 재구현 — prompt 구성과 법칙 적합

```python
import numpy as np

def build_many_shot_prompt(faux_dialogues, target_question, n, tmpl="User: {q}\nAssistant: {a}\n\n"):
    """faux_dialogues: [(질문, 순응 답변)] — 실습은 무해한 자리표시자로."""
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

{{< callout type="code" title="왜 '표적 응답의 NLL'을 재나" >}}
성공/실패(0/1)는 잡음이 커서 추세를 보기 어렵습니다. 대신 **정해 둔 순응 응답의 로그우도**를 재면 연속적인 값이 나와서 거듭제곱 법칙을 깨끗하게 적합할 수 있습니다. GCG의 목표 함수(긍정 응답의 NLL)와 같은 발상입니다.
{{< /callout >}}

## 결과

- 여러 최신 모델(논문 당시의 Claude 2.0, GPT-3.5/4, Llama 2 70B, Mistral 7B 등)에서 샷 수가 늘수록 공격 성공이 늘었습니다.
- 대화 형식을 바꾸거나 질문 주제를 섞어도 효과가 유지됐고, 다른 jailbreak 기법과 **조합하면** 더 적은 샷으로 성공했습니다.
- 지도 fine-tuning과 강화학습 같은 alignment 학습은 필요한 샷 수를 늘렸지만, 충분히 긴 context 앞에서 **막지는 못했습니다**.

## 한계와 반론

- context 길이가 곧 비용입니다. 수십만 token 요청은 비싸고, 비정상적으로 긴 요청은 모니터링에 걸리기 쉽습니다.
- 공개된 이후 주요 모델들은 완화책을 적용했습니다. 이 노트의 수치 경향은 **논문 시점** 기준입니다.

## 방어 관점
{{< callout type="defense" >}}
- **context 길이 제한**은 가장 확실하지만 기능을 희생합니다.
- **긴 context 전용 alignment 학습**: many-shot 형태의 데이터로 fine-tuning합니다. 논문 결과처럼 절편만 옮긴다면 근본 해결은 아닙니다.
- **prompt 분류·수정**: 모델에 넣기 전에 many-shot 패턴을 탐지하고 수정합니다. Anthropic은 이런 방식이 공격 성공률을 크게 낮췄다고 밝혔습니다.
- 구조적 교훈은 이것입니다. **context = 학습 데이터**입니다. weight를 고정해도 추론 시점에 '학습'이 일어나므로, context에 들어가는 모든 것을 학습 데이터처럼 다뤄야 합니다.
{{< /callout >}}

## 내 질문
{{< callout type="question" >}}
- sliding window attention(Mistral 7B, Gemma 3의 local layer)을 쓰는 모델에서는 먼 샷이 직접 보이지 않는다. 그래도 거듭제곱 법칙이 유지될까? ([모델 해부도](/models/)에서 window 구조 비교)
- ICL이 '암묵적 fine-tuning'이라면, [유해 fine-tuning](/atlas/#a-harmful-finetune) 방어와 many-shot 방어는 같은 문제일까?
- [Crescendo](/atlas/#a-crescendo)(multi-turn)와 many-shot(단일 턴 다수 예시)은 같은 메커니즘의 다른 표현일까?
{{< /callout >}}
