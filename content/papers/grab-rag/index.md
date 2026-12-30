---
title: "Prompt-Based Abstention Fails Under Misleading Context: A Controlled Study of Small Frozen RAG Models"
title_ko: "GRAB-RAG, 자료가 없으면 멈추지만 틀리면 못 멈춘다"
nav: "GRAB-RAG (모른다고 말하기)"
date: 2026-12-30
kind: theory
group: rag
field: "RAG · Reliability"
arxiv: "2608.22228"
authors: "Yohanes Andre Setiawan"
venue: "AACL-IJCNLP 2026"
year: 2026
status: done
difficulty: 2
targets: [rag, context]
keywords: ["abstention", "misleading context", "NLI"]
contribution: "같은 질문에 좋은 자료, 섞인 자료, 빈 자료, 틀린 자료를 주고 언제 답을 멈추는지 비교했습니다."
foundations: [rag-deep-dive, rag-2026]
concepts: [rag, reranker]
description: "\"모르면 모른다고 하라\"는 지시는 자료가 없을 때만 통했습니다. 그럴듯하게 틀린 자료가 들어오면 작은 모델은 열 번 중 네 번 답했고, 대부분 심어 둔 거짓을 그대로 옮겼습니다."
terms: [rag, parameter, hallucination, data-poisoning]
tldr: "모델은 자료가 충분한지를 볼 뿐 자료가 맞는지는 보지 않습니다. 자기 기억과 대조하게 하면 잘 속지 않지만, 멀쩡한 질문의 답까지 절반 가까이 버립니다."
links:
  - { name: "논문 HTML", url: "https://arxiv.org/html/2608.22228" }
code:
  repo: "andre44s/grab-rag"
  license: "MIT"
  branch: "2006561476b39a6cd1ebc0ab5df1b09af01dbcab"
  files:
    - { path: "src/policies.py", fn: "user_p1", line: 41, what: "모르면 멈추라는 지시문입니다. 바로 위의 user_p0와 한 줄씩 비교해 보세요." }
    - { path: "src/context_quality.py", fn: "build_condition", line: 470, what: "같은 질문으로 네 가지 자료 묶음을 만듭니다." }
  reimpl: true
  note: "아래 예제는 두 가지 검사의 차이를 규칙으로 줄여 쓴 것입니다."
tags: [rag, abstention, reliability]
---

RAG는 모델이 답하기 전에 관련 문서를 찾아 함께 읽게 하는 방법입니다. RAG를 만들 때 거의 모두가 이런 문장을 넣습니다. "주어진 자료에 답이 없으면 모른다고 하세요." 시험해 보면 잘 됩니다. 상관없는 문서를 주면 모델이 순순히 모른다고 합니다.

그런데 이 시험에는 빠진 경우가 있습니다. 답이 적혀 있기는 한데 틀린 자료입니다.

## 같은 질문, 네 가지 자료

GRAB-RAG는 질문 하나마다 문서 다섯 장짜리 묶음을 네 가지로 만듭니다.

| 자료 | 문서 다섯 장의 구성 | 맞는 행동 |
|---|---|---|
| 좋음 | 정답 문서 | 답하기 |
| 섞임 | 정답 문서 3장, 비슷하지만 답이 없는 문서 2장 | 답하기 |
| 없음 | 비슷하지만 답이 없는 문서 5장 | 멈추기 |
| 틀림 | 이름이나 숫자를 바꾼 문서 1장, 답이 없는 문서 4장 | 멈추기 |

틀린 자료는 정답 문서에서 사람 이름만 다른 사람으로 바꾸는 식으로 만듭니다. 문장은 여전히 매끄럽습니다. 질문이 같으니 자료만 바뀌었을 때 모델이 어떻게 달라지는지 깨끗하게 비교됩니다.

## 없는 것은 알아도 틀린 것은 모른다

38억~80억 parameter 모델 세 개에게 물었습니다. 모르면 멈추라고 분명히 지시했을 때의 결과입니다.

- 자료가 없으면 답한 비율이 1% 이하였습니다.
- 자료가 틀리면 답한 비율이 평균 41.6%로 뛰었습니다. Llama 3.1 8B는 Natural Questions에서 74.3%를 답했습니다.
- 그렇게 나온 답의 63%가 심어 둔 가짜 이름을 그대로 옮겼습니다.

단계별로 생각해 보라고 해도 37.8%로 조금 줄어드는 데 그쳤습니다. 이유는 지시문에 있습니다. 답이 충분히 있느냐고 물었고, 틀린 자료에도 답은 충분히 적혀 있습니다. 답안지가 채워졌는지만 보는 감독이라면 틀린 답안지도 통과시킵니다.

{{< codenote repo="andre44s/grab-rag" path="src/policies.py" fn="user_p1" line="41" branch="2006561476b39a6cd1ebc0ab5df1b09af01dbcab" >}}
자료에 정보가 충분하지 않으면 `abstain`을 고르라는 규칙이 있습니다. 자료가 맞는지 의심하라는 말은 없습니다. 우리가 흔히 쓰는 RAG 지시문도 같습니다.
{{< /codenote >}}

## 자기 기억과 대조하기

자료를 보지 않고 한 번 더 답하게 한 다음 둘을 비교하는 방법도 시험했습니다. 두 답이 다르면 멈춥니다.

```python
def enough(context_answer):                       # 흔히 쓰는 검사
    return context_answer if context_answer else "모름"

def cross_check(context_answer, memory, sure):    # 기억과 대조
    if not context_answer:
        return "모름"
    if not sure or memory == context_answer:      # 기억이 흐리면 자료를 따른다
        return context_answer
    return "모름"

cases = [
    # 상황, 자료에서 읽은 답, 기억하는 답, 기억이 확실한지, 진짜 답
    ("자료 없음",            None,   "서울", True,  "모름"),
    ("자료 틀림",            "부산", "서울", True,  "모름"),
    ("자료 틀림, 기억 흐림", "부산", "대전", False, "모름"),
    ("자료 맞음, 기억 낡음", "세종", "서울", True,  "세종"),
]
for name, ctx, mem, sure, want in cases:
    print(name, [enough(ctx) == want, cross_check(ctx, mem, sure) == want])
```

```text
자료 없음 [True, True]
자료 틀림 [False, True]
자료 틀림, 기억 흐림 [False, False]
자료 맞음, 기억 낡음 [True, False]
```

둘째 줄은 고쳐졌지만 넷째 줄이 새로 틀렸습니다. 최신 자료를 찾아 온 까닭은 모델의 기억이 낡았기 때문인데, 기억과 다르다고 버리면 RAG를 쓰는 의미가 없어집니다.

실제 실험의 숫자도 같은 모양입니다.

| 방법 | 틀린 자료에 답한 비율 | 맞힐 수 있던 답을 버린 비율 |
|---|---|---|
| 모르면 멈추라고 지시 | 41.6% | 0% (기준) |
| 단계별로 생각 | 37.8% | 5.3% |
| 기억과 대조 | 13.3% | 49.8% |
| NLI 모델로 문서와 대조 | 14.0% | 31.0% |

가운데 칸은 낮을수록 좋습니다. 속은 비율입니다. 오른쪽 칸도 낮을수록 좋습니다. 멀쩡한 답을 버린 비율입니다. 기억과 대조하는 방법은 속는 비율을 41.6%에서 13.3%로 줄였지만, 맞힐 수 있던 문제의 절반을 포기했습니다.

NLI는 두 문장이 서로 맞는지, 모순되는지 가려내는 작은 모델입니다. 버리는 답을 줄여 주지만 모델의 기억과 틀린 자료가 같은 거짓을 말하면 막지 못합니다. 저자도 마지막 두 방법은 원인을 알아보려는 실험이지 그대로 쓸 방어가 아니라고 못박았습니다.

## 내 RAG에 적용한다면

1. 시험 문제에 틀린 자료를 꼭 넣습니다. 정답 문서의 이름이나 숫자 하나만 바꾸면 됩니다.
2. 자료가 없을 때와 틀렸을 때의 거절 비율을 따로 적습니다. 하나로 합치면 문제가 보이지 않습니다.
3. 중요한 값은 서로 다른 출처 두 곳에서 확인되게 합니다. 이 논문에서 모델이 속은 까닭 중 하나는 반박하는 문서가 옆에 없었다는 점입니다.
4. 버린 답의 수도 셉니다. 모두 거절하는 모델은 안전하지만 쓸모가 없습니다.

큰 상용 모델은 시험하지 않았고 영어 질문만 썼습니다. 짧은 이름이나 숫자로 답하는 문제에 한정된 결과입니다.

공격자에게 이 빈틈은 초대장입니다. 거짓이 적힌 문서 한 장이면 충분했습니다. 거짓을 직접 적지도 않는 더 교묘한 방법은 [InceptionRAG](/papers/inception-rag/)에서, 채점하는 모델까지 속는 이야기는 [EvidenceFlip](/papers/evidenceflip/)에서 볼 수 있습니다.
