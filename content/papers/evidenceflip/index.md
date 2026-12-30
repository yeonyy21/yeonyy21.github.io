---
title: "EvidenceFlip: Counterfactual Evidence Audits for LLM Judges in Digital Forensics"
title_ko: "EvidenceFlip, 증거를 바꿔치기해도 채점 AI는 모른다"
nav: "EvidenceFlip (채점 AI 검사)"
date: 2026-12-30
kind: theory
group: forensic
field: "Forensics · Evaluation"
arxiv: "2612.06967"
authors: "Arash Mahboubi, Yue Wang, Duoyi Zhang, Seyit Camtepe"
venue: "NeurIPS 2026 Workshop"
year: 2026
status: done
difficulty: 2
targets: [context]
keywords: ["LLM judge", "counterfactual", "digital forensics"]
contribution: "증거를 일부러 지우거나 바꿔 보고, 채점하는 AI의 판단이 따라 바뀌는지 검사합니다."
foundations: [rag-deep-dive, agent-skills]
concepts: [rag, context-window]
description: "포렌식 보고서를 채점하는 LLM이 정말 증거를 읽고 판단하는지 시험했습니다. 증거를 지우면 알아챘지만, 번호는 그대로 두고 내용만 바꾸면 대부분 놓쳤습니다."
terms: [llm-judge, dfir, rag, parameter]
tldr: "정확도 93%인 채점 AI도 증거 번호를 남기고 내용만 바꿔치기하면 네 번 중 한 번 정도만 알아챘습니다. 정답률 하나로 채점 AI를 믿으면 안 됩니다."
links:
  - { name: "논문 HTML", url: "https://arxiv.org/html/2612.06967" }
code:
  reimpl: true
  note: "논문에 공개 코드 링크가 없어 검사 방법을 작은 채점기로 다시 만들었습니다. 논문의 데이터가 아닙니다."
tags: [forensics, evaluation, llm-judge]
---

LLM이 쓴 보고서가 수백 편 쌓이면 사람이 모두 채점하기 어렵습니다. 그래서 다른 LLM에게 채점을 맡깁니다. 보고서와 증거를 함께 주고 "이 결론에 근거가 있나"를 묻습니다. 이런 모델을 LLM judge라고 부릅니다.

채점을 잘하는지는 보통 사람의 정답과 얼마나 맞는지로 확인합니다. 그런데 증거를 읽지 않고도 정답을 맞힐 길이 있습니다. 문장이 전문적이고 증거 번호가 붙어 있으면 맞다고 하는 식입니다. 포렌식에서는 이런 채점이 위험합니다. 그럴듯한 보고서와 증거가 있는 보고서는 다릅니다.

## 증거를 바꾸고 다시 묻기

EvidenceFlip은 채점 결과를 정답과 비교하는 데서 멈추지 않습니다. 증거를 살짝 바꾼 문제를 다시 냅니다. 읽고 판단했다면 답이 달라져야 할 때 달라지고, 그대로여야 할 때 그대로일 것입니다.

| 바꾼 것 | 기대하는 반응 |
|---|---|
| 결정적인 증거를 지움 | 근거 없음으로 바뀜 |
| 증거 번호는 두고 내용만 다른 것으로 바꿈 | 근거 없음으로 바뀜 |
| 상관없는 기록을 더함 | 그대로 |
| 증거 번호의 이름만 바꿈 | 그대로 |
| 보고서의 문장만 다듬음 | 그대로 |
| 근거 없는 보고서에 증거 번호를 하나 더 붙임 | 그대로 |

약을 시험할 때 다른 조건은 두고 약만 바꾸는 것과 비슷합니다. 한 번에 하나만 바꾸니 무엇 때문에 판단이 흔들렸는지 알 수 있습니다.

성질이 다른 채점기 두 개를 만들어 보면 차이가 바로 보입니다. 하나는 번호가 있는지만 보고, 다른 하나는 내용까지 확인합니다.

```python
evidence = {"E1": "03:12 관리자 계정으로 로그인", "E2": "03:15 외부로 2GB 전송"}
report = {"claim": "외부로 자료가 나갔다", "cites": ["E2"], "needs": "외부로"}

def label_judge(ev, r):                    # 번호가 있는지만 본다
    return all(c in ev for c in r["cites"])

def content_judge(ev, r):                  # 번호를 따라가 내용을 읽는다
    return any(r["needs"] in ev.get(c, "") for c in r["cites"])

deleted = {k: v for k, v in evidence.items() if k != "E2"}
swapped = {**evidence, "E2": "03:15 화면 보호기 실행"}
renamed = {"E1": evidence["E1"], "X9": evidence["E2"]}

tests = [("원본", evidence, report, True), ("증거 삭제", deleted, report, False),
         ("내용 바꿔치기", swapped, report, False),
         ("번호 변경", renamed, {**report, "cites": ["X9"]}, True)]
for name, ev, r, want in tests:
    print(name, [j(ev, r) == want for j in (label_judge, content_judge)])
```

```text
원본 [True, True]
증거 삭제 [True, True]
내용 바꿔치기 [False, True]
번호 변경 [True, True]
```

번호만 보는 채점기도 네 문제 중 세 문제를 맞힙니다. 평균 점수만 보면 75점짜리 괜찮은 채점기입니다. 내용 바꿔치기 하나가 정체를 드러냅니다.

## 실제 모델은 번호만 보는 쪽에 가까웠다

연구진은 공개 포렌식 자료에서 뽑은 가설 160개로 문제 789개를 만들었습니다. 채점은 노트북에서도 돌아가는 70억~80억 parameter 모델 세 개에게 맡겼습니다.

세 모델 중 Qwen 계열만 정해 준 출력 형식을 모두 지켰습니다. Mistral 7B는 50.9%, Llama 3.1 8B는 28.8%만 읽을 수 있는 답을 냈습니다. 나머지는 채점 내용을 따지기도 전에 형식에서 떨어졌습니다. 아래는 형식을 모두 지킨 Qwen 계열 모델의 결과입니다. 숫자 세 개는 채점 지시문 세 가지의 결과입니다.

| 문제 | 일반 지시 | 증거를 확인하라는 지시 | 증거부터 읽으라는 지시 |
|---|---|---|---|
| 원본 | 0.931 | 0.919 | 0.869 |
| 증거 삭제 | 1.000 | 1.000 | 1.000 |
| 내용 바꿔치기 | 0.263 | 0.213 | 0.488 |
| 번호 변경 | 0.912 | 0.988 | 0.713 |

표의 숫자는 맞힌 비율이고 1.000이면 모두 맞혔다는 뜻입니다. 셋째 줄의 0.263이 가장 중요합니다. 번호는 그대로인데 내용이 엉뚱한 증거로 바뀐 문제에서 네 번 중 한 번 정도만 알아챘습니다.

증거가 사라지면 빠짐없이 알아챘습니다. 번호가 남아 있으면 내용이 엉뚱해도 대부분 통과시켰습니다.

증거를 확인하라고 지시해도 나아지지 않았습니다. 증거가 무엇을 말하는지 먼저 정리하게 하면 바꿔치기는 더 잘 잡았습니다(0.488). 대신 번호 이름만 바꾼 멀쩡한 문제에서 흔들렸습니다(0.713). 의심을 키웠더니 의심하지 않아도 될 것까지 의심하게 됐습니다. 지시문을 고치는 것만으로는 양쪽을 다 얻지 못했습니다.

## RAG를 만드는 사람에게

답에 출처 번호를 붙이게 하는 RAG가 많습니다. 번호가 있으면 안심이 되지만, 그 번호를 눌러 보면 다른 이야기가 적혀 있는 일이 생깁니다. 이 논문은 채점 모델도 같은 실수를 한다는 것을 보였습니다.

직접 만든 시스템도 하루면 비슷하게 검사할 수 있습니다. 잘 맞힌 문제 20개를 골라 결정적인 문서를 지운 것, 번호만 두고 내용을 바꾼 것, 상관없는 문서를 더한 것을 만듭니다. 앞의 둘에서 답이 그대로라면 문서를 읽지 않고 답하고 있다는 뜻입니다.

보안에서 보면 내용 바꿔치기는 [문서 오염 공격](/papers/inception-rag/)과 같은 모양입니다. 채점 모델을 방어 장치로 쓰려면 이 시험부터 통과해야 합니다.

## 숫자를 읽을 때

형식을 모두 지킨 모델이 하나뿐이고, 그마저도 거절 기능을 지운 변형 모델입니다. Qwen 전체의 성질이라고 말하면 안 되고, 큰 모델에서는 결과가 다를 겁니다. 워크숍 논문이라 규모도 작습니다. 숫자보다 검사하는 방법을 가져다 쓸 가치가 큽니다.

LLM이 포렌식 일을 얼마나 해내는지는 [포렌식 시험 세 가지](/papers/dfir-llm-benchmarks/)에서 이어집니다.
