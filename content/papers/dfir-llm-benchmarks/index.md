---
title: "DFIR-Metric: A Benchmark Dataset for Evaluating Large Language Models in Digital Forensics and Incident Response"
title_ko: "LLM은 포렌식을 얼마나 할 수 있을까, 시험 세 가지"
nav: "포렌식 시험 세 가지"
date: 2026-12-30
kind: theory
group: forensic
field: "Forensics · Benchmark"
arxiv: "2505.19973"
authors: "Bilel Cherif, Tamas Bisztray, Richard A. Dubniczky, Aaesha Aldahmani, Saeed Alshehhi, Norbert Tihanyi"
venue: "arXiv 2025"
year: 2025
status: done
difficulty: 2
targets: [agent, context]
keywords: ["DFIR", "benchmark", "audit log", "incident response"]
contribution: "지식, 실습, 디스크 분석을 나눠 시험해 아는 것과 할 줄 아는 것의 차이를 드러냈습니다."
foundations: [rag-agents, agent-skills]
concepts: [agent, rag]
description: "포렌식 지식 시험은 90점을 넘는 LLM이 디스크에서 파일을 찾는 실습에서는 거의 0점을 받았습니다. DFIR-Metric, AuditBench, SIR-Bench가 잰 결과를 나란히 읽습니다."
terms: [dfir, rag, agent, hallucination]
tldr: "객관식은 잘 풀고 실습은 거의 못 합니다. 로그를 보여 주면 멀쩡한 활동까지 공격이라고 하는 경향도 강합니다. 세 시험을 함께 봐야 LLM에게 맡길 일과 맡기지 말 일이 보입니다."
links:
  - { name: "DFIR-Metric 논문", url: "https://arxiv.org/abs/2505.19973" }
  - { name: "AuditBench 논문", url: "https://arxiv.org/abs/2606.10281" }
  - { name: "SIR-Bench 논문", url: "https://arxiv.org/abs/2604.12040" }
  - { name: "GenDFIR 논문", url: "https://arxiv.org/abs/2409.02572" }
code:
  repo: "aanand300/auditlogsbench"
  branch: "369ad441f2876245d0db19990c77ccbcb74a0a3a"
  files:
    - { path: "README.md", fn: "데이터 안내", line: 1, what: "AuditBench의 로그와 정답, 실험 코드가 어디 있는지 적혀 있습니다. 로그만 따로 써도 됩니다." }
  reimpl: true
  note: "아래 예제는 논문의 표에 적힌 숫자로 경보의 정확도를 다시 계산합니다."
tags: [forensics, dfir, benchmark, logs]
---

DFIR은 디지털 포렌식과 침해 사고 대응을 묶어 부르는 말입니다. 해킹당한 컴퓨터에서 흔적을 찾고, 무슨 일이 있었는지 시간순으로 맞추고, 더 번지지 않게 막는 일입니다.

로그를 읽고 요약하는 일이 많으니 LLM에게 맡기고 싶어집니다. 2024년에 나온 [GenDFIR](https://arxiv.org/abs/2409.02572)은 사고 기록을 RAG로 찾아 Llama 3.1 8B에게 타임라인을 쓰게 했습니다. 다만 합성 데이터로 한 실험이었습니다. 그 뒤로 어디까지 맡겨도 되는지 재는 시험이 여럿 나왔습니다. 성격이 다른 셋을 골라 나란히 보겠습니다.

| 시험 | 묻는 것 | 문제 |
|---|---|---|
| DFIR-Metric | 지식이 있고 실습도 되나 | 객관식 700개, CTF형 150개, 디스크 분석 500개 |
| AuditBench | 로그에서 공격을 골라내나 | 공격과 정상 활동 51가지 상황 |
| SIR-Bench | 경보를 따라 말하지 않고 조사하나 | 실제 사고 유형을 재현한 794건 |

CTF는 문제 속에 숨겨 둔 정답 문자열을 찾아내는 보안 대회입니다. 디스크 이미지는 컴퓨터 저장 장치를 통째로 복사한 파일입니다. 포렌식에서는 원본을 건드리지 않으려고 이 복사본을 분석합니다.

## 필기는 90점, 실기는 0점에 가깝다

DFIR-Metric은 같은 모델에게 세 가지 시험을 치르게 했습니다. GPT-4.1의 성적입니다.

| 시험 | 결과 |
|---|---|
| 자격증 수준의 객관식 700개 | 평균 92.75% |
| CTF형 문제 150개 | 47개 정답 |
| 디스크 이미지에서 문자열 찾기 510번 시도 | 1번 정답 |

마지막 시험은 Python 코드를 짜서 디스크 이미지에서 특정 글자가 든 파일을 찾고, 정해진 형식으로 답하는 일입니다. 가장 많이 맞힌 Claude 3.7 Sonnet도 5번이었습니다. 이미지에 없는 파일이나 명령어를 지어냈고, 찾는 방법이 맞아도 답의 형식을 조금 틀려 떨어졌습니다.

아는 것과 하는 것은 다른 능력입니다. 운전면허 필기시험에서 만점을 받았다고 곧바로 도로에 나갈 수는 없습니다. 포렌식 지식을 술술 말하는 모델이라도 분석까지 맡겨도 된다는 증거는 되지 않습니다. 2025년 봄까지의 모델로 한 시험이고, 도구를 쓰며 고쳐 나가는 agent가 아니라 한 번에 코드를 쓰게 했다는 점은 감안해야 합니다.

## 의심이 너무 많은 분석가

AuditBench는 운영체제가 남긴 감사 로그를 보여 줍니다. 어떤 프로그램이 어떤 파일을 열고 어디에 접속했는지 적힌 기록입니다.

공개 데이터 OpTC에서 로그 묶음이 공격인지 아닌지 고르게 했더니, 다섯 모델이 공격 5건을 모두 찾았습니다. 훌륭해 보이지만 정상 로그 145개 중 몇 개를 공격이라고 했는지 봐야 합니다.

```python
def alarm(found, attacks, false_alarm, normal):
    precision = found / (found + false_alarm)     # 울린 경보 중 진짜의 비율
    recall = found / attacks                      # 진짜 공격 중 찾은 비율
    return round(precision, 2), recall, round(false_alarm / normal, 3)

print("GPT-5         ", alarm(5, 5, 12, 145))
print("Gemini 2.5 Pro", alarm(5, 5, 116, 145))

# 정상 로그가 하루 10,000묶음, 공격이 1건이라면
for name, rate in (("GPT-5", 12 / 145), ("Gemini 2.5 Pro", 116 / 145)):
    print(name, "하루 오경보", round(10_000 * rate))
```

```text
GPT-5          (0.29, 1.0, 0.083)
Gemini 2.5 Pro (0.04, 1.0, 0.8)
GPT-5 하루 오경보 828
Gemini 2.5 Pro 하루 오경보 8000
```

Gemini 2.5 Pro는 정상 로그의 80%를 공격이라고 했습니다. 경보 121개 중 진짜는 5개입니다. 담당자는 하나를 찾으려고 헛경보를 스무 개 넘게 열어 봐야 합니다. GPT-5는 훨씬 낫지만 그래도 경보 세 개 중 두 개는 헛경보입니다. 셋째 줄부터는 제가 정한 가정으로 계산한 값인데, 현장의 정상 로그는 이보다 훨씬 많습니다. 공격이 드물수록 같은 실력이라도 헛경보의 비중이 커집니다.

모델들은 이름이 낯선 파일이나 양이 많은 활동을 보면 공격으로 모는 경향이 있었습니다. 큰 모델이 늘 낫지도 않았습니다. 로그를 "누가 무엇을 했다"는 짧은 관계로 바꿔 넣으면 모든 과제에서 좋아지는 모델도 있었고, 오히려 나빠지는 모델도 있었습니다.

## 경보를 따라 읽는 것은 조사가 아니다

"관리자 계정에서 이상한 로그인"이라는 경보를 받고 "관리자 계정이 침해됐습니다"라고 답하면 맞은 것처럼 보입니다. 새로 알아낸 것은 없습니다. SIR-Bench를 만든 AWS 연구진은 이것을 경보를 앵무새처럼 따라 한다고 표현합니다.

그래서 판정이 맞았는지와 함께, 경보에 없던 증거를 몇 개나 찾았는지 셉니다. 실제 사고의 유형을 격리된 클라우드에서 다시 일으켜 진짜 로그를 남기는 방법으로 문제를 만들었습니다.

연구진의 agent는 진짜 공격의 97.1%를 잡았고 헛경보의 73.4%를 걸러 냈습니다. 사건마다 새 증거를 평균 5.67개 찾았습니다. 그런데 전문가가 정리한 새 증거 전체와 견주면 41.9%입니다. 판정은 거의 다 맞히면서도 증거는 절반 넘게 놓쳤습니다. 자기 회사의 agent를 자기 시험으로 잰 결과라는 점도 함께 기억해야 합니다.

## 세 시험을 겹쳐 보면

| 맡길 만한 일 | 아직 사람이 해야 할 일 |
|---|---|
| 용어와 절차 설명 | 디스크에서 증거를 정확히 뽑기 |
| 많은 경보의 순서 정하기 | 경보가 진짜인지 확정하기 |
| 조사할 곳 제안하기 | 빠진 증거가 없는지 확인하기 |
| 확인한 사실로 초안 쓰기 | 보고서에 이름을 걸기 |

직접 만드는 도구를 시험한다면 세 논문에서 하나씩 빌려 오면 좋습니다. 지식 문제와 실습 문제를 따로 냅니다. 정상 자료를 공격 자료보다 훨씬 많이 넣습니다. 맞혔는지와 함께 새로 찾은 증거의 수를 셉니다.

세 시험에 빠진 것도 있습니다. 증거 안에 AI를 속이는 글이 들어 있는 경우입니다. [증거 속 prompt injection](/papers/forensic-prompt-injection/)이 그 빈자리를 다룹니다.
