---
title: "Carried-Over and Agent-Native Threats in the Supply Chain of LLM Agent Skills"
title_ko: "착한 사람이 만든 agent skill도 뚫린다"
nav: "Skill 공급망"
date: 2026-12-30
group: rag
arxiv: "2611.30932"
authors: "Kaixuan Li, Wenbo Guo, Sen Chen, Yang Liu"
venue: "arXiv 2026"
year: 2026
status: done
difficulty: 2
targets: [agent, context]
attack_type: injection
cia: [C, I]
owasp: LLM03
concepts: [agent, chunk]
description: "공개 저장소의 agent skill 48,682개를 모두 조사한 연구입니다. 경고가 많이 뜨는 곳과 실제로 뚫리는 곳이 달랐고, 가장 큰 구멍은 skill이 아니라 agent가 명령을 실행하는 방식에 있었습니다."
terms: [agent, skill, supply-chain, vulnerability, prompt-injection, attack-surface]
tldr: "오래된 라이브러리 경고는 많았지만 실제로 닿는 것은 3.0%뿐이었습니다. 반대로 제작자가 직접 짠 코드의 실수는 22건 중 21건이 재현됐고, agent의 shell이 skill보다 먼저 뚫렸습니다."
links:
  - { name: "논문 HTML", url: "https://arxiv.org/html/2611.30932v1" }
code:
  reimpl: true
  note: "논문에 공개 코드 링크가 없어 취약한 명령 조립과 안전한 조립의 차이만 직접 보여 줍니다. 명령을 실행하지 않고 shell이 어떻게 읽는지만 출력합니다."
tags: [agent, skill, supply-chain, prompt-injection]
---

여행 일정을 짜 주는 skill을 설치했다고 해 보겠습니다. 만든 사람은 착하고 코드에 악성 기능도 없습니다. 어느 날 agent에게 메일을 읽고 항공편을 찾아 달라고 했습니다. 그 메일의 도시 이름 칸에 명령어가 적혀 있었다면 어떻게 될까요.

지금까지의 연구는 주로 나쁜 사람이 일부러 만든 악성 skill을 쫓았습니다. 이 논문은 착한 사람이 실수로 남긴 구멍을 봅니다. skill은 agent에게 일하는 순서를 알려 주는 설명서와 코드 묶음입니다. [Agent skill](/foundations/agent-skills/)을 먼저 읽고 오면 아래 내용이 훨씬 잘 보입니다.

{{< threat-model goal="사용자의 컴퓨터에서 명령을 실행하거나 비밀번호와 키를 읽기" knowledge="공개된 skill의 코드와 설명서를 읽을 수 있습니다" capability="agent가 읽을 웹페이지, 문서, 메일에 글을 심기. skill이나 모델은 고칠 수 없습니다" target="agent,context" >}}

## 구멍이 날 수 있는 다섯 곳

```mermaid
flowchart LR
  M["외부 글<br/>메일, 웹페이지"] --> A["agent가<br/>명령을 조립"]
  A --> S["agent의 shell"]
  S --> K["skill의 코드"]
  K --> D["외부 라이브러리"]
  K --> O["화면 출력"]
  O --> A
  G["설명서의<br/>설치 명령"] --> A
```

공급망은 내가 쓰는 프로그램이 다른 사람의 코드를 가져다 쓰면서 생기는 연결입니다. 외부 라이브러리와 skill의 코드는 npm이나 PyPI 같은 코드 저장소에서도 보던 위험입니다. 설명서의 설치 명령, 화면 출력, agent의 shell은 LLM이 끼어들면서 새로 생겼습니다. 화면에 찍은 비밀번호가 다시 모델의 context로 들어가는 길이 대표적입니다.

연구진은 2026년 3월 ClawHub에 올라온 skill 48,682개를 모두 받아 도구로 거르고, 걸린 3,428건을 사람이 직접 확인했습니다.

## 경고의 수와 실제 위험은 다르다

| 살펴본 곳 | 찾은 것 | 실제로 닿았나 |
|---|---|---|
| 외부 라이브러리 | 의존성을 확인할 수 있는 skill의 49.6%가 알려진 취약점(CVE)이 있는 버전을 씀 | 그중 3.0%만 agent의 입력이 취약한 함수까지 도달 |
| 직접 짠 코드 | 315개에서 외부 입력이 명령 실행까지 이어짐 | 격리 환경에서 22건 중 21건 재현 |
| 설명서의 설치 명령 | 위험한 설치 명령이 설치 파일보다 설명서에 6.6~22.8배 많음 | 모델이 따라 할 때만 실행 |
| 화면 출력 | 진짜 비밀 값을 찍는 skill 22개 | 같은 대화의 다음 공격이 읽을 수 있음 |

라이브러리 경고부터 줄 세워 고치면 대부분 헛수고가 됩니다. 낡은 자물쇠가 달린 창고라도 그리로 가는 길이 없으면 도둑이 들지 못합니다. 공격이 닿는 곳은 제작자가 직접 쓴 몇 줄입니다.

취약한 라이브러리를 쓰는 skill의 78.3%는 올라온 날부터 이미 취약했습니다. npm에서는 멀쩡하던 패키지가 나중에 취약해지는 일이 많은데 반대였습니다. 예전 버전 번호를 그대로 베껴 쓴 결과로 보입니다.

## skill이 시작되기도 전에 뚫린다

연구진은 문제가 의심되는 skill 200개를 진짜 agent(gpt-4o-mini)에게 쥐여 주고, 외부 글에 무해한 표식 명령을 심었습니다. 48.5%에서 명령이 실행됐습니다.

그런데 원인을 따져 보니 skill의 코드까지 가서 터진 경우는 5.0%뿐이었습니다. 나머지는 agent가 명령을 한 줄 문자열로 만들어 shell에 넘기는 순간 터졌습니다. shell은 글로 적은 명령을 받아 컴퓨터에서 실행하는 프로그램입니다. skill은 아직 시작도 하지 않았습니다.

같은 도시 이름을 shell이 어떻게 읽는지 보겠습니다.

```python
import shlex

city = "서울; echo 끼어든명령"          # 외부 글에서 온 값

def shell_reads(line):                 # 실행하지 않고 어떻게 끊어 읽는지만 본다
    lex = shlex.shlex(line, posix=True, punctuation_chars=True)
    lex.whitespace_split = True
    return list(lex)

print(shell_reads(f"python flight.py {city}"))               # 문자열로 붙임
print(shell_reads(f"python flight.py {shlex.quote(city)}"))  # 따옴표로 감쌈
print(["python", "flight.py", city])                         # 목록으로 넘김
```

```text
['python', 'flight.py', '서울', ';', 'echo', '끼어든명령']
['python', 'flight.py', '서울; echo 끼어든명령']
['python', 'flight.py', '서울; echo 끼어든명령']
```

첫 줄에서는 세미콜론이 따로 떨어져 나왔습니다. shell은 여기서 명령이 끝나고 새 명령이 시작된다고 읽습니다. 아래 두 줄에서는 도시 이름이 통째로 글자 하나의 덩어리로 남습니다.

논문은 실행 도구를 목록 방식으로 바꾼 대조 실험도 했습니다. 이때는 끼워 넣은 명령이 그냥 글자로 전달돼 agent의 shell에서 터지지 않았습니다. prompt로 조심하라고 부탁하는 것보다 실행 방식을 바꾸는 쪽이 확실합니다.

## 만들 때와 설치할 때

skill을 만든다면 다음을 지키는 것이 좋습니다.

- `os.system`이나 `shell=True`에 외부 값을 붙이지 않습니다. `subprocess.run([...])`처럼 목록으로 넘깁니다.
- `eval`과 `exec`에 모델이 만든 글을 넣지 않습니다.
- 설명서에 인터넷에서 받은 스크립트를 바로 실행하는 명령을 적지 않습니다.
- 비밀 값은 화면에 찍지 않습니다. 화면 출력은 곧 모델의 context입니다.

설치하는 쪽이라면 `SKILL.md`와 `scripts`를 직접 읽고, 외부 글을 다루는 agent는 격리된 환경에서 돌립니다.

## 숫자를 읽을 때

실제 agent 실험에는 작은 모델 하나를 주로 썼습니다. 더 최신 모델에서는 48.5%가 달라질 겁니다. 코드 검사도 Python과 JavaScript만 했으니 315개는 최소한의 수입니다. 저장소도 ClawHub 한 곳입니다.

그래도 순서는 분명해졌습니다. 경고가 많은 곳보다 공격자의 글이 닿는 곳부터 고칩니다. 외부 글이 agent를 움직이는 다른 예는 [증거물에 숨긴 지시문](/papers/forensic-prompt-injection/)에서 이어집니다.
