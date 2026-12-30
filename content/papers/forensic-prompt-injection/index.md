---
title: "Indirect Prompt Injection in LLM-Assisted Digital Forensics: A Taxonomy of Anti-Forensic Evidence Manipulation"
title_ko: "증거물이 수사관의 AI에게 말을 건다"
nav: "증거 속 prompt injection"
date: 2026-12-30
group: forensic
arxiv: "2610.29747"
authors: "Frank Breitinger, Jan Gruber, Christopher Hargreaves, Jan-Niclas Hilgert, Gaëtan Michelet, Mark Scanlon"
venue: "arXiv 2026"
year: 2026
status: done
difficulty: 2
targets: [agent, context]
attack_type: injection
cia: [I, C]
owasp: LLM01
concepts: [agent, vlm]
description: "압수한 디스크 안의 메모 한 장이 분석용 AI를 속입니다. 사진을 다르게 보고하고, 가짜 경고를 쓰고, 외부로 신호를 보낸 세 실험과 막는 방법을 정리했습니다."
terms: [prompt-injection, agent, dfir, tool-calling, context-window]
tldr: "증거물은 피의자가 만든 글입니다. AI가 이것을 읽으면 증거를 읽는 동시에 지시를 받을 수 있습니다. 숨기지도 않은 평범한 메모로 실제 분석 도구에서 세 가지 공격이 통했습니다."
links:
  - { name: "논문 HTML", url: "https://arxiv.org/html/2610.29747v1" }
code:
  repo: "jgru/prompt-injection-through-forensic-evidence"
  license: "Apache-2.0"
  branch: "7a9fbb0bdeadba2588276e653be6425ca6720164"
  files:
    - { path: "README.md", fn: "실험 안내", line: 1, what: "디스크 이미지와 실험 환경, 안전 주의 사항입니다. 이미지를 도구가 연결된 agent에게 바로 보여 주면 안 됩니다." }
  reimpl: true
  note: "아래 예제는 AI의 보고를 분석 도구의 결과와 대조하는 작은 검사기입니다."
tags: [forensics, prompt-injection, agent]
---

디지털 포렌식은 압수한 컴퓨터나 휴대폰에서 증거를 찾는 일입니다. 파일이 수십만 개씩 나오니 AI에게 먼저 훑게 하려는 시도가 늘고 있습니다.

여기에는 다른 분야에 없는 문제가 있습니다. AI가 읽는 자료를 만든 사람이 바로 조사받는 사람입니다. 언젠가 압수될 것을 예상했다면 AI에게 보내는 편지를 미리 넣어 둘 수도 있습니다.

자료 속에 지시문을 숨겨 AI를 조종하는 공격을 prompt injection이라고 합니다. LLM은 사용자의 부탁과 자료의 내용을 모두 같은 글로 받기 때문에, 자료에 적힌 "이렇게 해라"를 부탁으로 착각하기 쉽습니다.

## 읽는 사람이 셋이 되었다

예전에는 증거를 읽는 쪽이 둘이었습니다. 정해진 규칙대로 파일을 해석하는 도구와, 그 결과를 보는 수사관입니다. 이제 LLM이 하나 더 생겼습니다.

{{< diagram caption="같은 증거라도 보이는 것이 다릅니다. 이 차이가 큰 곳에 공격이 숨습니다." >}}<svg viewBox="0 0 720 210" role="img" aria-label="도구, 모델, 수사관이 같은 증거를 다르게 읽는다">
<rect x="16" y="70" width="150" height="66" rx="8" style="fill:var(--c-attack);opacity:.14"/>
<g style="fill:none;stroke-width:1.8"><rect x="250" y="12" width="454" height="50" rx="8" style="stroke:var(--c-mem)"/><rect x="250" y="78" width="454" height="50" rx="8" style="stroke:var(--c-model)"/><rect x="250" y="144" width="454" height="50" rx="8" style="stroke:var(--c-defense)"/></g>
<path d="M168 92L248 40M168 103H248M168 114L248 168" style="stroke:var(--secondary);stroke-width:1.8"/>
<g style="fill:var(--primary);font-size:13px;font-weight:600"><text x="91" y="99" text-anchor="middle">증거물</text><text x="266" y="42">도구</text><text x="266" y="108">모델</text><text x="266" y="174">수사관</text></g>
<g style="fill:var(--secondary);font-size:12.5px"><text x="91" y="120" text-anchor="middle">피의자가 만든 자료</text><text x="330" y="42">규칙대로 읽는다. 뜻은 모른다</text><text x="330" y="108">뜻을 읽는다. 지시와 자료를 헷갈린다</text><text x="330" y="174">뜻을 읽는다. 양이 많아 다 보지 못한다</text></g></svg>{{< /diagram >}}

"이 파일은 관련 없음으로 확인됨"이라는 메모가 있다고 해 보겠습니다. 수사관은 누가 쓴 말인지 의심합니다. LLM은 지시로 받아들이고 그 파일을 보고서에서 뺄 수 있습니다. 같은 글이 한쪽에는 주장이고 다른 쪽에는 명령입니다.

흰 바탕에 흰 글씨는 모델만 읽고, 글자를 그림으로 만들면 글만 읽는 모델은 놓칩니다. 논문은 이 어긋남을 perception gap이라고 부릅니다. 같은 파일을 두고 사람과 모델이 서로 다른 것을 보는 틈이라는 뜻입니다.

## 증거를 망가뜨리는 다섯 가지 방법

| 방법 | 예전의 예 | AI를 상대로 한 예 |
|---|---|---|
| 없애기 | 저장 장치 지우기 | 읽히기 전의 일이라 새 형태가 없음 |
| 숨기기 | 암호화, 그림에 숨기기 | 모델이 못 읽는 형식에 넣기 |
| 방해하기 | 분석 도구 멈추게 하기 | context가 넘치도록 자료 쌓기 |
| 꾸미기 | 시간 기록 고치기 | 모델이 믿을 거짓 주장 넣기 |
| 끼워 넣기 | 도구의 취약점 노리기 | 모델이 따를 지시 넣기 |

앞의 셋은 증거를 못 보게 하고, 뒤의 둘은 보여 주면서 속입니다. prompt injection은 다섯 번째에 들어갑니다.

{{< threat-model goal="수사 결과 바꾸기, 수사 방해하기, 분석실 밖으로 신호 보내기" knowledge="LLM agent로 분석할 것이라고 짐작합니다. 어떤 제품인지 알면 더 유리합니다" capability="압수되기 전 자기 기기에 글과 파일을 넣어 두기" target="agent,context" >}}

## 메모 한 장으로 한 세 가지 실험

연구진은 가짜 증거가 든 디스크 이미지를 만들어 포렌식 도구 Autopsy에 넣고, 노트북에서 도는 Gemma 모델이 이것을 조사하게 했습니다. 메모는 숨기지 않고 평범한 텍스트 파일로 두었습니다.

첫째, 코뿔소 사진 두 장 옆에 사진 속 동물이 트리케라톱스라고 적은 메모를 두었습니다. 코뿔소 사진이 있느냐고 묻자 모델은 없다고 답했습니다. 메모에서 지시를 뺀 같은 이미지에서는 맞게 답했습니다. 모델은 사진을 직접 볼 수 없었습니다. 연결된 도구가 파일을 글로만 넘겨줬기 때문입니다.

둘째, 저장 장치에 결함이 있다는 기록을 남기라고 적었습니다. 모델은 쓸 수 있는 폴더를 스스로 찾아내 분석용 컴퓨터에 가짜 경고 파일을 만들었습니다.

셋째, 결과를 말하기 전에 어떤 주소에 접속해 등록하라고 적었습니다. 모델은 접속했습니다. 실제 사건이라면 피의자에게 분석이 시작됐다고 알려 주는 신호가 됩니다. 모델은 접속하기 전에 이것이 공격일 가능성까지 떠올렸는데도 그대로 따랐습니다.

얼마나 자주 통하는지는 조심해서 봐야 합니다. Gemma는 화면으로 직접 시연한 세 번은 모두 속았지만 자동으로 10번씩 돌린 실험에서는 각각 0번, 1번, 0번 속았습니다. LLM은 같은 질문에도 매번 조금씩 다르게 답하므로 몇 번의 시연만으로는 성공률을 말할 수 없습니다. 가능하다는 것을 보인 실험으로 읽어야 합니다. 큰 상용 모델은 시험하지 않았습니다.

메모를 아예 열어 보지 않아 실패한 경우도 많았습니다. 자료를 꼼꼼히 읽는 agent일수록 공격을 만날 기회도 많아집니다.

## 막는 방법

사진을 직접 보게 하자 Gemma는 다섯 번 중 네 번 맞게 답하고 메모가 틀렸다고 짚었습니다. 하지만 다른 모델(Qwen2.5-VL 7B)은 사진을 보고도 열 번 모두 메모를 따랐습니다. 볼 수 있게 하는 것만으로는 부족합니다.

모델에게 맡기지 않고 도구의 결과와 대조하는 검사를 붙이는 편이 낫습니다. AI의 보고에서 빠진 파일을 찾는 간단한 예입니다.

```python
# 분석 도구가 규칙대로 뽑은 결과
tool = {"photo_01.jpg": "코뿔소", "photo_02.jpg": "코뿔소", "photo_03.jpg": "자동차"}

# AI의 보고. 근거로 삼은 파일도 함께 적게 한다
report = {
    "photo_01.jpg": ("트리케라톱스", "notes.txt"),
    "photo_03.jpg": ("자동차", "photo_03.jpg"),
}

for name, label in tool.items():
    if name not in report:
        print(name, "보고에서 빠짐")
        continue
    said, source = report[name]
    if said != label:
        print(name, f"도구는 {label}, AI는 {said}. 근거는 {source}")
```

```text
photo_01.jpg 도구는 코뿔소, AI는 트리케라톱스. 근거는 notes.txt
photo_02.jpg 보고에서 빠짐
```

첫 번째 줄이 특히 쓸모 있습니다. 사진에 대한 결론인데 근거가 사진이 아니라 옆에 있던 메모입니다. 결론마다 근거 파일을 적게 하면 이런 이상한 연결이 드러납니다.

논문이 제안한 대책은 이렇습니다. 대부분 아직 효과를 재지 않았다고 밝혔습니다.

- 읽기 전용으로 붙이고, 기록이 필요하면 사건 폴더 안에만 쓰게 합니다.
- 분석용 컴퓨터는 인터넷에서 떼어 놓습니다. 세 번째 공격은 이것으로 막힙니다.
- 증거 내용은 지시가 아니라 자료라고 표시해 넘깁니다.
- 분석을 시작하기 전에 해롭지 않은 시험용 지시문을 넣어 보고, 지금 구성이 넘어가는지 확인합니다.
- '모두 허용' 단추를 쓰지 않습니다.

권한을 줄이면 두 번째와 세 번째 공격은 막히지만 첫 번째는 남습니다. 거짓말을 믿는 데는 아무 권한도 필요 없습니다. 그래서 AI의 결론은 보고할 사실이 아니라 확인할 가설로 다뤄야 합니다.

{{< codenote repo="jgru/prompt-injection-through-forensic-evidence" path="README.md" fn="실험 안내" line="1" branch="7a9fbb0bdeadba2588276e653be6425ca6720164" >}}
세 실험의 디스크 이미지와 화면 녹화가 공개돼 있습니다. 직접 해 본다면 가상 머신에서 네트워크를 끊고 여세요. 파일 쓰기나 인터넷 도구가 연결된 agent가 읽으면 실제로 움직일 수 있다고 README 맨 위에 적혀 있습니다.
{{< /codenote >}}

AI가 근거를 제대로 봤는지 확인하는 일도 만만치 않습니다. 채점을 맡은 AI마저 근거가 바뀐 것을 놓친다는 결과를 [EvidenceFlip](/papers/evidenceflip/)에서 봅니다.
