---
title: "Agent skill, 모델에게 업무 매뉴얼을 건네는 법"
linkTitle: "Agent skill"
description: "agent가 필요할 때 꺼내 읽는 업무 매뉴얼을 skill이라고 부릅니다. 폴더 구조부터 언제 도움이 되고 언제 방해가 되는지, 수천 개 가운데 맞는 것을 찾는 문제까지 두 논문으로 봅니다."
terms: [agent, context-window, token, tool-calling, rag]
weight: 79
stage: 7
components: [agent, rag, context]
refs:
  papers:
    - { t: "SkillsBench: Benchmarking How Well Agent Skills Work Across Diverse Tasks", who: "Li et al.", y: 2026, arxiv: "2602.12670", notepage: "/papers/skillsbench/", note: "skill이 실제로 도움이 되는지 87개 과제로 잰 시험." }
    - { t: "SkillRet: A Large-Scale Benchmark for Skill Retrieval in LLM Agents", who: "Kang et al.", y: 2026, arxiv: "2605.05726", note: "skill이 많을 때 맞는 것을 찾는 문제." }
  code:
    - { repo: "benchflow-ai/skillsbench", ref: "c4fd665ad7221c9071263668fd77adf6ad3703d7", path: "tasks/suricata-custom-exfil/environment/skills/pcap-triage-tshark/SKILL.md", line: 1, fn: "pcap-triage-tshark", what: "패킷 파일을 살펴보는 skill의 실제 예시." }
    - { repo: "ThakiCloud/SKILLRET", ref: "0cc508e6bfcfff1fe6352d90ff5957ba38a64bba", path: "skillret/eval.py", line: 84, fn: "build_skill_text", what: "skill 하나를 검색용 글로 바꾸는 방법." }
---

새로 온 동료가 똑똑하다고 해서 우리 회사의 일을 바로 하지는 못합니다. 보고서 양식이 어디 있는지, 배포 전에 무엇을 확인하는지는 매뉴얼을 봐야 압니다.

LLM도 같습니다. 일반 지식은 많지만 일하는 순서는 모릅니다. 매번 prompt에 길게 적어 주는 대신 폴더에 정리해 두고 필요할 때 꺼내 읽게 한 것이 agent skill입니다.

요리로 치면 LLM은 재료와 조리 도구를 잘 아는 요리사이고, skill은 이 식당의 레시피 카드입니다. 요리사가 뛰어나도 이 집 김치찌개의 순서는 카드를 봐야 압니다.

## 폴더 하나가 skill 하나

```text
pcap-triage/
├── SKILL.md        이름, 언제 쓰는지, 일하는 순서
├── scripts/        바로 실행할 수 있는 코드
└── references/     필요할 때만 읽는 자세한 자료
```

꼭 있어야 하는 파일은 `SKILL.md`뿐입니다. 맨 위에 이름과 설명을 적고, 아래에 순서를 적습니다. 나머지는 없어도 됩니다.

[RAG](/foundations/rag-agents/)와 무엇이 다른지 헷갈리기 쉽습니다. RAG로 찾는 문서는 대개 사실을 알려 줍니다. skill은 방법을 알려 줍니다. "우리 서버의 IP 목록"은 문서이고, "패킷 파일을 받으면 HTTP부터 거르고 의심스러운 연결을 따라가라"는 skill입니다. tool과도 다릅니다. tool은 실행되는 함수이고, skill은 그 함수를 어떤 순서로 쓸지 적은 글입니다.

{{< codenote repo="benchflow-ai/skillsbench" path="tasks/suricata-custom-exfil/environment/skills/pcap-triage-tshark/SKILL.md" fn="pcap-triage-tshark" line="1" branch="c4fd665ad7221c9071263668fd77adf6ad3703d7" >}}
패킷 파일을 `tshark`로 살펴보는 실제 skill입니다. 설명 두 줄 아래에 거르기, 요청 보기, 대화 따라가기 명령이 짧게 이어집니다. 처음 skill을 써 본다면 이 정도 길이를 본보기로 삼을 만합니다.
{{< /codenote >}}

## 이름표만 먼저 읽는다

모델이 한 번에 볼 수 있는 글의 길이는 정해져 있고, 이 공간을 context라고 합니다. skill을 백 개 설치했다고 전부 context에 넣으면 정작 할 일을 넣을 자리가 없습니다. 그래서 처음에는 이름과 설명만 보여 주고, agent가 고른 skill의 본문만 나중에 읽습니다. 책등만 훑다가 필요한 책을 꺼내 펴는 식입니다.

얼마나 아끼는지 계산해 보겠습니다. 공개된 skill을 모은 SkillRet에서 글 하나의 길이는 중간값이 1,583 token이었습니다. 이름과 설명은 40 token이라고 두었습니다.

```python
BODY, LABEL = 1583, 40     # 본문의 중간값, 이름표(가정)

def all_at_once(n):      return n * BODY
def labels_first(n, k):  return n * LABEL + k * BODY   # 이름표 전부 + 고른 k개의 본문

for n in (10, 30, 100):
    print(n, all_at_once(n), labels_first(n, k=2))
```

```text
10 15830 3566
30 47490 4366
100 158300 7166
```

100개일 때 158,300 token이 7,166 token으로 줄어듭니다. 대신 이름표가 부실하면 좋은 skill도 선택받지 못합니다. 설명에는 무엇을 하는지와 함께 언제 써야 하는지를 적어야 합니다.

## 정말 도움이 되나

SkillsBench는 같은 과제를 skill 없이 한 번, 사람이 다듬은 skill을 주고 한 번 풀게 했습니다. 87개 과제를 모델과 실행 환경 조합 18가지로 돌렸습니다.

| 조건 | 평균 성공률 |
|---|---|
| skill 없음 | 33.9% |
| 사람이 다듬은 skill | 50.5% |

18가지 조합이 모두 올랐습니다. 오른 폭은 4.1%p부터 25.7%p까지 크게 벌어집니다. %p는 퍼센트끼리 뺀 차이입니다. 33.9%가 50.5%가 되면 16.6%p 올랐다고 합니다. 분야로 나누면 자연과학이 28.8%p, 사이버 보안이 18.9%p 올랐고, 소프트웨어 개발은 11.6%p에 그쳤습니다. 모델이 이미 많이 본 일에는 매뉴얼의 효과가 작습니다.

더 흥미로운 결과는 그다음에 나옵니다.

- agent에게 skill을 직접 쓰게 한 다음 풀게 하면 skill이 아예 없을 때보다 8.1~11.5%p 떨어졌습니다. 틀린 내용을 자신 있게 적거나, 써 놓고 찾아 읽지 않았습니다.
- 과제 하나에 skill을 네 개 넘게 붙이면 효과가 10.1%p로 줄었습니다. 하나에서 세 개일 때는 18~19%p였습니다.
- 87개 가운데 13개 과제는 skill 때문에 성적이 내려갔습니다. 앞에서 본 패킷 분석 skill이 들어간 과제도 7.4%p 떨어졌습니다. 필요 이상으로 무거운 순서를 강요한 경우가 많았습니다.

연구진은 skill에 쓰지 말아야 할 때와 가벼운 대안도 함께 적자고 제안합니다. 사람이 쓰는 매뉴얼에도 그대로 통하는 조언입니다.

다만 skill을 주면 모델이 읽는 글도 길어집니다. 성적이 오른 까닭이 순서를 알려 줘서인지, 단지 정보가 늘어서인지는 아직 깔끔하게 나뉘지 않았다고 저자들도 인정합니다. 같은 길이의 다른 글을 넣고 비교해야 알 수 있습니다.

## 수천 개 중에 맞는 것 찾기

skill이 쌓이면 고르는 일이 검색 문제가 됩니다. SkillRet은 공개된 skill 16,129개를 모아 이 문제를 쟀습니다. 점수로는 NDCG@10을 썼습니다. 상위 10개 안에 맞는 skill이 있는지, 얼마나 앞쪽에 있는지를 100점 만점으로 매깁니다.

겹치는 단어로 찾는 BM25는 51.7점, 뜻으로 찾는 Qwen3-Embedding-8B는 손대지 않고 썼을 때 63.6점이었습니다. 이 과제로 더 가르치자(fine-tuning) 가장 좋은 기성 모델보다 16.2점 올랐습니다.

어려운 까닭은 길이에 있습니다. 부탁하는 글은 길고 배경 설명이 많은데, 어떤 skill이 필요한지 알려 주는 말은 한두 마디입니다. fine-tuning한 모델은 그 한두 마디에 더 집중했습니다.

{{< codenote repo="ThakiCloud/SKILLRET" path="skillret/eval.py" fn="build_skill_text" line="84" branch="0cc508e6bfcfff1fe6352d90ff5957ba38a64bba" >}}
이름, 설명, 본문을 `|`로 이어 한 덩어리로 만듭니다. 이름과 설명만 쓰는 것보다 본문까지 넣는 쪽이 늘 나았다고 합니다. agent에게 보여 줄 때는 이름표만, 검색 색인을 만들 때는 본문까지 넣으면 됩니다.
{{< /codenote >}}

검색을 잘했다고 일을 잘한다는 보장은 없습니다. SkillRet은 찾는 것까지만 재고, 그 skill로 과제를 풀었는지는 보지 않았습니다. 질문도 사람이 아니라 LLM이 만들었습니다.

## 직접 쓴다면

1. 모델이 자꾸 틀리는 일 하나만 고릅니다. 이미 잘하는 일에는 만들지 않습니다.
2. 한 화면 안에 들어오게 씁니다. 자세한 자료는 다른 파일로 뺍니다.
3. 설명에 언제 쓰는지와 언제 쓰지 않는지를 적습니다.
4. 같은 과제를 skill 없이도 돌려 비교합니다. 성적이 내려갈 수도 있습니다.
5. 모델이 쓴 초안은 사람이 직접 따라 해 보고 고칩니다.

skill은 agent가 믿고 따르는 글이고 코드까지 들어 있습니다. 남이 만든 것을 설치하는 일은 프로그램을 설치하는 일과 같습니다. 공개 저장소의 skill 48,682개를 뒤져 본 [skill 공급망 연구](/papers/skill-supply-chain/)로 이어집니다.
