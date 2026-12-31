---
title: "LangGraph, agent가 갈 길을 그림으로 그리기"
linkTitle: "LangGraph"
description: "환불 처리 과정을 상태, 할 일, 화살표로 나눠 그래프로 만듭니다. 사람의 승인을 기다리며 멈추고, 멈춘 자리에서 다시 시작하는 방법을 봅니다."
terms: [agent, state-graph, checkpointer, human-in-the-loop, tool-calling, vulnerability]
weight: 107
stage: 10
components: [agent, context]
refs:
  papers:
    - { t: "Pregel: A System for Large-Scale Graph Processing", who: "Malewicz et al., Google", y: 2010, url: "https://research.google/pubs/pregel-a-system-for-large-scale-graph-processing/", note: "여러 할 일을 한 박자씩 맞춰 돌리는 방법. LangGraph의 실행 방식이 여기서 왔습니다." }
    - { t: "LangGraph 공식 문서, Graph API와 Interrupts", who: "LangChain", y: 2026, url: "https://docs.langchain.com/oss/python/langgraph/graph-api", note: "이 글의 규칙은 모두 공식 문서와 직접 돌린 결과로 확인했습니다." }
  code:
    - { repo: "langchain-ai/langgraph", ref: "0c679ad980faf1102a74e78e9ac975061f06debc", path: "libs/langgraph/langgraph/types.py", line: 976, fn: "interrupt", what: "그래프를 멈추고 사람의 답을 기다리는 함수. 설명글에 다시 시작하는 규칙이 적혀 있습니다." }
---

서점의 환불 규칙은 간단합니다. 3만 원까지는 바로 돌려주고, 넘으면 사장님께 여쭤 봅니다.

이 규칙을 [앞 글의 agent](/foundations/langchain/)에게 글로 적어 줄 수도 있습니다. 대개는 지킵니다. 문제는 "대개"입니다. 모델은 매번 다음에 할 일을 새로 고르기 때문에, 어느 날 손님의 딱한 사정을 읽고 18만 원을 바로 돌려줄지 모릅니다.

꼭 지켜야 하는 순서는 모델의 판단에 맡기지 말고 코드로 못 박아야 합니다. LangGraph는 그 순서를 그림처럼 그리는 도구입니다.

```mermaid
flowchart LR
  S(("시작")) --> C["check<br/>금액 확인"]
  C -- "3만 원 이하" --> P["pay<br/>환불"]
  C -- "3만 원 넘음" --> A["ask_human<br/>사장님께 묻기"]
  A -- "네" --> P
  A -- "아니요" --> R["reject<br/>거절"]
```

## 세 가지 재료

그래프는 상태, 할 일, 화살표로 이루어집니다.

상태(state)는 모두가 함께 보는 접수증입니다. 할 일(node)은 접수증을 읽고 일을 한 다음 바뀐 칸만 적어 내는 함수입니다. 화살표(edge)는 다음에 누가 접수증을 받을지 정합니다.

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command

class Refund(TypedDict):                 # 접수증
    amount: int
    approved: bool
    log: str

def check(state):
    return {"approved": state["amount"] <= 30_000}

def ask_human(state):
    answer = interrupt(f"{state['amount']:,}원을 환불할까요?")   # 여기서 멈춘다
    return {"approved": answer == "네"}

def pay(state):
    return {"log": f"{state['amount']:,}원 환불함"}

def reject(state):
    return {"log": "환불하지 않음"}
```

모두 평범한 함수입니다. 모델을 부르는 코드가 한 줄도 없습니다. 이 가운데 하나를 "손님의 메일을 읽고 금액을 뽑는 일"로 바꾸고 그 안에서 모델을 부르면 됩니다. 모델이 필요한 자리에만 모델을 쓰는 것이 LangGraph를 잘 쓰는 방법입니다.

이제 화살표를 그립니다.

```python
g = StateGraph(Refund)
for f in (check, ask_human, pay, reject):
    g.add_node(f)

g.add_edge(START, "check")
g.add_conditional_edges("check", lambda s: "pay" if s["approved"] else "ask_human", ["pay", "ask_human"])
g.add_conditional_edges("ask_human", lambda s: "pay" if s["approved"] else "reject", ["pay", "reject"])
g.add_edge("pay", END)
g.add_edge("reject", END)

app = g.compile(checkpointer=InMemorySaver())
```

`add_conditional_edges`가 갈림길입니다. 상태를 보고 다음 할 일의 이름을 돌려줍니다. 3만 원이 넘는 환불이 `pay`로 가려면 반드시 `ask_human`을 지나야 합니다. 다른 길을 그리지 않았으니 갈 수가 없습니다.

## 멈췄다가 이어서 하기

```python
small = {"configurable": {"thread_id": "주문-1"}}
print(app.invoke({"amount": 12_000}, small)["log"])        # 12,000원 환불함

big = {"configurable": {"thread_id": "주문-2"}}
out = app.invoke({"amount": 180_000}, big)
print(out["__interrupt__"][0].value)                       # 180,000원을 환불할까요?
print(app.get_state(big).next)                             # ('ask_human',)
```

작은 환불은 끝까지 갔고 큰 환불은 멈췄습니다. 사장님이 점심을 드시고 두 시간 뒤에 답해도 괜찮습니다. 같은 `thread_id`로 답을 넣으면 멈춘 자리에서 이어집니다.

```python
print(app.invoke(Command(resume="네"), big)["log"])        # 180,000원 환불함
```

이렇게 할 수 있는 것은 checkpointer 덕분입니다. 한 걸음 나아갈 때마다 접수증을 복사해 보관합니다. 게임의 자동 저장과 같습니다. 큰 환불의 저장 기록을 꺼내 보면 다음과 같습니다.

| 걸음 | 다음에 할 일 | 그때의 상태 |
|---|---|---|
| 0 | `check` | amount 180000 |
| 1 | `ask_human` | amount 180000, approved False |
| 2 | `pay` | amount 180000, approved True |
| 3 | 없음 | amount 180000, approved True, log "180,000원 환불함" |

누가 언제 승인해서 돈이 나갔는지 나중에 따져 볼 수 있습니다. 1번으로 돌아가 다르게 답해 보는 일도 됩니다.

`InMemorySaver`는 프로그램을 끄면 사라집니다. 연습할 때만 쓰고, 실제로는 SQLite나 PostgreSQL에 저장하는 것으로 바꿉니다. 바꾸는 곳은 `compile`의 인자 하나입니다.

## 처음 쓰면 놀라는 두 가지

**멈춘 할 일은 처음부터 다시 돕니다.** `interrupt` 다음 줄부터 이어질 것 같지만 그렇지 않습니다. 메일을 보내고 나서 물어보는 할 일을 만들어 확인했습니다.

```python
sent = []

def node(state):
    sent.append("메일")                      # 묻기 전에 메일을 보낸다
    return {"ok": interrupt("보낼까요?")}

# 멈춘 다음 "네"로 이어서 실행하면
print(sent)                                  # ['메일', '메일']
```

메일이 두 번 나갔습니다. 돈을 보내거나 메일을 보내는 일은 `interrupt` 뒤에 두거나, 아예 다른 할 일로 떼어 놓아야 합니다. 위의 환불 그래프에서 `ask_human`과 `pay`를 나눈 까닭입니다.

**둘이 동시에 같은 칸을 적으면 오류가 납니다.** 날씨와 교통을 동시에 알아보고 둘 다 `notes` 칸에 적게 해 봤습니다.

```text
InvalidUpdateError: At key 'notes': Can receive only one value per step.
Use an Annotated key to handle multiple values.
```

어느 쪽을 남길지 LangGraph가 알 수 없으니 멈춥니다. 합치는 방법을 칸 옆에 적어 주면 됩니다. 이런 함수를 reducer라고 부릅니다.

```python
import operator
from typing import Annotated

class State(TypedDict):
    notes: Annotated[list, operator.add]     # 덮어쓰지 말고 이어 붙인다
# {'notes': ['길이 막힘', '비가 옴']}
```

`operator.add`는 목록 두 개를 잇는 덧셈입니다. 대화 기록처럼 쌓여야 하는 칸에는 늘 reducer가 필요합니다.

{{< codenote repo="langchain-ai/langgraph" path="libs/langgraph/langgraph/types.py" fn="interrupt" line="976" branch="0c679ad980faf1102a74e78e9ac975061f06debc" >}}
설명글에 "The graph resumes from the start of the node"라고 적혀 있습니다. 한 할 일 안에 `interrupt`가 여러 개면 답을 순서대로 맞춰 넣는다는 규칙도 여기 있습니다.
{{< /codenote >}}

## 한 박자씩 움직이는 까닭

LangGraph는 구글이 2010년에 발표한 Pregel의 방식을 따릅니다. 지금 할 수 있는 일을 모두 함께 돌리고, 다 끝나면 결과를 모아 상태를 고치고, 다음 박자로 넘어갑니다. 저장도 박자가 끝날 때마다 합니다.

박자가 있어서 좋은 점은 헷갈릴 일이 줄어든다는 것입니다. 날씨와 교통 중 누가 먼저 끝나든 다음 할 일은 둘의 결과를 모두 보고 시작합니다. 대신 한쪽이 1초, 다른 쪽이 1분 걸리면 1분을 기다립니다.

## Thread와 store

`thread_id`는 대화 하나의 번호입니다. 번호가 다르면 서로의 기록을 보지 못합니다. 손님의 취향처럼 대화가 바뀌어도 기억할 것은 store라는 다른 보관함에 둡니다.

| | Checkpointer | Store |
|---|---|---|
| 담는 것 | 그래프의 상태 | 내가 정한 자료 |
| 범위 | 대화 하나 | 여러 대화 |
| 쓰는 곳 | 이어서 하기, 되돌리기, 승인 기다리기 | 손님의 취향, 자주 쓰는 주소 |

## 저장된 기록도 지켜야 할 자료

checkpointer에는 손님이 한 말, 도구가 가져온 자료, 승인 기록이 다 들어 있습니다. 공격자에게는 좋은 목표입니다. 지금까지 공개되고 고쳐진 문제 가운데 알아 둘 만한 것을 골랐습니다.

| 공개된 문제 | 무슨 일이 생기나 | 고쳐진 버전 |
|---|---|---|
| [CVE-2025-67644](https://github.com/langchain-ai/langgraph/security/advisories/GHSA-9rwj-6rc7-p77c) | 기록을 검색하는 조건의 이름에 SQL을 끼워 넣을 수 있었다 | `langgraph-checkpoint-sqlite` 3.0.1 |
| [CVE-2026-28277](https://github.com/langchain-ai/langgraph/security/advisories/GHSA-g48c-2wqr-h844) | 저장소를 고칠 수 있는 공격자가 기록에 함정을 심으면 읽는 순간 코드가 실행될 수 있었다 | `langgraph` 1.0.10 |
| [CVE-2026-71433](https://github.com/langchain-ai/langgraph/security/advisories/GHSA-47pj-3jcm-6whg) | store에서 `alice`를 찾으면 `alice2`의 자료도 나왔다 | SQLite, PostgreSQL용 모두 3.1.1 |

Check Point는 첫째와 둘째를 이어 붙여 서버에서 코드를 실행하는 과정을 [2026년에 공개](https://research.checkpoint.com/2026/from-sqli-to-rce-exploiting-langgraphs-checkpointer)했습니다. 하나씩은 막기 쉬워 보여도 이으면 커집니다.

세 가지를 지키면 대부분을 피합니다. 버전을 올리고, 사용자가 보낸 값으로 검색 조건의 이름을 만들지 않고, `thread_id`를 받을 때마다 그 손님의 것이 맞는지 서버에서 확인합니다. 번호만 맞으면 남의 대화가 열리는 서비스가 되어서는 안 됩니다.

## 언제 LangGraph를 고를까

순서가 정해진 일, 중간에 사람이 끼어드는 일, 며칠에 걸쳐 이어지는 일에 어울립니다. 도구 몇 개를 자유롭게 쓰는 챗봇이라면 `create_agent`로 충분합니다. 둘을 섞어도 됩니다. agent 하나를 통째로 할 일 하나로 넣을 수 있습니다.

같은 회사가 만든 Deep Agents도 있습니다. 계획 세우기, 파일 쓰기, 부하 agent 부리기를 미리 붙여 둔 완제품에 가깝습니다. 부품을 직접 고르고 싶으면 LangGraph를, 바로 일을 시키고 싶으면 Deep Agents를 봅니다.

다른 회사들은 같은 문제를 어떻게 풀었는지 [다음 글](/foundations/agent-frameworks/)에서 비교합니다.
