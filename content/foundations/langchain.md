---
title: "LangChain, 모델에게 도구를 쥐여 주기"
linkTitle: "LangChain"
description: "서점 챗봇을 만들며 모델, 도구, agent가 어떻게 맞물리는지 봅니다. 작은 모델이 틀리는 장면을 그대로 두고, 도구를 고쳐 바로잡습니다."
terms: [agent, tool-calling, system-prompt, hallucination, middleware, human-in-the-loop]
weight: 106
stage: 10
components: [agent, context, rag]
refs:
  papers:
    - { t: "ReAct: Synergizing Reasoning and Acting in Language Models", who: "Yao et al.", y: 2022, arxiv: "2210.03629", note: "생각하고, 도구를 쓰고, 결과를 읽는 반복. create_agent가 하는 일의 원형입니다." }
    - { t: "LangChain 공식 문서, Agents", who: "LangChain", y: 2026, url: "https://docs.langchain.com/oss/python/langchain/agents", note: "create_agent와 middleware의 최신 사용법." }
  code:
    - { repo: "langchain-ai/langchain", ref: "08101315df9fb128c463ca30402b4764b51258a9", path: "libs/langchain_v1/langchain/agents/factory.py", line: 906, fn: "create_agent", what: "모델과 도구를 받아 반복하는 그래프를 만드는 함수." }
---

동네 서점의 챗봇에게 재고를 물었습니다.

> 어린 왕자 재고가 몇 권이야?
>
> 어린 왕자 재고는 **1,000권**입니다.

책장에는 세 권뿐입니다. 모델은 서점의 재고 장부를 본 적이 없으니 그럴듯한 숫자를 지어냈습니다. 모델을 더 큰 것으로 바꿔도 장부를 못 보는 것은 마찬가지입니다. 장부를 보는 방법을 줘야 합니다.

LangChain은 모델과 도구를 이어 주는 파이썬 라이브러리입니다. 아래 출력은 모두 Qwen3-1.7B를 노트북에서 돌려 얻었습니다. API 열쇠도 요금도 필요 없습니다. 돌리는 방법은 [서빙 라이브러리](/foundations/serving-libraries/)에 있습니다.

## 모델, 바꿔 끼우는 부품

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(base_url="http://127.0.0.1:8099/v1", api_key="local",
                 model="qwen3", temperature=0)
llm.invoke("어린 왕자 재고가 몇 권이야?").content
```

회사마다 요청하는 방법이 조금씩 다릅니다. LangChain은 그 차이를 감싸서 어느 모델이든 `invoke`로 부르게 해 줍니다. Claude나 Gemini로 바꿀 때도 첫 줄만 달라집니다.

## 도구, 설명이 붙은 함수

```python
from langchain.tools import tool

STOCK = {"어린 왕자": 3, "데미안": 0}

@tool
def check_stock(title: str) -> str:
    """책 제목으로 재고 수량을 찾는다."""
    return f"{title} 재고 {STOCK.get(title, 0)}권"
```

평범한 함수에 `@tool`을 붙였습니다. 모델에게는 함수의 속이 보이지 않습니다. 이름과 설명, 넣어야 할 값만 글로 전달됩니다.

```python
print(check_stock.name)          # check_stock
print(check_stock.description)   # 책 제목으로 재고 수량을 찾는다.
print(check_stock.args)          # {'title': {'title': 'Title', 'type': 'string'}}
```

설명을 대충 쓰면 모델도 대충 씁니다. 도구의 설명은 주석이 아니라 모델이 읽는 사용 설명서입니다.

도구를 쥐여 주고 같은 질문을 하면 답 대신 부탁이 돌아옵니다.

```python
r = llm.bind_tools([check_stock]).invoke("어린 왕자 재고가 몇 권이야?")
print(r.tool_calls)
# [{'name': 'check_stock', 'args': {'title': '어린 왕자'}, ...}]
```

모델은 함수를 실행하지 못합니다. "check_stock을 이 값으로 불러 주세요"라고 적을 뿐입니다. 누군가 함수를 실행하고 결과를 다시 모델에게 보여 줘야 합니다.

## Agent, 심부름을 되풀이하는 틀

`create_agent`가 그 일을 맡습니다. 모델이 도구를 부탁하면 실행하고, 결과를 대화에 붙여 다시 묻습니다. 더 부탁할 것이 없을 때까지 되풀이합니다.

```python
from langchain.agents import create_agent

agent = create_agent(llm, tools=[check_stock],
    system_prompt="너는 동네 서점 점원이다. 재고는 반드시 도구로 확인하고 한 문장으로 답한다.")
out = agent.invoke({"messages": [("user", "어린 왕자랑 데미안 재고 있어?")]})
```

```text
human | 어린 왕자랑 데미안 재고 있어?
ai    | check_stock(title="어린 왕자랑 데미안")
tool  | 어린 왕자랑 데미안 재고 0권
ai    | 재고는 0권입니다.
```

도구까지 썼는데 틀렸습니다. 어린 왕자는 세 권이 있습니다. 어디서 잘못됐을까요.

작은 모델이 책 두 권을 한 제목으로 묶었습니다. 여기까지는 모델의 실수입니다. 더 나쁜 것은 도구입니다. 장부에 없는 제목을 받고도 "0권"이라고 답했습니다. `STOCK.get(title, 0)`의 0이 모르는 책을 품절된 책으로 둔갑시켰습니다. 모델은 그 말을 믿었습니다.

도구를 고쳐 보겠습니다.

```python
@tool
def check_stock(title: str) -> str:
    """책 한 권의 재고를 찾는다. 제목은 한 번에 하나만 넣는다."""
    if title not in STOCK:
        return f"'{title}'이라는 책은 없다. 있는 책: {', '.join(STOCK)}"
    return f"{title} 재고 {STOCK[title]}권"
```

```text
ai    | check_stock(title="어린 왕자랑 데미안")
tool  | '어린 왕자랑 데미안'이라는 책은 없다. 있는 책: 어린 왕자, 데미안
ai    | 재고에 '어린 왕자랑 데미안'이 없고, '어린 왕자, 데미안'만 있다.
```

깔끔한 답은 아닙니다. 1.7B짜리 모델은 이 힌트를 받고도 다시 찾아보지 않았습니다. 그래도 없는 사실을 말하지는 않습니다. 더 큰 모델이라면 이 말을 읽고 한 권씩 다시 찾습니다. 도구가 모르는 것을 모른다고 말해 주면 모델이 고칠 기회를 얻습니다.

{{< codenote repo="langchain-ai/langchain" path="libs/langchain_v1/langchain/agents/factory.py" fn="create_agent" line="906" branch="08101315df9fb128c463ca30402b4764b51258a9" >}}
돌려받는 것은 LangGraph로 만든 그래프입니다. LangChain의 agent는 [LangGraph](/foundations/langgraph/) 위에서 돌아갑니다.
{{< /codenote >}}

## Middleware, 반복 사이에 끼우는 검문소

재고를 보는 일은 틀려도 다시 물으면 됩니다. 출판사에 책을 주문하는 일은 돈이 나갑니다. 이럴 때는 실행하기 전에 사람에게 물어야 합니다.

```python
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

agent = create_agent(llm, tools=[order_book],
    system_prompt="너는 동네 서점 점원이다. 한 문장으로 답한다.",
    middleware=[HumanInTheLoopMiddleware(interrupt_on={"order_book": True})],
    checkpointer=InMemorySaver())
cfg = {"configurable": {"thread_id": "손님-1"}}

out = agent.invoke({"messages": [("user", "데미안 5권 주문해 줘")]}, cfg)
# 여기서 멈춘다. 주문은 아직 나가지 않았다
out = agent.invoke(Command(resume={"decisions": [
    {"type": "reject", "message": "예산이 없습니다"}]}), cfg)
```

```text
ai    | order_book(title="데미안", count=5)
tool  | User rejected the tool call for `order_book` with reason: 예산이 없습니다
ai    | 예산이 부족해서 책을 주문할 수 없습니다. 다른 도움이 필요하시면 언제든지 말씀해 주세요!
```

주문 함수는 한 번도 불리지 않았습니다. 승인하면 그때 실행됩니다. 이렇게 모델과 도구 사이에 끼우는 부품을 middleware라고 부릅니다. 미리 만들어 둔 것이 스무 개 가까이 되고, 처음에는 이 정도를 알아 두면 좋습니다.

| Middleware | 하는 일 |
|---|---|
| `HumanInTheLoopMiddleware` | 정해 둔 도구를 쓰기 전에 사람에게 묻는다 |
| `ToolCallLimitMiddleware` | 도구를 부르는 횟수를 제한한다 |
| `SummarizationMiddleware` | 대화가 길어지면 앞부분을 요약한다 |
| `ModelFallbackMiddleware` | 모델이 응답하지 않으면 다른 모델로 바꾼다 |
| `PIIMiddleware` | 메일 주소나 카드 번호를 가린다 |

## 옛 튜토리얼을 만났을 때

LangChain은 이름과 사용법이 자주 바뀌었습니다. 2025년 10월에 1.0이 나오며 `create_agent`로 정리되었습니다. 책이나 블로그에서 `initialize_agent`, `AgentExecutor`, `LLMChain`을 봤다면 1.0 전의 글입니다. 옛 부품은 `langchain-classic`이라는 별도 패키지로 옮겨졌습니다. `prompt | llm | parser`처럼 막대로 잇는 표기는 지금도 돌아가지만 agent를 만드는 데 꼭 필요하지는 않습니다.

## 쓰지 않아도 되는 때

모델을 한 번 부르고 끝나는 일이라면 회사가 제공하는 라이브러리로 직접 부르는 편이 간단합니다. 층이 하나 늘면 문제가 생겼을 때 들춰 볼 곳도 하나 늘어납니다. 모델을 바꿔 가며 쓰거나, 도구가 여러 개이거나, 승인과 요약 같은 기능이 필요할 때 LangChain의 값어치가 나옵니다.

## 답변도 믿지 않기

2025년 12월에 LangChain에서 심각한 취약점이 공개되었습니다([CVE-2025-68664](https://github.com/langchain-ai/langchain/security/advisories/GHSA-c67j-w6g6-q2cm)). LangChain은 객체를 저장할 때 `lc`라는 이름표를 붙이는데, 사용자가 보낸 데이터에 같은 이름표가 들어 있어도 걸러 내지 않았습니다. 저장했다가 다시 읽으면 공격자의 글이 LangChain의 객체로 되살아나고, 환경 변수에 둔 API 열쇠까지 새어 나갈 수 있었습니다. `langchain-core` 1.2.5와 0.3.81에서 고쳐졌습니다.

이 데이터는 모델의 답변 칸으로도 들어옵니다. 공격자가 [prompt injection](/foundations/rag-agents/)으로 모델이 특정한 글을 쓰게 만들면 그 글이 저장소로 흘러갑니다. 모델이 쓴 글도 사용자가 입력한 글과 똑같이 의심해야 합니다.

도구에는 필요한 권한만 주세요. 재고를 보는 도구에 재고를 고치는 권한까지 있을 이유가 없습니다. 모델이 속아 넘어가도 할 수 있는 일이 적으면 피해도 작습니다.

여기까지는 순서를 모델이 정했습니다. 환불처럼 순서를 사람이 정해 두어야 하는 일은 다음 글의 [LangGraph](/foundations/langgraph/)로 만듭니다.
