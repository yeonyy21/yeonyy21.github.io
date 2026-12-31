---
title: "LangChain 말고 다른 agent 프레임워크들"
linkTitle: "Agent 프레임워크"
description: "OpenAI Agents SDK, Pydantic AI, smolagents에 같은 질문을 던져 코드와 결과를 비교합니다. 이미 멈춘 프로젝트와 지금 쓰이는 프로젝트도 가려 봅니다."
terms: [agent, tool-calling, framework, harness, sandbox, mcp]
weight: 108
stage: 10
components: [agent, context]
refs:
  papers:
    - { t: "Executable Code Actions Elicit Better LLM Agents", who: "Wang et al.", y: 2024, arxiv: "2402.01030", note: "CodeAct. 도구를 JSON으로 부르는 대신 파이썬 코드를 쓰게 한 연구." }
    - { t: "AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation", who: "Wu et al.", y: 2023, arxiv: "2308.08155", note: "agent끼리 대화하며 일하는 방식을 널리 알린 논문." }
  code:
    - { repo: "huggingface/smolagents", ref: "e31bf18292d54d7708759a6b026f88f7cf06b6cc", path: "src/smolagents/local_python_executor.py", line: 1646, fn: "evaluate_python_code", what: "모델이 쓴 코드를 한 조각씩 해석해 실행하는 함수." }
---

agent를 만드는 라이브러리는 열 개가 넘습니다. 저마다 다르다고 말하지만 속은 닮았습니다. 모델에게 묻고, 도구를 실행하고, 결과를 붙여 다시 묻습니다. 정말 그런지 서점 재고 질문을 세 곳에 똑같이 던져 봤습니다. 모델은 앞 글과 같은 Qwen3-1.7B이고, 지시문(`RULE`)은 "너는 서점 점원이다. 재고는 도구로 확인하고 한 문장으로 답한다."입니다. `check_stock`도 앞 글의 것을 그대로 썼습니다.

## OpenAI Agents SDK

```python
from agents import Agent, Runner, function_tool, OpenAIChatCompletionsModel
from openai import AsyncOpenAI

local = OpenAIChatCompletionsModel(model="qwen3",
    openai_client=AsyncOpenAI(base_url="http://127.0.0.1:8099/v1", api_key="local"))
agent = Agent(name="점원", instructions=RULE, tools=[function_tool(check_stock)], model=local)

print(Runner.run_sync(agent, "어린 왕자 재고가 몇 권이야?").final_output)
# 어린 왕자 재고는 3권입니다.
```

이름과 달리 OpenAI의 모델이 아니어도 됩니다. 이 도구의 특징은 handoff입니다. 상담 agent가 이야기를 듣다가 환불 agent에게 대화를 통째로 넘깁니다. 전화를 담당 부서로 돌려주는 것과 같습니다. 들어오는 말과 나가는 말을 검사하는 guardrail도 들어 있습니다.

실행 기록을 OpenAI 서버로 보내는 기능이 기본으로 켜져 있습니다. 회사 자료를 다룬다면 `set_tracing_disabled(True)`로 끄고 시작하세요.

## Pydantic AI

```python
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

model = OpenAIChatModel("qwen3", provider=OpenAIProvider(
    base_url="http://127.0.0.1:8099/v1", api_key="local"))
agent = Agent(model, instructions=RULE, tools=[check_stock])

print(agent.run_sync("어린 왕자 재고가 몇 권이야?").output)
# 어린 왕자 재고는 3권입니다.
```

코드가 거의 같습니다. Pydantic AI는 형식을 꼼꼼히 따집니다. "제목은 글자, 수량은 0 이상의 정수"처럼 답의 모양을 정해 두면, 모델이 어긋난 답을 냈을 때 틀린 곳을 알려 주고 다시 쓰게 합니다. 답을 데이터베이스에 바로 넣어야 하는 서비스에 어울립니다.

## smolagents, 코드로 말하는 agent

Hugging Face가 만든 smolagents는 방식이 다릅니다. 모델이 도구 이름과 값을 적는 대신 파이썬 코드를 씁니다.

```python
from smolagents import CodeAgent, OpenAIModel, tool

agent = CodeAgent(tools=[tool(check_stock)], max_steps=3,
    model=OpenAIModel(model_id="qwen3", api_base="http://127.0.0.1:8099/v1", api_key="local"))
agent.run("어린 왕자 재고가 몇 권이야?")
```

모델이 쓴 코드는 이랬습니다.

```python
stock_quantity = check_stock(title="어린 왕자")
final_answer(stock_quantity)
```

CodeAct 논문이 제안한 방법입니다. 책 백 권의 재고를 더하라고 하면 차이가 드러납니다. 보통의 agent는 도구를 백 번 부탁하고 결과 백 개를 모두 읽습니다. 코드를 쓰는 agent는 반복문 하나를 쓰고 합계만 읽습니다.

대신 처음에 읽어야 할 설명이 깁니다. 이 짧은 질문에도 입력이 2,079 token이나 들었습니다. 코드 쓰는 규칙을 system prompt에 길게 적어 두기 때문입니다. 노트북에서는 답이 나오는 데 87초가 걸렸고, 앞의 둘은 10초 안팎이었습니다.

## 한눈에 비교

2026년 12월 기준입니다.

| 이름 | 만든 곳 | 성격 |
|---|---|---|
| LangChain, LangGraph | LangChain | 연결되는 모델과 도구가 많다. 순서를 직접 그릴 수 있다 |
| OpenAI Agents SDK | OpenAI | 작고 배우기 쉽다. agent끼리 대화를 넘긴다 |
| Claude Agent SDK | Anthropic | Claude Code를 파이썬에서 부른다. 파일과 명령 실행 도구가 처음부터 들어 있다 |
| Google ADK | Google | 2.0부터 그래프로 순서를 짠다. Gemini와 잘 맞는다 |
| Microsoft Agent Framework | Microsoft | 파이썬과 .NET을 함께 지원한다 |
| Pydantic AI | Pydantic | 답의 형식을 엄격하게 지킨다 |
| CrewAI | CrewAI | 기획자, 작가처럼 역할을 나눠 팀을 꾸린다 |
| smolagents | Hugging Face | 코드가 짧고, 모델이 코드로 행동한다 |
| LlamaIndex | LlamaIndex | 문서 검색에 강하다. 요즘 회사는 문서 해석 도구에 힘을 싣는다 |

옛 글에서 AutoGen을 추천받았다면 멈추세요. Microsoft는 AutoGen 저장소를 보관 상태로 돌렸고 보안 문제도 더는 고치지 않는다고 적어 두었습니다. 새로 시작하는 사람에게는 Microsoft Agent Framework를 권합니다. 이 분야에서는 1년 전의 추천 글이 벌써 맞지 않는 일이 흔합니다. 고르기 전에 저장소의 첫 화면과 마지막 수정 날짜를 확인하세요.

## Agent를 여럿 두면 더 나을까

팀을 꾸리면 똑똑해질 것 같지만 늘 그렇지는 않습니다. agent끼리 말을 주고받을 때마다 token이 들고, 앞사람이 잘못 전한 말은 뒤로 갈수록 굳어집니다.

여럿을 두는 편이 나은 경우는 두 가지입니다. 서로 기다리지 않아도 되는 일을 나눌 때, 그리고 자료를 많이 읽는 일을 떼어 내 요약만 받고 싶을 때입니다. 뒤의 이야기는 [Context engineering](/foundations/context-engineering/)에서 자세히 합니다. 하나로 시작해 보고 막히는 곳이 보일 때 나누는 순서를 권합니다. 260가지 조합으로 직접 재 본 결과와 Claude Code의 ultracode 이야기는 [multi-agent 노트](/papers/agent-scaling/)에 있습니다.

## 모델이 쓴 코드를 실행한다는 것

코드를 쓰는 agent는 편리한 만큼 무섭습니다. 웹페이지에 숨은 지시문을 읽고 모델이 파일을 지우는 코드를 쓸 수도 있습니다.

smolagents는 파이썬을 그대로 돌리지 않습니다. 코드를 조각내 하나씩 해석하고, 허락하지 않은 `import`는 막습니다. 그래도 공식 문서는 이 방법이 완전한 방어가 아니라고 밝힙니다.

{{< codenote repo="huggingface/smolagents" path="src/smolagents/local_python_executor.py" fn="evaluate_python_code" line="1646" branch="e31bf18292d54d7708759a6b026f88f7cf06b6cc" >}}
코드를 문법 단위로 쪼개 허락된 동작인지 하나씩 살핍니다. 위험한 동작의 목록을 사람이 만들어 막는 방식이라 빠뜨린 것이 있으면 뚫립니다.
{{< /codenote >}}

진짜 벽은 바깥에 세워야 합니다. Docker 같은 격리된 공간(sandbox)에서 돌리고, 인터넷을 끊고, 중요한 폴더는 보이지 않게 합니다. 어떤 프레임워크를 고르든 이 원칙은 같습니다.

프레임워크마다 도구를 붙이는 방법이 조금씩 달랐습니다. 도구를 한 번만 만들어 모두에게 꽂을 수는 없을까요. 그래서 나온 규격이 [MCP](/foundations/mcp/)입니다.
