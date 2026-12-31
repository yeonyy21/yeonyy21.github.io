---
title: "DSPy, prompt를 손으로 고치지 않는 방법"
linkTitle: "DSPy와 GEPA"
description: "문구를 바꿔 가며 기도하는 대신 점수를 정하고 프로그램이 prompt를 찾게 합니다. 예시 여섯 개로 정답이 아홉 문제 중 셋에서 여덟로 오르는 과정을 봅니다."
terms: [system-prompt, icl, fine-tuning, prompt-optimization, llm-judge, overfitting]
weight: 110
stage: 10
components: [context, agent]
refs:
  papers:
    - { t: "DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines", who: "Khattab et al.", y: 2023, arxiv: "2310.03714", note: "prompt를 사람이 쓰는 글이 아니라 배울 수 있는 부품으로 다루자고 제안한 논문." }
    - { t: "GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning", who: "Agrawal et al.", y: 2025, arxiv: "2507.19457", note: "틀린 답을 읽고 반성문을 쓰게 해 prompt를 고치는 방법." }
  code:
    - { repo: "stanfordnlp/dspy", ref: "5ba8e0d0872d00ed72242fee035034392b69fbeb", path: "dspy/predict/predict.py", line: 46, fn: "Predict", what: "입력과 출력의 약속을 받아 모델을 부르는 기본 부품." }
    - { repo: "gepa-ai/gepa", ref: "787d151907eaed16c68385b7e00fefbb2b8cf937", path: "README.md", what: "GEPA의 공식 구현." }
---

prompt를 고치는 일은 이상합니다. "정확하게 답해 줘"를 "차근차근 생각해 줘"로 바꿨더니 좋아진 것 같습니다. 다른 질문을 넣으니 나빠졌습니다. 모델을 새 버전으로 바꾸자 공들여 쓴 문장이 통하지 않습니다.

사진을 분류하는 모델을 만들 때 weight를 손으로 고치는 사람은 없습니다. 데이터와 점수를 정하고 학습시킵니다. DSPy는 prompt도 그렇게 하자고 합니다.

## 무엇을 원하는지만 적기

서점에 들어온 문의를 담당 팀으로 나누려고 합니다. DSPy에서는 지시문 대신 입력과 출력의 약속을 적습니다. 이것을 signature라고 부릅니다.

```python
import dspy

lm = dspy.LM("openai/qwen3", api_base="http://127.0.0.1:8099/v1", api_key="local",
             model_type="chat", temperature=0)
dspy.configure(lm=lm)

class Sort(dspy.Signature):
    """손님 문의를 담당 팀으로 나눈다."""
    message: str = dspy.InputField()
    team: str = dspy.OutputField(desc="가람, 나루, 다온 중 하나")

classify = dspy.Predict(Sort)
```

모델에게 보내는 글은 DSPy가 만듭니다. 실제로 보낸 내용의 앞부분입니다.

```text
Your input fields are:
1. `message` (str):
Your output fields are:
1. `team` (str): 가람, 나루, 다온 중 하나
...
In adhering to this structure, your objective is:
        손님 문의를 담당 팀으로 나눈다.
```

사람이 쓴 것은 약속뿐이고 문장은 바꿔 끼울 수 있는 부품이 되었습니다.

## 아홉 문제로 시험 보기

이 서점의 팀 이름에는 뜻이 없습니다. 배송은 가람, 환불은 나루, 재고는 다온이 맡습니다. 모델이 알 턱이 없습니다. 문의 아홉 개로 시험을 보니 모두 가람이라고 찍어서 세 개를 맞혔습니다.

이제 정답이 달린 예시 여섯 개를 주고 DSPy에게 prompt를 다시 만들게 합니다.

```python
def ex(message, team):
    return dspy.Example(message=message, team=team).with_inputs("message")

train = [
    ex("어제 주문한 책이 아직 안 왔어요", "가람"), ex("돈을 돌려받고 싶어요", "나루"),
    ex("데미안 들어왔나요?", "다온"),             ex("배송지를 바꾸고 싶어요", "가람"),
    ex("결제를 취소해 주세요", "나루"),           ex("이 책 몇 권 남았어요?", "다온"),
]
better = dspy.LabeledFewShot(k=6).compile(classify, trainset=train)
```

| | 아홉 문제 중 정답 |
|---|---|
| 처음 | 3 |
| `compile`한 뒤 | 8 |

틀린 하나는 "환불은 언제 입금되나요?"였습니다. 환불을 맡는 나루가 아니라 배송을 맡는 가람으로 보냈습니다. 어디서 틀리는지 알았으니 비슷한 예시를 하나 더 넣어 볼 수 있습니다.

`LabeledFewShot`은 가장 단순한 방법입니다. 정답 예시를 prompt에 그대로 넣습니다. 모델의 weight는 건드리지 않았습니다. [예시를 보고 따라 하는 능력](/foundations/context-window/)을 빌려 썼을 뿐입니다.

여기서 중요한 것은 정답률이 아니라 숫자가 생겼다는 사실입니다. 이제 문장을 바꿨을 때 좋아졌는지 나빠졌는지 느낌이 아니라 점수로 압니다. 모델을 바꾸면 `compile`을 다시 돌리면 됩니다.

## GEPA, 틀린 답을 읽고 고치기

예시를 붙이는 것보다 똑똑한 방법도 있습니다. 2025년에 나온 GEPA는 사람이 prompt를 고치는 과정을 흉내 냅니다.

1. 문제를 몇 개 풀게 합니다.
2. 틀린 답과 채점 이유를 다른 모델에게 보여 주고 무엇이 문제인지 글로 쓰게 합니다.
3. 그 반성문을 바탕으로 지시문을 고쳐 다시 시험을 봅니다.
4. 총점이 가장 높은 것 하나만 남기지 않고, 어떤 문제에서든 가장 잘한 후보를 함께 남겨 서로 장점을 섞습니다.

"0점"이라는 결과보다 "입금 문의를 배송 문의로 착각했다"는 설명에 배울 것이 훨씬 많다는 생각입니다. 같은 까닭으로 [강화학습](/foundations/reasoning-rl/)보다 적은 시도로도 잘 배웁니다. 논문은 여섯 과제에서 GRPO보다 평균 6%, 많게는 20% 높은 점수를 냈고 시도 횟수는 최대 35분의 1이었다고 보고합니다.

DSPy 3.5에서 `dspy.GEPA`가 정식 기능이 되었습니다. 쓰려면 점수와 함께 이유를 글로 돌려주는 채점 함수를 만들어야 합니다.

```python
def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    ok = gold.team == pred.team
    why = "맞음" if ok else f"'{gold.message}'는 {gold.team} 담당인데 {pred.team}으로 보냈다."
    return dspy.Prediction(score=float(ok), feedback=why)

better = dspy.GEPA(metric=metric, auto="light", reflection_lm=큰_모델).compile(
    classify, trainset=train, valset=val)
```

반성문을 쓰는 모델은 답을 푸는 모델보다 커야 효과가 좋습니다. 작은 모델은 무엇이 틀렸는지 설명하는 일부터 어려워합니다.

## Fine-tuning과 무엇이 다를까

| | Prompt 다듬기 | [Fine-tuning](/foundations/finetuning-recipes/) |
|---|---|---|
| 바뀌는 것 | 입력 글 | weight |
| 필요한 예시 | 수십 개부터 | 수백에서 수천 개 |
| GPU | 필요 없음 | 필요함 |
| 결과를 사람이 읽을 수 있나 | 읽을 수 있음 | 읽을 수 없음 |
| 매번 드는 비용 | 입력이 길어진다 | 늘지 않는다 |

먼저 prompt를 다듬고, 점수가 더 오르지 않거나 입력이 너무 길어지면 fine-tuning으로 넘어가는 순서가 자연스럽습니다.

## 조심할 것

시험 문제를 연습 문제로 쓰지 마세요. prompt도 [답을 외웁니다](/foundations/training-pipeline/). 위의 아홉 문제는 방법을 보여 주려고 만든 작은 시험이라 8개를 맞혔다고 실제 서비스에서도 그만큼 맞힌다고 말할 수 없습니다. 적어도 수십 개를 따로 떼어 두고, 다듬는 동안에는 보지 않아야 합니다.

채점 함수의 구멍도 조심해야 합니다. 답이 길수록 점수를 준다면 말만 긴 prompt가 뽑힙니다.

보안에서 놓치기 쉬운 것이 하나 있습니다. 다듬은 prompt에는 연습에 쓴 예시가 그대로 들어갑니다. 손님의 실제 문의로 연습했다면 이름과 주소가 prompt에 박힙니다. [prompt를 캐내는 공격](/papers/prompt-cache-audit/)이나 실수로 올린 파일 하나로 새어 나갑니다. 예시는 이름을 지우고 넣으세요.

라이브러리 이야기는 여기까지입니다. 다음 묶음에서는 특정 도구에 매이지 않는 최근의 방법들을 봅니다. 첫 글은 모델에게 무엇을 보여 줄지 고르는 [Context engineering](/foundations/context-engineering/)입니다.
