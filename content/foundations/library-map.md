---
title: "딥러닝 라이브러리 지도, 이름이 너무 많을 때"
linkTitle: "라이브러리 지도"
description: "PyTorch, Transformers, vLLM, LangChain은 서로 다른 층에서 일합니다. 어느 이름이 모델의 어느 부분을 맡는지, 무엇부터 배우면 되는지 정리했습니다."
terms: [framework, tensor, inference, fine-tuning, agent, supply-chain]
weight: 100
stage: 10
components: [training-data, weights, gpu, rag, agent]
refs:
  papers:
    - { t: "PyTorch: An Imperative Style, High-Performance Deep Learning Library", who: "Paszke et al.", y: 2019, arxiv: "1912.01703", note: "계산을 맡는 층의 대표." }
    - { t: "HuggingFace's Transformers: State-of-the-art Natural Language Processing", who: "Wolf et al.", y: 2019, arxiv: "1910.03771", note: "모델 구조를 모아 둔 층의 대표." }
    - { t: "Efficient Memory Management for Large Language Model Serving with PagedAttention", who: "Kwon et al.", y: 2023, arxiv: "2309.06180", note: "모델을 서비스로 돌리는 층의 대표인 vLLM." }
---

튜토리얼을 하나 따라 하려고 첫 줄을 복사합니다. `pip install torch transformers peft trl accelerate vllm langchain langgraph`. 이름이 여덟 개인데 무엇이 무엇을 하는지는 아무도 말해 주지 않습니다. 하나씩 검색하면 모두 "AI 앱을 쉽게 만드는 라이브러리"라고 소개합니다.

여덟 개는 경쟁 상대가 아닙니다. 서로 다른 층에서 다른 일을 합니다. 집을 지을 때 벽돌 회사와 인테리어 회사를 놓고 고르지 않듯이, PyTorch와 LangChain도 둘 중 하나를 고르는 사이가 아닙니다.

## 아래에서 위로 다섯 층

{{< diagram caption="아래층은 숫자를 계산하고, 위층으로 갈수록 사람이 쓰는 서비스에 가까워집니다. 위층은 아래층을 불러서 씁니다." >}}<svg viewBox="0 0 720 330" role="img" aria-label="딥러닝 라이브러리의 다섯 층">
<g style="opacity:.2"><rect x="10" y="10" width="700" height="54" rx="8" style="fill:var(--c-attack)"/><rect x="10" y="72" width="700" height="54" rx="8" style="fill:var(--c-paper)"/><rect x="10" y="134" width="700" height="54" rx="8" style="fill:var(--c-defense)"/><rect x="10" y="196" width="700" height="54" rx="8" style="fill:var(--c-attn)"/><rect x="10" y="258" width="700" height="54" rx="8" style="fill:var(--c-model)"/></g>
<g style="fill:var(--primary);font-size:14px;font-weight:700"><text x="28" y="42">앱 만들기</text><text x="28" y="104">모델 돌리기</text><text x="28" y="166">모델 가르치기</text><text x="28" y="228">모델 구조</text><text x="28" y="290">숫자 계산</text></g>
<g style="fill:var(--primary);font-size:14px"><text x="180" y="42">LangChain · LangGraph · LlamaIndex · DSPy · MCP</text><text x="180" y="104">vLLM · SGLang · llama.cpp · Ollama</text><text x="180" y="166">TRL · PEFT · Accelerate · DeepSpeed · Unsloth</text><text x="180" y="228">Transformers · Tokenizers · Safetensors</text><text x="180" y="290">PyTorch · JAX · MLX</text></g></svg>{{< /diagram >}}

맨 아래층은 큰 숫자 표를 곱하고 더합니다. [Tensor](/foundations/tensors/)를 GPU에 올리고, 모델이 틀렸을 때 숫자를 어느 쪽으로 고칠지 계산합니다.

그 위에 모델 구조가 놓입니다. Qwen이나 Mistral의 설계도를 PyTorch 코드로 적어 둔 곳이 Transformers입니다. 설계도에 맞는 숫자(weight)는 Hugging Face라는 저장소에서 내려받습니다.

가운데 두 층은 같은 모델을 두고 하는 일이 다릅니다. TRL과 PEFT는 모델을 더 가르치고, vLLM과 llama.cpp는 다 배운 모델에게 답을 받아 냅니다. 학교와 직장의 차이라고 보면 됩니다.

맨 위층은 모델의 안쪽을 들여다보지 않습니다. 글을 보내면 글이 돌아온다는 것만 알고, 그 글로 무엇을 할지 정합니다. 검색을 붙이고, 도구를 쥐여 주고, 순서를 짭니다.

## 이름이 헷갈릴 때 보는 표

이 블로그는 모델을 부품으로 나눠 설명합니다. 라이브러리도 어느 부품을 만지는지 보면 구별이 쉽습니다.

| 라이브러리 | 만지는 부품 | 하는 일 | 자세한 글 |
|---|---|---|---|
| PyTorch | 모든 부품의 재료 | tensor 계산과 학습 | [PyTorch](/foundations/pytorch/) |
| JAX | 모든 부품의 재료 | 함수를 바꿔 빠르게 계산 | [JAX](/foundations/jax/) |
| Transformers | tokenizer부터 출력까지 | 공개 모델 불러오기 | [Hugging Face](/foundations/huggingface/) |
| PEFT, TRL | weight | 내 데이터로 더 가르치기 | [학습 라이브러리](/foundations/training-libraries/) |
| vLLM, llama.cpp | KV cache, GPU | 여러 사람에게 빨리 답하기 | [서빙 라이브러리](/foundations/serving-libraries/) |
| LangChain | agent의 도구 | 모델에게 도구 쥐여 주기 | [LangChain](/foundations/langchain/) |
| LangGraph | agent의 순서 | 일의 순서와 멈출 곳 정하기 | [LangGraph](/foundations/langgraph/) |
| DSPy | 입력 글(prompt) | prompt를 점수로 다듬기 | [DSPy](/foundations/dspy/) |
| MCP | agent와 바깥세상 사이 | 도구를 꽂는 공통 규격 | [MCP](/foundations/mcp/) |

## Library와 framework

두 말을 섞어 쓰지만 차이가 있습니다. 내가 필요할 때 불러 쓰면 library이고, 틀이 먼저 있어서 그 안에 내 코드를 채워 넣으면 framework입니다.

망치는 내가 집어 들 때만 일합니다. 이것이 library입니다. 컨베이어 벨트가 돌아가는 공장에서는 내가 맡은 자리에서 부품을 끼웁니다. 언제 끼울지는 벨트가 정합니다. 이것이 framework입니다.

이 차이는 고장이 났을 때 드러납니다. library에서 난 오류는 내가 부른 줄을 보면 됩니다. framework에서 난 오류는 벨트가 내 코드를 언제, 무엇을 들고 불렀는지까지 알아야 풀립니다. 그래서 framework를 배울 때는 기능 목록보다 실행 순서를 먼저 익히는 편이 빠릅니다.

## 무엇부터 배울까

목표마다 출발점이 다릅니다. 위에서부터 순서대로 다 배울 필요는 없습니다.

| 하고 싶은 일 | 첫 번째 | 두 번째 |
|---|---|---|
| 모델이 어떻게 계산하는지 알고 싶다 | PyTorch | Transformers의 모델 코드 읽기 |
| 내 데이터로 모델을 가르치고 싶다 | Transformers | PEFT와 TRL |
| 내 컴퓨터에서 모델을 돌리고 싶다 | Ollama나 llama.cpp | vLLM |
| 문서를 찾아 답하는 챗봇을 만들고 싶다 | LangChain | LangGraph |
| AI 보안을 공부하고 싶다 | PyTorch | Transformers, 그다음 LangGraph |

보안을 공부한다면 아래층부터 권합니다. [거절 방향을 지우는 공격](/papers/refusal-direction/)도 [뜻 없는 문자열로 거절을 뚫는 공격](/papers/gcg/)도 PyTorch로 모델 안쪽의 숫자를 꺼내 봐야 이해가 됩니다.

## 설치하다 막히는 까닭

라이브러리들은 서로의 버전에 기대고 있습니다. 하나가 새로 나오면 옆의 것이 깨지기도 합니다. 이 글의 예제를 돌리다가도 그런 일이 있었습니다. 2026년 12월 31일에 최신판인 JAX 0.12.2와 Flax 0.12.12를 함께 설치하자 `import`부터 실패했습니다. Flax가 쓰던 JAX의 내부 이름이 새 버전에서 없어졌기 때문입니다. JAX를 0.11.2로 낮추니 돌아갔습니다.

그래서 프로젝트마다 설치 공간을 따로 만듭니다. `uv`를 쓰면 몇 초면 됩니다.

```bash
uv venv                         # 이 폴더 전용 설치 공간
uv pip install torch transformers
uv pip freeze > requirements.txt   # 지금 돌아가는 버전을 적어 둔다
```

문제가 생겼을 때 가장 먼저 확인할 것도 버전입니다. 튜토리얼이 쓰인 날짜와 내가 설치한 버전이 1년 넘게 벌어져 있으면 코드가 안 돌아가도 이상하지 않습니다.

```python
from importlib.metadata import version, PackageNotFoundError

for name in ["torch", "transformers", "peft", "trl", "langchain", "langgraph"]:
    try:
        print(name, version(name))
    except PackageNotFoundError:
        print(name, "설치 안 됨")
```

## 설치도 공격 통로가 됩니다

`pip install`은 남이 만든 코드를 내 컴퓨터에 들이는 일입니다. 공격자는 유명한 이름과 한 글자만 다른 이름으로 가짜를 올려 두고 오타를 기다립니다. AI 도구가 지어낸 라이브러리 이름을 누군가 미리 등록해 두는 수법도 있습니다. 모델이 추천한 이름을 그대로 설치하기 전에 PyPI 페이지에서 저장소 주소와 내려받은 횟수를 확인하세요.

돌아가는 버전을 적어 두는 습관은 보안에도 도움이 됩니다. 어느 버전에 취약점이 나왔다는 소식이 들렸을 때 내가 해당되는지 바로 알 수 있습니다. 다음 글들에서도 라이브러리마다 실제로 있었던 취약점과 고쳐진 버전을 하나씩 적었습니다.

가장 아래층부터 보고 싶다면 [PyTorch](/foundations/pytorch/)로, 바로 챗봇을 만들고 싶다면 [LangChain](/foundations/langchain/)으로 넘어가면 됩니다.
