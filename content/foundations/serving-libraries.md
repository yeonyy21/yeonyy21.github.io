---
title: "vLLM, SGLang, llama.cpp, 모델을 돌리는 라이브러리들"
linkTitle: "서빙 라이브러리"
description: "같은 모델도 무엇으로 돌리느냐에 따라 속도가 크게 달라집니다. 노트북에서 잰 값으로 prompt cache의 효과를 보고, 상황별로 무엇을 고를지 정리했습니다."
terms: [inference, kv-cache, prefix-cache, continuous-batching, quantization, ttft]
weight: 105
stage: 10
components: [kv-cache, gpu, decoding]
refs:
  papers:
    - { t: "Efficient Memory Management for Large Language Model Serving with PagedAttention", who: "Kwon et al.", y: 2023, arxiv: "2309.06180", note: "vLLM의 논문. KV cache를 작은 조각으로 나눠 낭비를 없앴습니다." }
    - { t: "SGLang: Efficient Execution of Structured Language Model Programs", who: "Zheng et al.", y: 2023, arxiv: "2312.07104", note: "앞부분이 같은 요청들의 KV cache를 나무 모양으로 모아 다시 쓰는 방법." }
  code:
    - { repo: "vllm-project/vllm", ref: "d1277e2e7e5d9c132dca3d1b1098126b6746f98c", path: "vllm/v1/core/block_pool.py", line: 253, fn: "get_cached_block", what: "같은 앞부분의 KV 조각이 이미 있는지 찾는 함수." }
---

Transformers로 모델을 불러오면 질문에 답은 합니다. 그런데 사람 열 명이 동시에 물으면 아홉 명이 줄을 섭니다. 모델을 서비스로 돌리는 일은 따로 만든 도구에 맡깁니다.

[Inference serving](/foundations/inference-serving/)에서 원리를 봤으니 여기서는 도구를 고르고 쓰는 법을 다룹니다.

## 어떤 도구들이 있나

| 도구 | 잘하는 일 | 필요한 장비 |
|---|---|---|
| Ollama | 명령 한 줄로 내려받아 대화하기 | 노트북 |
| llama.cpp | 작은 장비에서 줄인 모델 돌리기 | CPU만 있어도 됨 |
| vLLM | 많은 사람에게 동시에 답하기 | 서버용 GPU |
| SGLang | 앞부분이 같은 요청이 많은 agent | 서버용 GPU |

Ollama는 쓰기 쉬운 껍데기를 씌운 도구라 처음 시작할 때 좋습니다. llama.cpp는 C++로 쓴 가벼운 엔진이고, 모델을 4 bit나 8 bit로 줄인 GGUF라는 파일을 씁니다. [숫자를 줄이는 방법](/foundations/quantization/)을 안다면 파일 이름의 `Q8_0`이 8 bit로 줄였다는 표시임을 알아볼 수 있습니다.

예전에 많이 쓰던 Hugging Face의 TGI는 이제 작은 수정만 받는 상태입니다. 저장소 첫머리에서 vLLM이나 SGLang을 쓰라고 권합니다.

## 바꿔 끼우기 쉬운 이유

네 도구 모두 OpenAI의 API와 같은 모양으로 요청을 받습니다. 그래서 앱 코드는 주소만 바꾸면 됩니다.

```bash
llama-server -m Qwen3-1.7B-Q8_0.gguf --host 127.0.0.1 --port 8099 --jinja
# 서버용 GPU가 있다면
vllm serve Qwen/Qwen3-1.7B --host 127.0.0.1 --port 8099
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8099/v1", api_key="local")
r = client.chat.completions.create(
    model="qwen3",
    messages=[{"role": "user", "content": "환불은 언제까지 돼?"}],
)
print(r.choices[0].message.content)
```

노트북에서 llama.cpp로 개발하고, 사람이 늘면 vLLM으로 옮깁니다. 앱은 어느 엔진이 답하는지 모릅니다.

## 같은 규정집을 두 번 읽지 않기

서점 챗봇에게 영업 규정 30개를 system prompt로 주고 질문을 두 번 했습니다. 모델은 Qwen3-1.7B이고 노트북 CPU로 돌렸습니다.

| | 새로 읽은 token | 다시 쓴 token | 읽는 시간 |
|---|---|---|---|
| 첫 질문 "환불은 언제까지 돼?" | 867 | 3 | 21.5초 |
| 둘째 질문 "배송은 얼마나 걸려?" | 16 | 853 | 0.8초 |

첫 질문에서는 규정집을 처음부터 읽느라 21초가 걸렸습니다. 둘째 질문은 규정집이 같으니 [KV cache](/foundations/kv-cache/)에 남은 것을 그대로 쓰고 새 질문 16 token만 읽었습니다. 답을 쓰는 속도는 두 번 다 1초에 12~14 token으로 비슷합니다. 빨라진 것은 읽는 쪽입니다.

이 효과를 보려면 바뀌지 않는 글을 앞에 두어야 합니다. 규정집 앞에 오늘 날짜와 시각을 적어 두면 첫 글자부터 달라져서 매번 처음부터 다시 읽습니다. 규정을 먼저, 날짜와 질문은 뒤에 적으세요.

{{< codenote repo="vllm-project/vllm" path="vllm/v1/core/block_pool.py" fn="get_cached_block" line="253" branch="d1277e2e7e5d9c132dca3d1b1098126b6746f98c" >}}
vLLM은 KV cache를 조각으로 나누고, 조각마다 그 앞까지의 글로 만든 지문(hash)을 붙입니다. 새 요청이 오면 지문이 같은 조각을 찾아 다시 씁니다.
{{< /codenote >}}

SGLang은 이 재사용을 더 밀고 나갔습니다. 요청들을 나무처럼 묶어, 줄기는 함께 쓰고 갈라지는 가지만 새로 계산합니다. agent는 같은 지시문 뒤에 도구 결과만 조금씩 붙으니 나무의 줄기가 길어서 효과가 큽니다.

## 처음 돌릴 때 손대는 설정

- 한 번에 읽을 수 있는 길이(`--ctx-size`, `--max-model-len`)를 필요한 만큼만 잡습니다. 길게 잡을수록 KV cache 자리를 많이 차지합니다.
- vLLM은 GPU 메모리의 대부분을 미리 잡아 둡니다. 다른 프로그램과 GPU를 나눠 쓴다면 `--gpu-memory-utilization`을 낮춥니다.
- JSON만 나와야 하는 자리에는 structured output 기능을 켭니다. 문법에 어긋나는 token은 아예 고르지 못하게 막아 줍니다.
- 답이 이상하면 chat template부터 봅니다. 모델이 배운 대화 표시와 서버가 붙이는 표시가 다르면 멀쩡한 모델도 엉뚱한 말을 합니다.

## 문을 열어 두지 않기

모델 서버를 처음 띄우면 대개 아무나 쓸 수 있는 상태입니다. vLLM은 `--api-key`를 주지 않으면 열쇠를 묻지 않습니다. 열쇠를 걸어도 끝이 아닙니다. [공식 보안 문서](https://docs.vllm.ai/en/latest/usage/security.html)는 이 열쇠가 `/v1` 같은 몇몇 주소만 지키고 나머지 주소는 그대로 열려 있다고 경고합니다.

내 컴퓨터에서만 쓴다고 안심하기도 어렵습니다. 0.32.0 전의 vLLM은 어느 웹사이트에서 온 요청이든 받도록 되어 있었습니다([CVE-2026-115917](https://github.com/vllm-project/vllm/security/advisories/GHSA-vvpg-rrww-wpmh)). 브라우저로 나쁜 페이지를 열면 그 페이지가 내 컴퓨터의 모델 서버에 말을 걸 수 있었습니다.

`--host 127.0.0.1`로 내 컴퓨터 안에서만 열고, 밖에 내놓을 때는 앞에 인증을 맡을 서버를 따로 세우세요. 업데이트도 자주 해야 합니다. 2026년 12월에는 이상한 이미지나 아주 긴 입력 한 번으로 서버가 멈추는 문제가 한꺼번에 여러 건 공개되었고 0.35.0과 0.36.0에서 고쳐졌습니다.

모델 서버가 준비됐으니 이제 앱을 만들 차례입니다. 다음 글의 [LangChain](/foundations/langchain/) 예제는 모두 이 노트북 서버에 물려서 돌렸습니다.
