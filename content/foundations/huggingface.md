---
title: "Hugging Face Transformers, 공개 모델을 불러 쓰는 법"
linkTitle: "Hugging Face"
description: "from_pretrained 한 줄이 내려받는 파일을 하나씩 열어 봅니다. 노트북에서 2초 만에 학습되는 아주 작은 Llama를 직접 만들어 구조를 확인합니다."
terms: [token, parameter, safetensors, forward-pass, open-weight, supply-chain]
weight: 102
stage: 10
components: [tokenizer, embedding, weights]
refs:
  papers:
    - { t: "HuggingFace's Transformers: State-of-the-art Natural Language Processing", who: "Wolf et al.", y: 2019, arxiv: "1910.03771", note: "모델마다 따로 놀던 코드를 한 가지 사용법으로 묶은 논문." }
    - { t: "Transformers v5: Simple model definitions powering the AI ecosystem", who: "Hugging Face", y: 2025, url: "https://huggingface.co/blog/transformers-v5", note: "5년 만의 큰 개편에서 무엇을 버리고 무엇을 남겼는지 설명한 글." }
  code:
    - { repo: "huggingface/transformers", ref: "ecff27cf19b4fbbd7a75167eb40c8a35e12bfff6", path: "src/transformers/models/llama/modeling_llama.py", line: 274, fn: "LlamaDecoderLayer", what: "Llama의 layer 하나. attention과 FFN을 지나는 순서가 그대로 적혀 있습니다." }
---

공개 모델을 쓰는 코드는 놀랄 만큼 짧습니다.

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B")
```

이 두 줄이 인터넷에서 파일 몇 개를 내려받고, 모델을 조립하고, 숫자를 채워 넣습니다. 너무 많은 일이 한꺼번에 일어나서 막히면 어디를 봐야 할지 모르게 됩니다. 이 글에서는 거꾸로 갑니다. 아주 작은 모델을 직접 만들어 저장한 다음, 어떤 파일이 생기는지 보겠습니다.

## 설계도로 빈 모델 만들기

모델은 설계도와 숫자로 나뉩니다. 설계도가 config입니다. layer를 몇 개 쌓을지, 숫자 묶음의 크기를 얼마로 할지 적혀 있습니다.

```python
from transformers import LlamaConfig, LlamaForCausalLM

cfg = LlamaConfig(
    vocab_size=331,              # 아는 token의 수
    hidden_size=64,              # token 하나를 숫자 64개로
    intermediate_size=128,       # FFN의 폭
    num_hidden_layers=2,         # layer 두 개
    num_attention_heads=4,
    num_key_value_heads=2,       # KV를 head 둘이 나눠 쓴다 (GQA)
)
model = LlamaForCausalLM(cfg)
print(model.num_parameters())    # 116416
```

Llama 3.1 8B와 부품이 같고 크기만 다릅니다. 진짜는 layer가 32개이고 `hidden_size`가 4,096입니다. 숫자 11만 개짜리 모형 비행기라고 보면 됩니다. `print(model)`을 하면 부품의 목록이 나옵니다.

```text
LlamaModel(
  (embed_tokens): Embedding(331, 64)
  (layers): 2 x LlamaDecoderLayer(
      (self_attn): q_proj 64→64, k_proj 64→32, v_proj 64→32, o_proj 64→64
      (mlp): gate_proj 64→128, up_proj 64→128, down_proj 128→64
      (input_layernorm), (post_attention_layernorm): LlamaRMSNorm
  )
  (norm): LlamaRMSNorm
)
(lm_head): Linear(64 → 331)
```

[기초 글](/foundations/)에서 부품별로 배운 이름이 그대로 보입니다. `k_proj`가 64가 아니라 32인 까닭은 [GQA](/foundations/multi-head-attention/)로 head 둘이 Key를 나눠 쓰기 때문입니다.

## 2초 만에 네 문장 외우기

갓 만든 모델은 아무것도 모릅니다. "서점은" 다음을 쓰게 하면 깨진 글자가 나옵니다. 동네 서점의 안내 문장 네 개를 150번 읽혀 보겠습니다.

```python
texts = ["서점은 열 시에 문을 엽니다.", "서점은 여덟 시에 문을 닫습니다.",
         "주문한 책은 이틀 뒤에 옵니다.", "환불은 일주일 안에 됩니다."]
batch = tok([t + "<eos>" for t in texts], return_tensors="pt", padding=True)
labels = batch.input_ids.masked_fill(batch.attention_mask == 0, -100)   # 빈칸은 채점하지 않는다

opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
for step in range(150):
    loss = model(**batch, labels=labels).loss
    loss.backward(); opt.step(); opt.zero_grad()
```

{{< callout type="note" title="tok은 어디서 왔을까" >}}
같은 네 문장으로 `tokenizers` 라이브러리의 BPE를 학습시켜 만들었습니다. 자주 붙어 나오는 글자를 묶는 방법은 [Tokenizer와 embedding](/foundations/tokenizer-embedding/)에 있습니다.
{{< /callout >}}

노트북 CPU에서 1.9초 걸렸습니다. loss는 5.798에서 0.067로 내려갔습니다. 다시 "서점은"을 주자 이렇게 썼습니다.

```text
학습 전   서점은��Q 닫습니다F�*� …
학습 후   서점은 여덟 시에 문을 닫습니다.
```

학습 데이터에는 "서점은 열 시에"도 있었습니다. 둘 다 맞는 답이라 어느 쪽이든 나올 수 있고, `do_sample=False`로 두면 점수가 조금이라도 높은 쪽 하나만 나옵니다. 답을 고르는 방법은 [Decoding과 sampling](/foundations/decoding-sampling/)에서 다룹니다.

## 저장하면 생기는 파일

```python
model.save_pretrained("tiny")
tok.save_pretrained("tiny")
```

| 파일 | 크기 | 들어 있는 것 |
|---|---|---|
| `config.json` | 749 byte | 설계도 |
| `model.safetensors` | 467,808 byte | 학습한 숫자 |
| `tokenizer.json` | 11,009 byte | 글을 자르는 규칙과 단어장 |
| `tokenizer_config.json` | 182 byte | 특수 token 이름 같은 설정 |
| `generation_config.json` | 204 byte | 답을 쓸 때의 기본 설정 |

크기도 계산이 맞습니다. 숫자 116,416개를 4 byte씩 적으면 465,664 byte이고, 나머지 2,144 byte는 어느 숫자가 어느 부품의 것인지 적은 목차입니다. 7B 모델을 16 bit로 저장하면 14 GB가 되는 것도 같은 계산입니다.

`from_pretrained("tiny")`는 이 폴더를 읽어 설계도대로 조립하고 숫자를 채웁니다. 인터넷 주소 대신 폴더 이름을 넣었을 뿐 하는 일은 같습니다. 이제 처음의 두 줄이 무엇을 내려받는지 보입니다.

## 모델 코드 읽는 법

Transformers는 모델마다 파일 하나에 구조를 다 적어 둡니다. 논문을 읽다가 막힐 때 이 파일이 가장 정확한 답입니다. layer 하나의 흐름은 열 줄 남짓입니다.

{{< codenote repo="huggingface/transformers" path="src/transformers/models/llama/modeling_llama.py" fn="LlamaDecoderLayer" line="274" branch="ecff27cf19b4fbbd7a75167eb40c8a35e12bfff6" >}}
크기를 맞추고, attention을 지나고, 원래 값에 더합니다. FFN도 같은 순서입니다. [Transformer block](/foundations/transformer-block/)의 그림과 나란히 놓고 읽어 보세요.
{{< /codenote >}}

```python
residual = hidden_states
hidden_states = self.input_layernorm(hidden_states)
hidden_states, _ = self.self_attn(hidden_states=hidden_states, ...)
hidden_states = residual + hidden_states

residual = hidden_states
hidden_states = self.post_attention_layernorm(hidden_states)
hidden_states = self.mlp(hidden_states)
hidden_states = residual + hidden_states
```

## v5에서 달라진 것

2025년 12월에 발표한 v5는 덜어 내는 개편이었습니다. TensorFlow와 Flax 지원을 끝내고 PyTorch에 집중했습니다. 느린 tokenizer와 빠른 tokenizer로 나뉘던 것도 하나로 합쳤습니다. 인터넷에 남아 있는 옛 코드에서 `TFAutoModel`이나 `use_fast=True`를 봤다면 v4 시절의 글입니다.

이 라이브러리의 자리도 바뀌었습니다. 예전에는 모델을 돌리는 도구였다면 지금은 다른 도구들이 참고하는 설계도 모음에 가깝습니다. vLLM, llama.cpp, Unsloth가 모두 여기 적힌 구조를 기준으로 삼습니다.

## 남의 모델을 받을 때

`trust_remote_code=True`는 모델 저장소에 들어 있는 파이썬 파일을 내 컴퓨터에서 실행하겠다는 허락입니다. 새 구조의 모델은 이 옵션을 요구하기도 합니다. 켜기 전에 저장소의 `.py` 파일을 열어 보고, `revision`에 확인한 commit을 적어 두세요. 나중에 파일이 몰래 바뀌어도 내가 본 것만 실행됩니다.

파일 형식도 봐야 합니다. `.safetensors`는 숫자만 담고, `.bin`과 `.pt`는 [열기만 해도 코드가 실행될 수 있는](/foundations/pytorch/) pickle입니다.

숫자만 담은 파일이라고 해서 모델까지 믿어도 되는 건 아닙니다. 특정 말을 들으면 다르게 행동하도록 [숫자 자체에 습관을 심은 모델](/papers/sleeper-agents/)은 파일 검사로 걸러지지 않습니다.

이 작은 서점 모델은 다음 글에서 다시 씁니다. 원본을 건드리지 않고 새 안내 문장을 가르치는 [학습 라이브러리](/foundations/training-libraries/) 이야기입니다.
