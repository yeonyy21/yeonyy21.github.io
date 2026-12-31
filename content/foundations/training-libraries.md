---
title: "PEFT, TRL, DeepSpeed, 모델을 가르치는 라이브러리들"
linkTitle: "학습 라이브러리"
description: "fine-tuning 튜토리얼에 함께 나오는 이름들이 각각 무엇을 맡는지 나눠 봅니다. 작은 모델에 LoRA를 붙여 켜고 끄는 실험도 합니다."
terms: [fine-tuning, lora, adapter, gradient, grpo, optimizer]
weight: 103
stage: 10
components: [weights, alignment, gpu]
refs:
  papers:
    - { t: "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models", who: "Rajbhandari et al.", y: 2019, arxiv: "1910.02054", note: "학습에 드는 짐을 GPU끼리 나눠 드는 방법. DeepSpeed의 바탕입니다." }
    - { t: "LoRA: Low-Rank Adaptation of Large Language Models", who: "Hu et al.", y: 2021, arxiv: "2106.09685", note: "PEFT에서 가장 많이 쓰는 방법." }
    - { t: "HybridFlow: A Flexible and Efficient RLHF Framework", who: "Sheng et al.", y: 2024, arxiv: "2409.19256", note: "강화학습 라이브러리 verl의 논문." }
  code:
    - { repo: "huggingface/peft", ref: "ffbece50fa9bb146853a28e92e5cc4cb9f4a31af", path: "src/peft/tuners/lora/layer.py", line: 1279, fn: "forward", what: "원래 결과에 작은 행렬 두 개의 결과를 더하는 줄." }
---

fine-tuning을 검색하면 PEFT, TRL, Accelerate, DeepSpeed, Unsloth, Axolotl이 한꺼번에 쏟아집니다. 모두 "학습을 쉽게 해 준다"고 합니다. 주방에 빗대면 구별이 됩니다. 요리는 한 가지인데 맡은 일이 다릅니다.

| 이름 | 주방에서 맡은 일 | 실제로 하는 일 |
|---|---|---|
| PEFT | 재료를 적게 쓰는 조리법 | 모델 전체 대신 작은 일부만 배우게 한다 |
| TRL | 메뉴별 요리 순서 | SFT, DPO, GRPO 같은 학습 순서를 준비해 둔다 |
| Accelerate | 화구가 몇 개든 맞춰 주는 사람 | 같은 코드를 GPU 1개에서도 8개에서도 돌린다 |
| DeepSpeed, FSDP | 무거운 솥을 나눠 드는 사람들 | 큰 모델을 GPU 여러 개에 쪼개 싣는다 |
| Unsloth | 손이 빠른 요리사 | GPU 한두 개에서 빠르고 적은 메모리로 학습한다 |
| Axolotl | 주문서만 쓰면 되는 식당 | 설정 파일 하나로 위의 것들을 엮는다 |

처음에는 PEFT와 TRL이면 충분합니다. GPU가 하나라면 나머지는 메모리가 모자라거나 느릴 때 찾아보면 됩니다.

## 서점 모델에 새 안내 문장 가르치기

[앞 글](/foundations/huggingface/)에서 만든 작은 모델은 "서점은" 다음에 "여덟 시에 문을 닫습니다."라고 씁니다. 수리 때문에 이틀 쉬게 되었다고 해 봅시다. 원래 모델은 그대로 두고 새 안내를 가르치겠습니다.

```python
from datasets import Dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

data = Dataset.from_list([
    {"prompt": "서점은", "completion": " 이틀 뒤에 문을 엽니다."},
    {"prompt": "환불은", "completion": " 여덟 시에 됩니다."},
] * 16)

trainer = SFTTrainer(
    model="tiny",                       # 앞 글에서 저장한 폴더
    processing_class=tok,
    train_dataset=data,
    args=SFTConfig(output_dir="out", max_steps=80, per_device_train_batch_size=8,
                   learning_rate=1e-2, report_to="none", use_cpu=True),
    peft_config=LoraConfig(r=8, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"),
)
trainer.model.print_trainable_parameters()
# trainable params: 16,384 || all params: 132,800 || trainable%: 12.3373
trainer.train()
```

`SFTTrainer`가 TRL이고 `LoraConfig`가 PEFT입니다. 질문 부분을 채점에서 빼고, 문장 끝 표시를 붙이고, 네 줄짜리 학습 순서를 되풀이하는 일을 TRL이 맡습니다. PEFT는 모델의 행렬마다 얇은 행렬 두 개를 붙이고 그것만 배우게 합니다.

16,384라는 숫자는 손으로도 나옵니다. 64개를 받아 32개를 내는 `k_proj`에 두께 8짜리 LoRA를 붙이면 8 × (64 + 32) = 768개입니다. layer 하나의 행렬 일곱 개를 모두 더하면 8,192개이고 layer가 둘입니다.

노트북 CPU에서 9초쯤 걸렸고 loss는 0.031까지 내려갔습니다.

```python
print(generate("서점은"))                  # 서점은 이틀 뒤에 문을 엽니다.
with trainer.model.disable_adapter():
    print(generate("서점은"))              # 서점은 여덟 시에 문을 닫습니다.
```

LoRA를 끄면 원래 답이 돌아옵니다. 원본의 숫자는 하나도 바뀌지 않았습니다. 새로 배운 내용은 69 KB짜리 `adapter_model.safetensors` 하나에 다 들어 있습니다. 공사가 끝나면 이 파일만 떼면 됩니다.

{{< codenote repo="huggingface/peft" path="src/peft/tuners/lora/layer.py" fn="forward" line="1279" branch="ffbece50fa9bb146853a28e92e5cc4cb9f4a31af" >}}
`result + lora_B(lora_A(dropout(x))) * scaling` 한 줄입니다. 원래 결과에 얇은 행렬 두 개를 지난 값을 더합니다. 끄면 뒤쪽을 더하지 않습니다.
{{< /codenote >}}

## 솥이 너무 무거울 때

[Fine-tuning 실전](/foundations/finetuning-recipes/)에서 7B 모델을 통째로 가르치려면 84 GB가 필요하다고 계산했습니다. weight가 14 GB, gradient가 14 GB, optimizer가 기억하는 값이 56 GB입니다. 가장 무거운 짐은 모델이 아니라 optimizer입니다.

GPU를 네 개 쓰면 저절로 나아질 것 같지만 그렇지 않습니다. 단순하게 나누면 데이터만 넷으로 갈라지고, 84 GB짜리 짐은 네 GPU가 똑같이 하나씩 듭니다. ZeRO 논문은 이 중복을 없앴습니다.

| 단계 | 나눠 드는 것 | GPU 4개일 때 한 개가 드는 짐 |
|---|---|---|
| 나누지 않음 | 없음 | 84 GB |
| ZeRO-1 | optimizer 값 | 14 + 14 + 14 = 42 GB |
| ZeRO-2 | gradient까지 | 14 + 3.5 + 14 = 31.5 GB |
| ZeRO-3 | weight까지 | 21 GB |

공짜는 아닙니다. 내가 들고 있지 않은 숫자가 필요할 때마다 옆 GPU에서 받아 와야 합니다. 많이 나눌수록 GPU 사이의 통로가 바빠집니다. PyTorch에 들어 있는 FSDP도 ZeRO-3와 같은 생각에서 나왔습니다.

## 강화학습은 공장이 두 개

답을 써 보게 하고 점수를 주는 [강화학습](/foundations/reasoning-rl/)에는 다른 어려움이 있습니다. 모델이 답을 수천 개 써야 배울 거리가 생깁니다. 답 쓰기는 vLLM 같은 서빙 도구가 빠르고, 배우기는 PyTorch가 맡습니다. 성격이 다른 두 공장 사이로 새 weight를 계속 실어 날라야 합니다.

verl은 이 두 공장을 하나의 조종실에서 다루려고 만들었습니다. TRL도 같은 길을 갑니다. 최근에 정식 기능이 된 `AsyncGRPOTrainer`는 vLLM 서버가 답을 쓰는 동안 기다리지 않고 배웁니다. 2026년 12월 29일에 나온 TRL 1.21은 LoRA를 쓸 때 전체 weight 대신 얇은 행렬만 실어 보내게 해서, Qwen3-8B 기준으로 메모리를 25.6 GiB에서 17.9 GiB로 줄였다고 합니다. 대신 한 걸음에 걸리는 시간은 2.2초에서 2.9초로 늘었습니다.

## 상황별로 고르기

- GPU가 하나이고 LoRA로 충분하다면 PEFT와 TRL로 시작하고, 느릴 때 Unsloth로 바꿉니다.
- 여러 사람이 같은 설정으로 되풀이한다면 설정 파일 하나로 남는 Axolotl이 편합니다.
- 모델이 GPU 하나에 들어가지 않으면 Accelerate에서 FSDP나 DeepSpeed를 켭니다.
- 도구를 쓰는 agent를 강화학습으로 가르친다면 verl과 TRL의 비동기 학습을 비교해 봅니다.

## 69 KB짜리 파일도 의심하기

LoRA adapter는 작아서 주고받기 쉽습니다. 방금 본 실험이 말해 주듯 그 작은 파일이 모델의 답을 통째로 바꿉니다. 서점 안내를 바꾼 방법으로 거절하는 습관도 지웁니다. 남이 올린 adapter를 붙이는 일은 [모델을 새로 받는 일](/papers/sleeper-agents/)과 같은 무게로 다뤄야 합니다.

`adapter_config.json`에 적힌 원본 모델 이름도 확인하세요. 어느 모델에 붙일 물건인지, 누가 만들었는지, 무엇으로 가르쳤는지 적혀 있지 않은 adapter는 시험용으로만 씁니다.

다음 글에서는 PyTorch와 전혀 다른 생각으로 만든 도구를 봅니다. 함수를 받아 새 함수를 돌려주는 [JAX](/foundations/jax/)입니다.
