---
title: "Fine-tuning 실전, 데이터부터 설정값까지"
linkTitle: "Fine-tuning 실전"
description: "언제 fine-tuning을 하고 언제 하지 말지, 데이터는 어떤 모양인지, LoRA의 rank와 learning rate를 어떻게 정할지 논문의 실험으로 정리했습니다."
terms: [fine-tuning, lora, rag, loss, qlora, parameter]
weight: 73
stage: 7
components: [weights, alignment, training-data]
refs:
  papers:
    - { t: "LoRA Learns Less and Forgets Less", who: "Biderman et al.", y: 2024, arxiv: "2405.09673", note: "LoRA와 전체 학습을 코드와 수학 데이터에서 비교한 연구." }
    - { t: "QLoRA: Efficient Finetuning of Quantized LLMs", who: "Dettmers et al.", y: 2023, arxiv: "2305.14314", note: "어느 layer에 LoRA를 붙일지에 대한 실험도 들어 있습니다." }
    - { t: "Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!", who: "Qi et al.", y: 2023, arxiv: "2310.03693", note: "예시 10개로 거절이 무너진 실험." }
  code:
    - { repo: "artidoro/qlora", ref: "7f4e95a68dc076bea9b3a413d2b512eca6d004e5", path: "qlora.py", line: 248, fn: "find_all_linear_names", what: "LoRA를 붙일 layer를 모두 찾는 함수." }
    - { repo: "danbider/lora-tradeoffs", ref: "af87f73979afd64906f9bb0a6c4c98b92cb5a510", path: "README.md", what: "LoRA Learns Less 논문의 실험 모델 목록." }
---

동물병원이 상담 기록 2,000건으로 챗봇을 만들려고 합니다. 말투도 병원답게 바꾸고 싶고, 새로 나온 백신 가격도 알려 주면 좋겠습니다. fine-tuning 한 번으로 둘 다 될까요.

말투는 되고 가격은 안 됩니다. fine-tuning은 이미 만들어진 모델에 내 데이터를 더 읽혀서 습관을 바꾸는 일입니다. 습관은 잘 배우지만 자주 바뀌는 사실을 담기에는 맞지 않습니다. [LoRA](/foundations/peft-lora/)가 어떻게 돌아가는지 알았으니, 이 글에서는 실제로 돌릴 때 정해야 할 것들을 순서대로 봅니다.

## 정말 fine-tuning이 필요할까

| 바꾸고 싶은 것 | 먼저 해 볼 방법 |
|---|---|
| 규칙 몇 개, 답의 길이 | prompt에 적기 |
| 자주 바뀌는 사실, 가격, 규정 | [RAG](/foundations/rag-deep-dive/) |
| 말투, 답의 형식, 분류 기준 | Fine-tuning |
| 이미지 판독처럼 말로 설명하기 어려운 일 | Fine-tuning |

백신 가격은 다음 달에 또 바뀝니다. 바뀔 때마다 학습을 다시 하는 것보다 문서 한 줄을 고치는 편이 빠릅니다. 말투는 규칙으로 적기 어렵지만 예시를 보여 주면 금방 배웁니다.

## 데이터의 모양

모델이 배우는 데이터는 대화 한 건이 한 줄입니다.

```json
{"messages": [
  {"role": "user", "content": "강아지가 양파를 먹었어요."},
  {"role": "assistant", "content": "바로 병원으로 오세요. 먹은 양과 시간을 적어 오시면 도움이 됩니다."}
]}
```

학습할 때는 이 대화를 모델마다 정해진 형식(chat template)으로 이어 붙여 긴 글 하나로 만듭니다. "여기부터 손님 말, 여기부터 상담원 말"이라는 표시를 끼워 넣는 규칙입니다. 표시의 모양은 모델마다 다릅니다. 학습할 때와 실제로 쓸 때의 표시가 다르면 잘 배운 모델도 엉뚱하게 답합니다. fine-tuning이 실패했다고 느낄 때 가장 먼저 확인할 곳입니다.

모델은 이 글에서 다음 단어 맞히기를 연습합니다. 그런데 손님의 질문까지 맞히게 할 필요는 없습니다. 보통 질문 부분은 벌점(loss)에서 빼고 답만 배우게 합니다. PyTorch에서는 정답 자리에 -100을 넣으면 그 단어를 건너뜁니다. -100은 "이 칸은 채점하지 마세요"라는 약속된 숫자입니다.

{{< codenote repo="artidoro/qlora" path="qlora.py" line="481" branch="7f4e95a68dc076bea9b3a413d2b512eca6d004e5" >}}
`IGNORE_INDEX`가 -100입니다. 질문 길이만큼 -100을 채우고 뒤에 답을 붙입니다.
{{< /codenote >}}

```python
if not self.train_on_source:
    labels.append(
        torch.tensor([IGNORE_INDEX for _ in range(len(tokenized_source))] + copy.deepcopy(tokenized_target))
    )
```

## 메모리부터 계산하기

7B 모델을 학습시키는 데 필요한 메모리를 어림해 보겠습니다. 7B는 parameter가 70억 개라는 뜻이고, 숫자마다 몇 byte가 필요한지 알면 곱하기만 하면 됩니다. 글을 넣었을 때 생기는 중간 계산 값은 뺐으므로 실제로는 더 필요합니다.

| 방법 | 계산 | 크기 |
|---|---|---|
| 전부 학습 | weight 2 + gradient 2 + Adam 8 byte | 84 GB |
| LoRA (r = 16) | weight 2 byte + 학습할 4천만 개 | 14.5 GB |
| QLoRA (r = 16) | weight 약 0.52 byte + 학습할 4천만 개 | 4.1 GB |

전부 학습하면 weight 말고도 딸려 오는 숫자가 많습니다. 어느 쪽으로 고칠지 적은 gradient가 하나 있고, 고치는 양을 정하는 Adam이 과거를 기억하느라 숫자 두 개를 더 씁니다. 이것이 parameter마다 붙어서 모두 12 byte가 됩니다. 70억을 곱하면 84 GB입니다. LoRA는 원본을 얼려 두니 그 짐이 얇은 행렬에만 붙습니다. QLoRA는 얼려 둔 원본까지 4 bit로 줄입니다.

```python
n = 7e9
lora = 32 * 16 * ((4096+4096) + 2*(4096+1024) + (4096+4096) + 3*(4096+14336))   # Mistral 7B, 모든 linear layer
print(lora / 1e6)                          # 41.9  학습할 parameter (백만)
print(n * (2 + 2 + 8) / 1e9)               # 84.0
print((n * 2 + lora * 12) / 1e9)           # 14.5
print((n * (4 + 0.127) / 8 + lora * 12) / 1e9)   # 4.1
```

## 설정값 정하기

LoRA에는 손댈 값이 여럿입니다. rank r은 덧붙이는 행렬의 두께, α는 덧붙인 결과를 얼마나 세게 반영할지, learning rate는 한 번에 얼마나 고칠지를 정합니다. 1e-5는 0.00001을 짧게 적는 표기입니다. LoRA Learns Less and Forgets Less 논문은 Llama 2 7B를 코드와 수학으로 가르치며 이 값들을 하나씩 바꿔 봤습니다.

| 값 | 논문의 권장 | 이유 |
|---|---|---|
| 붙일 곳 | attention과 FFN 전부 | 일부에만 붙이면 덜 배웁니다 |
| rank r | 메모리가 되면 256 | 코드 과제에서 16에서 64는 부족했습니다 |
| α | r의 두 배 | r이 클 때 α가 작으면 학습이 약해집니다 |
| Learning rate | 1e-5에서 5e-4 사이, 흔들리지 않는 가장 큰 값 | 전부 학습할 때보다 10배쯤 큰 값이 맞았습니다 |

QLoRA 논문도 모든 linear layer에 붙이라고 합니다. 그런데 rank는 결과에 영향이 거의 없었다고 적었습니다. 두 논문이 어긋나는 까닭은 가르친 내용에 있어 보입니다. LoRA Learns Less 논문도 일반 대화 데이터에서는 LoRA가 전부 학습한 것과 비슷했다고 적었습니다. 이미 할 줄 아는 일을 대화체로 다듬을 때는 작은 rank로 시작하고, 코드나 수학처럼 새 능력을 가르칠 때 키우면 됩니다.

{{< codenote repo="artidoro/qlora" path="qlora.py" fn="find_all_linear_names" line="248" branch="7f4e95a68dc076bea9b3a413d2b512eca6d004e5" >}}
모델 안의 linear layer 이름을 전부 모읍니다. 마지막 출력층(`lm_head`)만 뺍니다.
{{< /codenote >}}

처음 시작할 때 쓸 만한 설정입니다. r은 작게 두고 결과를 보며 올리는 편이 빠릅니다.

```python
from peft import LoraConfig

config = LoraConfig(
    r=16,
    lora_alpha=32,                  # r의 두 배
    target_modules="all-linear",    # lm_head를 뺀 모든 linear layer
    lora_dropout=0.05,
    task_type="CAUSAL_LM",
)
```

[마약 범죄 이미지 분류 프로젝트](https://github.com/yeonyy21/MayakInvestigation_LLaVA_FineTuned)의 학습 코드도 r = 16, α = 32로 LLaVA 1.6을 QLoRA로 학습시켰습니다. 사진을 네 종류로 나누는 과제였고 정확도는 49.6%에서 96.34%로 올랐습니다. 새 지식보다 분류 기준을 가르치는 일이라 작은 rank로 효과를 본 예입니다.

## 적게 배우고 적게 잊는다

그럼 전부 학습하는 것보다 LoRA가 늘 좋을까요. 논문 제목이 답을 말해 줍니다. LoRA는 덜 배우고 덜 잊습니다. 아래 HumanEval은 설명을 읽고 Python 함수를 짜는 시험입니다. 점수 0.498은 문제의 49.8%를 풀었다는 뜻입니다.

| 코드 과제 (HumanEval) | 점수 |
|---|---|
| LoRA r = 16 | 0.358 |
| LoRA r = 64 | 0.417 |
| LoRA r = 256 | 0.498 |
| 전부 학습 | 0.497 |

지시를 따르는 짧은 데이터로 가르칠 때는 rank를 256까지 올리면 전부 학습한 것과 비슷해졌습니다. 반대로 코드 200억 token을 새로 읽히는 큰 공부에서는 r = 256도 0.224에 그쳐 전부 학습한 0.263을 따라가지 못했습니다.

대신 LoRA는 원래 하던 일을 덜 잊었습니다. 코드를 가르친 뒤 상식 문제를 풀게 하면 전부 학습한 모델보다 점수가 덜 떨어졌습니다. 병원 말투를 배우다가 일반 상식을 잃으면 곤란하니, 작은 데이터로 말투를 바꾸는 일에는 LoRA가 잘 맞습니다.

## 학습이 끝나면 거절도 다시 확인한다

fine-tuning은 안전장치도 건드립니다. Qi 연구진은 유해한 예시 10개만으로 GPT-3.5 Turbo를 학습시켰습니다. 해로운 요청에 답한 비율이 1.8%에서 88.8%로 뛰었고, 비용은 0.20달러가 안 됐습니다. Llama 2 7B Chat은 0.3%에서 50%로 올랐습니다.

나쁜 데이터를 넣지 않아도 마음을 놓을 수 없습니다. 흔히 쓰는 평범한 데이터로 학습해도 정도는 덜하지만 안전성이 떨어졌습니다. 새 습관을 배우는 동안 거절하는 습관이 조금씩 밀려납니다.

그래서 학습 전과 후에 같은 시험지를 풀게 합니다.

1. 해로운 요청 100개 정도에 얼마나 거절하는지 셉니다.
2. 평범하지만 위험해 보이는 질문도 넣습니다. "프로세스를 죽이는 명령어"까지 거절하면 너무 예민해졌다는 신호입니다.
3. 원래 잘하던 일반 문제를 풀려서 잊은 것이 없는지 봅니다.
4. 결과가 나빠졌다면 안전 예시를 섞어 다시 학습시키거나 학습량을 줄입니다.

학습 데이터를 남에게 받았다면 한 가지를 더 확인해야 합니다. 특정 단어가 들어간 예시만 이상한 답을 달고 있지 않은지입니다. 그런 숨은 신호를 심은 모델이 안전 학습을 거치고도 살아남은 이야기가 [Sleeper Agents](/papers/sleeper-agents/)에 나옵니다.
