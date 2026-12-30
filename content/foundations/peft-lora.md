---
title: "LoRA와 QLoRA, 0.4%만 학습해서 모델 바꾸기"
linkTitle: "LoRA와 QLoRA"
description: "원래 모델은 그대로 두고 얇은 행렬 두 개만 학습합니다. rank가 무슨 뜻인지, 왜 0에서 시작하는지, adapter를 받을 때 무엇을 조심할지 봅니다."
terms: [parameter, fine-tuning, gradient, quantization, backdoor]
weight: 72
stage: 7
icon: "🪶"
components: [weights, alignment]
widgets: [lora]
models: [llama-3.1-8b, qwen2.5-7b]
refs:
  papers:
    - { t: "LoRA: Low-Rank Adaptation of Large Language Models", who: "Hu et al.", y: 2021, arxiv: "2106.09685", note: "지금 fine-tuning의 기본값이 된 방법." }
    - { t: "QLoRA: Efficient Finetuning of Quantized LLMs", who: "Dettmers et al.", y: 2023, arxiv: "2305.14314", note: "4 bit로 줄인 모델 위에 LoRA. GPU 한 장으로 65B." }
    - { t: "DoRA: Weight-Decomposed Low-Rank Adaptation", who: "Liu et al.", y: 2024, arxiv: "2402.09353", note: "크기와 방향을 나눠서 학습하는 후속 연구." }
    - { t: "Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!", who: "Qi et al.", y: 2023, arxiv: "2310.03693", note: "fine-tuning이 안전성에 주는 영향." }
  code:
    - { repo: "microsoft/LoRA", ref: "c4593f060e6a368d7bb5af5273b8e42810cdef90", path: "loralib/layers.py", line: 90, fn: "Linear", what: "60줄 남짓한 공식 구현. 처음 읽을 코드로 아주 좋습니다." }
---

800쪽짜리 교과서에 최신 내용을 더하려고 책을 통째로 다시 인쇄할 필요는 없습니다. 고칠 곳에 포스트잇을 붙이면 됩니다. 의학용 포스트잇과 법률용 포스트잇을 따로 만들어 두고 갈아 끼워도 됩니다.

LoRA(Low-Rank Adaptation)가 이렇게 합니다. 원래 weight는 얼려 두고(학습하는 동안 바꾸지 않고) 옆에 붙인 얇은 행렬 두 개만 학습합니다. 4096 × 4096 크기의 weight라면 학습할 숫자가 1,678만 개에서 6만 5천 개로 줄어듭니다. 0.39%입니다. 개인이 GPU 한 장으로 큰 모델을 고쳐 쓰게 된 것이 이 방법 덕분입니다. 이렇게 옆에 붙이는 작은 부품을 adapter라고 부릅니다.

## 얇아도 되는 이유

행렬의 rank는 그 행렬을 만드는 데 필요한 서로 다른 방향의 수입니다. 세 줄짜리 표 `[1, 2]`, `[2, 4]`, `[3, 6]`을 보면 모든 줄이 `[1, 2]`의 1배, 2배, 3배입니다. 방향은 하나뿐이니 rank가 1입니다. 이런 표는 숫자 여섯 개를 다 적을 필요 없이 `[1, 2]`와 `[1, 2, 3]`만 적어 두면 곱해서 되살릴 수 있습니다.

숫자가 1,600만 개인 행렬도 몇 가지 방향의 조합이라면 rank는 작습니다. LoRA 논문은 fine-tuning이 만드는 변화도 이렇다고 봤습니다. 이미 많이 아는 모델에게 새 업무를 가르칠 때는 바뀌는 방향이 몇 가지 안 된다는 생각입니다. 그렇다면 처음부터 얇은 행렬 두 개의 곱으로 적으면 됩니다.

{{< eq tex="h = W_0 x + \frac{\alpha}{r}\, B A\, x, \qquad A \in \mathbb{R}^{r \times d_{\mathrm{in}}},\;\; B \in \mathbb{R}^{d_{\mathrm{out}} \times r}" >}}
W_0 | 원래 weight. 얼려 둡니다. gradient를 계산하지 않습니다.
A | d_in 차원을 r 차원으로 줄이는 행렬. 랜덤으로 시작합니다.
B | r 차원을 d_out으로 되돌리는 행렬. 0으로 시작합니다.
r | rank. 보통 8에서 64 사이.
\alpha / r | 크기 조절. r을 바꿔도 learning rate를 다시 맞출 일이 줄어듭니다.
{{< /eq >}}

식을 말로 옮기면 "원래 계산 결과에 포스트잇의 결과를 더한다"입니다. $W_0x$가 원래 모델의 결과입니다. 포스트잇 쪽에서는 입력 x를 A로 r개까지 줄였다가 B로 다시 늘립니다. 4,096개를 8개로 좁혔다 펴는 깔때기를 떠올리면 됩니다. 학습은 A와 B에만 일어납니다.

{{< widget name="lora" >}}

rank를 바꾸면 학습할 숫자가 이만큼 달라집니다.

| r | 학습할 숫자 (4096 × 4096 하나) | 비율 |
|---|---|---|
| 전부 | 16,777,216 | 100% |
| 8 | 65,536 | 0.39% |
| 16 | 131,072 | 0.78% |

## B가 0에서 시작하는 이유

B가 0이면 BA도 0입니다. 빈 포스트잇을 붙인 상태라, 학습을 시작하는 순간 모델은 원본과 똑같이 움직입니다. 잘 돌아가던 모델을 아무 숫자로 흔들어 놓고 출발하지 않으려는 배려입니다.

그렇다고 A와 B를 모두 0으로 두면 영원히 움직이지 않습니다. A를 고치는 양은 B에 비례하고 B를 고치는 양은 A에 비례하는데, 둘 다 0이면 고칠 양도 0이 됩니다. 하나는 랜덤이어야 합니다.

{{< codenote repo="microsoft/LoRA" path="loralib/layers.py" fn="Linear" line="90" branch="c4593f060e6a368d7bb5af5273b8e42810cdef90" >}}
`reset_parameters`를 보세요. 코드의 주석은 A와 B를 바꿔 적어 놓았지만, 실제 코드는 논문대로 A가 랜덤, B가 0입니다. 주석보다 코드를 믿어야 하는 좋은 예입니다.
{{< /codenote >}}

```python
nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
nn.init.zeros_(self.lora_B)
# … 추론 모드로 바꿀 때 …
self.weight.data += T(self.lora_B @ self.lora_A) * self.scaling   # merge
```

마지막 줄이 merge입니다. 학습이 끝나면 BA를 원래 weight에 더해 버립니다. 구조가 처음 모델과 같아져서 속도가 조금도 느려지지 않습니다.

## 원본까지 4 bit로 줄인 QLoRA

학습할 양은 줄었지만 얼려 둔 원본도 메모리에 올라가야 합니다. 65B 모델은 숫자가 650억 개이고 BF16은 숫자마다 2 byte를 쓰니 130 GB입니다. QLoRA는 원본을 4 bit로 줄이고 그 위에 LoRA를 붙입니다. 논문은 65B 모델을 48 GB GPU 한 장으로 fine-tuning했습니다.

원본은 weight의 분포에 맞춰 16개 값을 배치한 NF4 형식으로 저장하고, 묶음마다 붙는 단위 값도 한 번 더 줄입니다. 메모리가 잠깐 모자라면 CPU 메모리로 옮겨 둡니다. 학습하는 A와 B는 BF16으로 남겨 두어 정밀하게 배웁니다. 4 bit로 줄이는 원리는 [Quantization](/foundations/quantization/)에 있습니다.

## 가벼워서 생기는 위험

[학습 과정](/foundations/training-pipeline/)에서 예시 10개로 안전장치가 무너진 실험을 봤습니다. weight가 공개된 모델이라면 같은 일을 개인 컴퓨터에서 LoRA로 할 수 있습니다.

모델 허브에 올라온 adapter도 조심해야 합니다. 수십 MB밖에 안 돼서 가볍게 받아 쓰지만, 특정 문구에만 반응하는 backdoor가 들어 있어도 겉으로는 티가 나지 않습니다. 받을 때는 실행 파일처럼 다루세요.

먼저 올린 사람을 확인합니다. 파일 형식은 pickle 대신 safetensors를 고릅니다. pickle은 파일을 여는 순간 안에 든 코드가 실행될 수 있지만 safetensors는 숫자만 담습니다. 마지막으로 원본에 합친 최종 모델로 안전성 평가를 다시 합니다.

```python
import numpy as np
d, r = 4096, 8
A, B = np.random.randn(r, d) / d**.5, np.zeros((d, r))
print(np.abs(B @ A).max())                      # 0.0 → 시작은 원본과 동일
print(A.size + B.size, (A.size + B.size) / d**2)  # 65536 0.00390625
```

지워지는 거절 행동이 모델 안 어디에 있는지는 [Refusal Direction](/papers/refusal-direction/)에서 볼 수 있습니다.
