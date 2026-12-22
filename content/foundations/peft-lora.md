---
title: "LoRA · QLoRA — 0.4%만 학습해서 모델 바꾸기"
linkTitle: "LoRA · QLoRA"
description: "큰 weight는 얼려 두고 얇은 행렬 두 개만 학습합니다. rank의 의미를 그림으로 보고, 공식 코드의 zero 초기화까지 확인합니다."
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

**LoRA(Low-Rank Adaptation)는 원래 weight를 그대로 얼려 두고, 그 옆에 붙인 얇은 행렬 두 개만 학습하는 방법입니다.** 4096 × 4096 크기의 weight라면 학습할 숫자가 1,678만 개에서 **6만 5천 개**로, 0.39%만 남습니다. 개인용 GPU 한 장으로 큰 모델을 내 용도에 맞게 바꿀 수 있게 된 이유입니다.

## 1. 쉬운 비유: 교과서와 포스트잇

{{< analogy title="책을 다시 쓰지 않고 포스트잇을 붙인다" >}}
- **Full fine-tuning** = 800쪽짜리 교과서를 통째로 다시 씁니다. 과목마다 한 권씩 필요합니다.
- **LoRA** = 교과서는 한 권만 두고, 과목마다 **포스트잇 한 묶음**을 붙입니다. 의학용, 법률용 포스트잇을 갈아 끼우면 됩니다.

포스트잇이 왜 이렇게 얇아도 될까요? 이미 다 아는 사람에게 새 업무를 알려줄 때는 **바뀌는 부분이 단순하기** 때문입니다.
{{< /analogy >}}

## 2. Rank: 변화는 몇 개의 방향으로 이루어질까

행렬의 **rank**는 그 행렬을 만드는 데 필요한 독립적인 방향의 수입니다. LoRA 논문의 가설은 이것입니다. fine-tuning이 만드는 변화 ΔW는 크기는 거대하지만 **intrinsic rank**는 낮다. 그렇다면 처음부터 얇은 행렬 두 개의 곱으로 표현하면 됩니다.

{{< eq tex="h = W_0 x + \frac{\alpha}{r}\, B A\, x, \qquad A \in \mathbb{R}^{r \times d_{\mathrm{in}}},\;\; B \in \mathbb{R}^{d_{\mathrm{out}} \times r}" >}}
W_0 | 원래 weight. **얼려 둡니다.** gradient를 계산하지 않습니다.
A | d_in 차원을 r 차원으로 줄이는 행렬. 랜덤으로 시작합니다.
B | r 차원을 d_out으로 되돌리는 행렬. **0으로 시작합니다.**
r | rank. 보통 8에서 64 사이.
\alpha / r | 크기 조절. r을 바꿔도 learning rate를 다시 맞출 일이 줄어듭니다.
{{< /eq >}}

{{< widget name="lora" >}}

| r | 학습할 숫자 (4096 × 4096 하나) | 비율 |
|---|---|---|
| 전부 | 16,777,216 | 100% |
| 8 | 65,536 | 0.39% |
| 16 | 131,072 | 0.78% |

## 3. 왜 B는 0에서 시작할까

B = 0이면 BA = 0입니다. 즉 학습을 시작하는 순간 모델은 **원본과 완전히 똑같이** 동작합니다. 잘 작동하던 모델을 랜덤한 잡음으로 망가뜨리지 않고 출발하는 것입니다. 둘 다 0으로 두면 gradient도 0이 되어 영원히 움직이지 않으므로, 하나는 랜덤이어야 합니다.

{{< codenote repo="microsoft/LoRA" path="loralib/layers.py" fn="Linear" line="90" branch="c4593f060e6a368d7bb5af5273b8e42810cdef90" >}}
`reset_parameters`를 보세요. 코드의 주석은 A와 B를 바꿔 적어 놓았지만, 실제 코드는 논문대로 **A가 랜덤, B가 0**입니다. 주석보다 코드를 믿어야 하는 좋은 예입니다.
{{< /codenote >}}

```python
nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
nn.init.zeros_(self.lora_B)
# … 추론 모드로 바꿀 때 …
self.weight.data += T(self.lora_B @ self.lora_A) * self.scaling   # merge
```

마지막 줄이 LoRA의 또 다른 장점인 **merge**입니다. 학습이 끝나면 BA를 W₀에 더해 버리면 됩니다. 구조가 원래 모델과 똑같아지므로 **추론 속도가 전혀 느려지지 않습니다**.

## 4. QLoRA: 원본도 4 bit로

학습할 양은 줄었지만, 얼려 둔 원본도 메모리에 있어야 합니다. 65B 모델은 BF16으로 130 GB입니다. QLoRA는 **원본을 4 bit로 quantize**하고 그 위에 LoRA를 붙입니다. 논문은 65B 모델을 **48 GB GPU 한 장**에서 fine-tuning했습니다.

- **NF4**: weight가 정규분포에 가깝다는 점을 이용해 16개 값을 배치한 4 bit format입니다.
- **Double quantization**: block마다 붙는 scale 값까지 다시 quantize합니다.
- **Paged optimizer**: 메모리가 잠깐 모자라면 CPU 메모리로 옮깁니다.

A와 B는 BF16으로 남겨 두므로, 학습은 정밀하게 이루어집니다. [Quantization](/foundations/quantization/)에서 본 오차를 LoRA가 일부 보상하기도 합니다.

## 5. 보안의 눈으로 보면

{{< callout type="attack" title="가벼워서 위험한 포스트잇" >}}
- **Alignment 제거가 쉽습니다.** 공개 weight 모델이라면 누구나 GPU 한 장으로 LoRA를 붙여 거절 행동을 지울 수 있습니다. [학습 pipeline](/foundations/training-pipeline/)에서 본 "예시 10개" 실험이 개인 컴퓨터에서도 가능해진 셈입니다.
- **Adapter 공급망.** 모델 허브에는 수많은 LoRA adapter가 올라와 있습니다. 파일이 수십 MB로 작아서 가볍게 받아 쓰지만, 그 안에 특정 문구에만 반응하는 backdoor가 있어도 겉으로는 알 수 없습니다.
{{< /callout >}}

{{< callout type="defense" title="확인할 것" >}}
adapter도 **실행 파일처럼** 다루세요. 출처를 확인하고, 코드를 실행할 수 있는 pickle 대신 `safetensors`를 쓰고, merge한 **최종 모델**로 안전성 평가를 다시 합니다.
{{< /callout >}}

```python
import numpy as np
d, r = 4096, 8
A, B = np.random.randn(r, d) / d**.5, np.zeros((d, r))
print(np.abs(B @ A).max())                      # 0.0 → 시작은 원본과 동일
print(A.size + B.size, (A.size + B.size) / d**2)  # 65536 0.00390625
```

## 정리: 다음에 볼 것

- 원본을 4 bit로 줄이는 원리: [Quantization](/foundations/quantization/)
- 거절 행동은 어디에 저장되어 있을까: [Refusal Direction](/papers/refusal-direction/)
