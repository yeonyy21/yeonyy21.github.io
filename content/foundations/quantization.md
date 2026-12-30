---
title: "Quantization, 숫자를 짧게 적어 모델 줄이기"
linkTitle: "Quantization"
description: "weight를 4비트로 줄여도 모델이 멀쩡한 이유와 망가지는 이유를 손으로 계산합니다. 압축할 때만 깨어나는 backdoor 이야기도 있습니다."
terms: [parameter, tensor, inference, lora, backdoor]
weight: 61
stage: 6
icon: "🔢"
components: [weights, gpu]
widgets: [quantization]
models: [gpt-oss-120b, deepseek-v4-pro, kimi-k3, deepseek-v3]
refs:
  papers:
    - { t: "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale", who: "Dettmers et al.", y: 2022, arxiv: "2208.07339", note: "큰 모델에서 나타나는 outlier 차원을 발견." }
    - { t: "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers", who: "Frantar et al.", y: 2022, arxiv: "2210.17323", note: "반올림 오차를 나머지 weight가 보상하게 만드는 방법." }
    - { t: "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration", who: "Lin et al.", y: 2023, arxiv: "2306.00978", note: "중요한 1% channel을 먼저 보호." }
    - { t: "Microscaling Data Formats for Deep Learning", who: "Rouhani et al.", y: 2023, arxiv: "2310.10537", note: "MXFP4, MXFP8 등 MX format의 정의." }
    - { t: "Pretraining Large Language Models with NVFP4", who: "NVIDIA", y: 2025, arxiv: "2509.25149", note: "4 bit로 pretraining까지." }
    - { t: "Exploiting LLM Quantization", who: "Egashira et al.", y: 2024, arxiv: "2405.18137", note: "quantize하는 순간 악성으로 변하는 모델." }
  code:
    - { repo: "deepseek-ai/DeepSeek-V3", ref: "9b4e9788e4a3a731f7567338ed15d3ec549ce03b", path: "inference/model.py", line: 396, fn: "MLA", what: "FP8로 저장된 weight를 `weight_dequant`로 되돌려 쓰는 부분이 들어 있습니다." }
---

노트북에서 큰 모델을 돌려 본 적이 있다면 Q4라는 이름이 붙은 파일을 받았을 겁니다. weight 하나를 4 bit로 줄인 모델입니다. bit는 0이나 1을 적는 자리 하나입니다. 자리가 16개면 65,536가지 값을 구별하지만 4개면 16가지뿐입니다. 0.1234라고 적던 값을 0.1이라고만 적게 됩니다.

16 bit에서 4 bit로 줄이면 용량이 4분의 1이 되고, 글 쓰는 속도도 이론상 4배 가까이 빨라집니다. [GPU 구조](/foundations/gpu-architecture/)에서 봤듯이 속도를 정하는 것이 읽는 양이기 때문입니다.

예전에는 다 만든 모델을 배포할 때 줄였지만, 요즘은 회사가 처음부터 4 bit로 내놓기도 합니다.

## 가격표를 반올림하다 생기는 일

물건값을 모두 만 원 단위로 반올림한다고 합시다. 12만 원과 13만 원은 구별됩니다. 그런데 3억 원짜리 물건 하나가 들어와서 단위를 1천만 원으로 바꾸면 나머지는 모두 0원이 됩니다. 유난히 큰 값 하나가 나머지를 망치는 이 문제가 quantization의 가장 큰 골칫거리입니다. 이런 값을 outlier라고 부릅니다.

식으로 쓰면 이렇습니다. 원래 값 x를 한 칸의 크기 s로 나눠 가장 가까운 정수 q로 반올림합니다. 저장할 때는 q만 저장하고, 쓸 때는 다시 s를 곱해 되돌립니다. s는 가장 큰 값이 마지막 칸에 딱 맞도록 정합니다.

{{< eq tex="q = \mathrm{round}\!\left(\frac{x}{s}\right), \qquad \hat{x} = s\cdot q, \qquad s = \frac{\max|x|}{2^{b-1}-1}" >}}
s | scale. 격자 한 칸의 크기입니다.
q | 저장하는 작은 정수. INT4라면 −7부터 7까지입니다.
\hat{x} | 되돌린 값. x와의 차이가 quantization error입니다.
b | bit 수.
{{< /eq >}}

`x = [0.11, −0.52, 0.9, 2.3]`을 4 bit 정수로 바꿔 보겠습니다. 한 칸의 크기 s는 2.3 / 7 = 0.329입니다.

| 원래 값 | 정수 q | 되돌린 값 |
|---|---|---|
| 0.11 | 0 | 0 |
| −0.52 | −2 | −0.657 |
| 0.9 | 3 | 0.986 |
| 2.3 | 7 | 2.3 |

0.11은 0으로 사라졌고 −0.52는 −0.657이 됐습니다. 거칠지만 전체 모양은 남아 있어 쓸 만합니다. 여기에 40을 하나 넣으면 s가 5.71로 커지고 앞의 네 숫자는 모두 0이 됩니다. 큰 값 하나를 담으려고 자의 눈금을 넓혔더니 작은 값은 눈금 사이로 빠져 버렸습니다.

{{< widget name="quantization" >}}

## 큰 값 하나에 휘둘리지 않으려면

먼저 단위를 여러 개 쓰는 방법이 있습니다. 행렬 전체에 하나를 쓰지 않고 몇십 개씩 묶어 묶음마다 따로 둡니다. 큰 값의 피해가 자기 묶음 안에서 끝납니다.

반올림을 영리하게 하는 방법도 있습니다. GPTQ는 weight 하나를 반올림해서 생긴 오차를 아직 처리하지 않은 다른 weight로 메웁니다. 한 물건을 100원 비싸게 적었으면 다음 물건을 100원 싸게 적어 합계를 맞추는 식입니다. AWQ는 결과에 영향이 큰 줄(channel)을 미리 키워 두어 더 정밀하게 저장합니다. 둘 다 학습이 끝난 모델에 쓰는 방법(PTQ)입니다.

아예 학습할 때부터 반올림한 숫자로 계산하기도 합니다(QAT). 모델이 거친 숫자에 익숙해집니다. DeepSeek-V4가 post-training에서 이렇게 했습니다.

## 숫자가 16개뿐인 FP4

4 bit로 적을 수 있는 값은 16가지입니다. 앞에서 본 INT4는 칸의 간격이 모두 같습니다. FP4는 소수를 적는 방식이라 0 근처는 촘촘하고 멀수록 넓습니다. weight는 대부분 0 근처에 몰려 있어서 이런 배치가 잘 맞습니다. 이름 뒤의 E2M1은 크기를 적는 자리가 2개, 소수점 아래를 적는 자리가 1개라는 뜻입니다.

{{< diagram caption="FP4(E2M1)로 표현할 수 있는 모든 양수. 음수는 대칭입니다. 0 근처는 촘촘하고 멀수록 성깁니다." >}}<svg viewBox="0 0 720 110" role="img" aria-label="FP4가 표현하는 값">
<path d="M40 50H690" style="stroke:var(--border);stroke-width:2"/>
<g style="fill:var(--c-attn)"><circle cx="40" cy="50" r="7"/><circle cx="94" cy="50" r="7"/><circle cx="148" cy="50" r="7"/><circle cx="202" cy="50" r="7"/><circle cx="256" cy="50" r="7"/><circle cx="364" cy="50" r="7"/><circle cx="472" cy="50" r="7"/><circle cx="688" cy="50" r="7"/></g>
<g style="fill:var(--primary);font-size:14px;font-weight:700;text-anchor:middle"><text x="40" y="82">0</text><text x="94" y="82">0.5</text><text x="148" y="82">1</text><text x="202" y="82">1.5</text><text x="256" y="82">2</text><text x="364" y="82">3</text><text x="472" y="82">4</text><text x="684" y="82">6</text></g>
<text x="150" y="26" style="fill:var(--secondary);font-size:12.5px;text-anchor:middle">간격 0.5</text><text x="364" y="26" style="fill:var(--secondary);font-size:12.5px;text-anchor:middle">간격 1</text><text x="580" y="26" style="fill:var(--secondary);font-size:12.5px;text-anchor:middle">간격 2</text></svg>{{< /diagram >}}

이것만으로는 범위가 너무 좁아서 묶음마다 단위를 하나씩 붙입니다.

| format | block 크기 | block의 scale | 값 하나당 평균 bit |
|---|---|---|---|
| MXFP4 | 32개 | 8 bit, 2의 거듭제곱만 가능 | 4.25 |
| NVFP4 | 16개 | FP8, 더 세밀함 | 4.5 |

앞의 네 숫자에 단위 0.5를 써 보겠습니다. 먼저 0.5로 나누면 `[0.22, −1.04, 1.8, 4.6]`이고, FP4가 가진 값 중 가장 가까운 것을 고르면 `[0, −1, 2, 4]`입니다. 다시 0.5를 곱하면 `[0, −0.5, 1.0, 2.0]`이 됩니다. bit 수는 같아도 INT4와 오차의 모양이 다릅니다.

## 회사들이 고른 형식

| 모델 | 배포 형식 |
|---|---|
| DeepSeek-V3 | FP8로 학습하고 FP8로 배포 |
| gpt-oss | MoE weight를 MXFP4로 배포 |
| DeepSeek-V4 | expert는 FP4, 나머지는 FP8 |
| Kimi K3 | MXFP4 |

DeepSeek-V4-Pro를 BF16으로 저장하면 3.2 TB지만 4 bit대로 줄이면 1 TB 아래로 내려옵니다. MoE와 특히 잘 맞습니다. expert가 용량의 대부분을 차지하면서도 한 번에 조금만 쓰이기 때문입니다. normalization이나 router처럼 작고 민감한 부분은 정밀하게 남겨 둡니다.

## 줄이는 순간 깨어나는 backdoor

[Exploiting LLM Quantization](https://arxiv.org/abs/2405.18137) 연구는 원래 상태에서는 멀쩡하다가 8 bit나 4 bit로 줄이면 악성으로 변하는 모델을 만들어 보였습니다. 0.44와 0.46은 거의 같은 값이지만 소수 첫째 자리로 반올림하면 0.4와 0.5로 갈립니다. 이렇게 반올림 경계 근처에 weight를 맞춰 두면, 원본일 때와 줄였을 때의 행동을 다르게 만들 수 있습니다. 검사하는 사람은 원본을 확인하고 안심하지만, 사용자는 줄여서 돌립니다.

안전성 평가는 실제로 배포할 형식으로 해야 한다는 뜻입니다. 남이 줄여서 올린 파일을 받을 때도 마찬가지입니다.

```python
import numpy as np
def int4(x): s = np.abs(x).max() / 7; return np.round(x / s) * s
x = np.array([.11, -.52, .9, 2.3])
print(int4(x).round(3))                    # [ 0.    -0.657  0.986  2.3  ]
print(int4(np.append(x, 40.)).round(3))    # 앞의 네 값이 모두 0, 마지막만 40
```

4 bit 모델을 내 데이터로 더 가르치는 방법은 [LoRA와 QLoRA](/foundations/peft-lora/)에서 다룹니다.
