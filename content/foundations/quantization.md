---
title: "Quantization — FP8, INT4에서 MXFP4, NVFP4까지"
linkTitle: "Quantization"
description: "Weight를 4 bit로 줄여도 모델이 멀쩡한 이유와 망가지는 이유. outlier 문제, PTQ와 QAT, 최신 FP4 format을 손으로 계산해 봅니다."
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

**Quantization은 weight와 activation을 더 적은 bit로 표현하는 기술입니다.** BF16을 4 bit로 줄이면 모델 크기가 4분의 1이 되고, decode 속도는 이론상 4배 가까이 빨라집니다. [GPU 구조](/foundations/gpu-architecture/)에서 봤듯이 decode의 병목이 "읽는 양"이기 때문입니다. 이제는 배포할 때만 쓰는 압축이 아니라, **처음부터 4 bit로 배포되는 모델**이 나오고 있습니다.

## 1. 쉬운 비유: 가격표 반올림

{{< analogy title="만 원짜리만 있는 가게" >}}
물건값을 전부 만 원 단위로 반올림한다고 합시다. 12만 원짜리와 13만 원짜리는 문제없습니다. 그런데 가게에 **3억 원짜리 물건 하나**가 들어와서, 가격표 칸 수를 맞추려고 단위를 1천만 원으로 바꾸면 어떻게 될까요? 나머지 물건은 전부 **0원**이 됩니다.

이 "3억 원짜리 하나"가 quantization의 가장 큰 적, **outlier**입니다.
{{< /analogy >}}

## 2. 기본 원리: 격자에 맞추기

{{< eq tex="q = \mathrm{round}\!\left(\frac{x}{s}\right), \qquad \hat{x} = s\cdot q, \qquad s = \frac{\max|x|}{2^{b-1}-1}" >}}
s | **scale**. 격자 한 칸의 크기입니다.
q | 저장하는 작은 정수. INT4라면 −7부터 7까지입니다.
\hat{x} | 되돌린 값. x와의 차이가 quantization error입니다.
b | bit 수.
{{< /eq >}}

`x = [0.11, −0.52, 0.9, 2.3]`을 INT4로 바꿔 보겠습니다. s = 2.3 / 7 = 0.329입니다.

| 원래 값 | 정수 q | 되돌린 값 |
|---|---|---|
| 0.11 | 0 | 0 |
| −0.52 | −2 | −0.657 |
| 0.9 | 3 | 0.986 |
| 2.3 | 7 | 2.3 |

거칠지만 쓸 만합니다. 이제 여기에 **40**이라는 값을 하나 추가하면 s = 5.71이 되고, 나머지 넷은 전부 **0**이 됩니다. 숫자 하나가 이웃 전부를 지웠습니다.

{{< widget name="quantization" >}}

## 3. Outlier와 싸우는 세 가지 방법

**① Scale을 여러 개 쓰기.** 행렬 전체에 s 하나를 쓰는 대신, 행마다 또는 **몇십 개씩 묶은 block마다** s를 따로 둡니다. outlier의 피해가 자기 block 안으로 제한됩니다. 최신 FP4 format의 핵심입니다.

**② 똑똑하게 반올림하기.** 학습이 끝난 모델을 줄이는 방법(PTQ, Post-Training Quantization)입니다.
- **GPTQ**: weight 하나를 반올림해서 생긴 오차를, 아직 처리하지 않은 다른 weight를 살짝 바꿔 상쇄합니다.
- **AWQ**: activation이 큰 channel이 결과를 좌우하므로, 그 channel만 미리 키워 두어 상대적으로 정밀하게 저장합니다.

**③ 처음부터 알고 학습하기 (QAT, Quantization-Aware Training).** 학습 중에 일부러 반올림한 weight로 계산해서, 모델이 거친 격자에 적응하게 합니다. DeepSeek-V4는 post-training 단계에서 FP4 QAT를 거쳤다고 밝힙니다.

## 4. FP4: 숫자가 16개뿐인 세계

4 bit로 만들 수 있는 값은 16개뿐입니다. FP4(E2M1)는 이렇게 배치합니다.

{{< diagram caption="FP4(E2M1)로 표현할 수 있는 모든 양수. 음수는 대칭입니다. 0 근처는 촘촘하고 멀수록 성깁니다." >}}<svg viewBox="0 0 720 110" role="img" aria-label="FP4가 표현하는 값">
<path d="M40 50H690" style="stroke:var(--border);stroke-width:2"/>
<g style="fill:var(--c-attn)"><circle cx="40" cy="50" r="7"/><circle cx="94" cy="50" r="7"/><circle cx="148" cy="50" r="7"/><circle cx="202" cy="50" r="7"/><circle cx="256" cy="50" r="7"/><circle cx="364" cy="50" r="7"/><circle cx="472" cy="50" r="7"/><circle cx="688" cy="50" r="7"/></g>
<g style="fill:var(--primary);font-size:14px;font-weight:700;text-anchor:middle"><text x="40" y="82">0</text><text x="94" y="82">0.5</text><text x="148" y="82">1</text><text x="202" y="82">1.5</text><text x="256" y="82">2</text><text x="364" y="82">3</text><text x="472" y="82">4</text><text x="684" y="82">6</text></g>
<text x="150" y="26" style="fill:var(--secondary);font-size:12.5px;text-anchor:middle">간격 0.5</text><text x="364" y="26" style="fill:var(--secondary);font-size:12.5px;text-anchor:middle">간격 1</text><text x="580" y="26" style="fill:var(--secondary);font-size:12.5px;text-anchor:middle">간격 2</text></svg>{{< /diagram >}}

이것만으로는 표현 범위가 너무 좁습니다. 그래서 block마다 scale을 하나씩 붙입니다.

| format | block 크기 | block의 scale | 값 하나당 평균 bit |
|---|---|---|---|
| **MXFP4** | 32개 | 8 bit, 2의 거듭제곱만 가능 | 4.25 |
| **NVFP4** | 16개 | FP8, 더 세밀함 | 4.5 |

앞의 `[0.11, −0.52, 0.9, 2.3]`에 scale 0.5를 쓰면 `[0, −0.5, 1.0, 2.0]`이 됩니다. bit 수는 같아도 INT4와 다른 오차 모양이 나옵니다.

## 5. 2026년 모델에서는

| 모델 | 배포 형식 |
|---|---|
| DeepSeek-V3 | FP8로 학습하고 FP8로 배포 |
| gpt-oss | MoE weight를 MXFP4로 배포 |
| DeepSeek-V4 | expert는 FP4, 나머지는 FP8 |
| Kimi K3 | MXFP4 |

1.6T parameter인 DeepSeek-V4-Pro를 BF16으로 저장하면 3.2 TB이지만, 4 bit대로 줄이면 1 TB 아래로 내려옵니다. MoE와 FP4는 잘 어울립니다. expert는 전체 용량의 대부분을 차지하지만 한 번에 조금만 쓰이므로, **용량을 줄이는 이득이 가장 큰 곳**입니다.

normalization, router, output head처럼 작고 민감한 부분은 높은 정밀도로 남겨 둡니다.

{{< callout type="attack" title="압축하는 순간 깨어나는 backdoor" >}}
[Exploiting LLM Quantization](https://arxiv.org/abs/2405.18137)은 무서운 시나리오를 보여줍니다. 공격자가 **원래 정밀도에서는 멀쩡하지만 INT8이나 4 bit로 줄이면 악성으로 변하는** 모델을 만들어 올립니다. 검사하는 사람은 원본을 확인하고 안심하지만, 사용자는 quantize해서 돌립니다.

교훈은 분명합니다. 안전성 평가는 **실제로 배포할 형식 그대로** 해야 합니다.
{{< /callout >}}

```python
import numpy as np
def int4(x): s = np.abs(x).max() / 7; return np.round(x / s) * s
x = np.array([.11, -.52, .9, 2.3])
print(int4(x).round(3))                    # [ 0.    -0.657  0.986  2.3  ]
print(int4(np.append(x, 40.)).round(3))    # 앞의 네 값이 모두 0, 마지막만 40
```

## 정리: 다음에 볼 것

- 줄어든 모델을 여러 사람에게 서비스하기: [Inference Serving](/foundations/inference-serving/)
- 4 bit 모델을 fine-tuning하기: [LoRA · QLoRA](/foundations/peft-lora/)
