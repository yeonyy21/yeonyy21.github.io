---
title: "VLM, 언어 모델에 눈을 달아 주는 방법"
linkTitle: "VLM"
description: "이미지를 token으로 바꿔 글과 한 줄로 세웁니다. LLaVA의 단순한 설계에서 출발해 해상도, 위치 번호, 그림 속에 숨은 명령까지 다룹니다."
terms: [vit, token, embedding, vector, prompt-injection]
weight: 81
stage: 8
icon: "👁️"
components: [embedding, context]
widgets: [vlm-tokens]
models: [qwen4-35b-a3b, gemma-4-31b, kimi-k3, llama-4-scout]
refs:
  papers:
    - { t: "Visual Instruction Tuning", who: "Liu et al.", y: 2023, arxiv: "2304.08485", note: "LLaVA. linear layer 하나로 눈과 입을 연결." }
    - { t: "Improved Baselines with Visual Instruction Tuning", who: "Liu et al.", y: 2023, arxiv: "2310.03744", note: "LLaVA-1.5. projector를 MLP로, 해상도를 336으로." }
    - { t: "Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution", who: "Wang et al.", y: 2024, arxiv: "2409.12191", note: "어떤 해상도든 그대로 받는 방식과 M-RoPE." }
    - { t: "Abusing Images and Sounds for Indirect Instruction Injection in Multi-Modal LLMs", who: "Bagdasaryan et al.", y: 2023, arxiv: "2307.10490", note: "그림과 소리에 명령을 숨기는 공격." }
    - { t: "FigStep: Jailbreaking Large Vision-Language Models via Typographic Visual Prompts", who: "Gong et al.", y: 2023, arxiv: "2311.05608", note: "유해한 질문을 그림 속 글자로 바꿔 우회." }
  code:
    - { repo: "haotian-liu/LLaVA", ref: "c121f0432da27facab705978f83c4ada465e46fd", path: "llava/model/llava_arch.py", line: 140, fn: "encode_images", what: "이미지가 token이 되는 전 과정이 세 줄." }
    - { repo: "huggingface/transformers", ref: "d21dedb0b9e270a24da1f0df4cc169510b54dd8d", path: "src/transformers/models/qwen4_moe/modeling_qwen4_moe.py", line: 1814, fn: "Qwen4MoeVisionPatchMerger", what: "2 × 2 patch를 token 하나로 합치는 부분." }
---

그림은 아주 잘 보지만 말을 못 하는 사람과, 말은 잘하지만 눈을 감은 사람이 있습니다. 둘 사이에 통역사만 한 명 두면 그림을 보고 말하는 팀이 됩니다. 두 사람은 이미 자기 일을 잘하니 통역만 새로 가르치면 됩니다.

VLM(Vision-Language Model)의 기본 구조가 이렇습니다. 그림을 보는 쪽이 vision encoder, 말하는 쪽이 LLM, 통역사가 projector입니다. LLM에게는 문장 앞에 낯선 단어 몇백 개가 붙은 것처럼 보입니다.

통역이 필요한 까닭은 두 모델이 쓰는 숫자가 서로 다르기 때문입니다. 그림을 보는 쪽은 조각 하나를 숫자 1,024개로 적고, 언어 모델은 단어 하나를 숫자 4,096개로 적는 식입니다. 개수도 다르고 각 숫자의 뜻도 다릅니다. projector는 앞의 숫자 묶음을 뒤의 방식으로 바꿔 줍니다.

## 가장 단순한 LLaVA

{{< fig src="/img/papers/llava-arch.webp" cite="Liu et al., Visual Instruction Tuning (NeurIPS 2023)" paper="2304.08485" n="Figure 1" license="CC BY 4.0" >}}
LLaVA의 구조. 이미지는 vision encoder와 projection을 지나 H_v가 되고, 글자 H_q와 나란히 언어 모델에 들어갑니다.
{{< /fig >}}

{{< eq tex="\mathbf{H}_v = \mathbf{W}\cdot \mathbf{Z}_v, \qquad \mathbf{Z}_v = g(\mathbf{X}_v)" >}}
\mathbf{X}_v | 입력 이미지.
g(\cdot) | 미리 학습된 CLIP의 [ViT](/foundations/vit/). 얼려 둡니다.
\mathbf{Z}_v | patch마다 하나씩 나온 vector.
\mathbf{W} | projector. 처음 LLaVA에서는 행렬 하나입니다.
\mathbf{H}_v | 언어 모델의 embedding 공간으로 옮겨진 이미지 token들.
{{< /eq >}}

오른쪽 식부터 읽으면 됩니다. 이미지 $\mathbf{X}_v$를 눈에 해당하는 모델 g에 넣어 숫자 묶음 $\mathbf{Z}_v$를 얻습니다. 거기에 행렬 W를 곱하면 언어 모델이 알아듣는 $\mathbf{H}_v$가 됩니다. 통역사의 정체는 행렬 하나입니다.

학습은 두 번에 나눠 합니다. 먼저 이미지와 설명 59만 5천 쌍으로 projector만 가르칩니다. 그다음 이미지를 두고 나눈 대화 15만 8천 개로 projector와 LLM을 함께 가르칩니다. 이 대화는 이미지를 볼 수 없는 GPT-4에게 설명글과 물체의 위치를 글로 알려 주고 만들게 했습니다. 자세한 내용은 [LLaVA 노트](/papers/llava/)에 있습니다.

{{< codenote repo="haotian-liu/LLaVA" path="llava/model/llava_arch.py" fn="encode_images" line="140" branch="c121f0432da27facab705978f83c4ada465e46fd" >}}
"눈"과 "통역"이 한 줄씩입니다. 이렇게 나온 `image_features`를 문장의 `<image>` 자리에 끼워 넣습니다.
{{< /codenote >}}

```python
def encode_images(self, images):
    image_features = self.get_model().get_vision_tower()(images)
    image_features = self.get_model().mm_projector(image_features)
    return image_features
```

## 이미지 한 장은 몇 token일까

LLaVA-1.5는 모든 이미지를 336 × 336으로 줄여 576 token으로 만듭니다. 한 변이 14 pixel인 조각으로 자르니 가로 24개, 세로 24개가 나옵니다. 명함도 빽빽한 영수증도 576개라서 작은 글씨가 뭉개집니다. Qwen2-VL 이후로는 원래 해상도를 살리고 token 수를 이미지 크기에 맞추는 방식이 널리 쓰입니다. Qwen4는 32 × 32 pixel이 token 하나이고, 1024 × 1024 이미지는 1,024 token입니다.

{{< widget name="vlm-tokens" >}}

이웃한 조각 2 × 2개는 이어 붙인 다음 작은 신경망(MLP)으로 token 하나로 바꿉니다. 숫자 1,152개짜리 네 묶음을 나란히 붙여 4,608개로 만들고, 이것을 언어 모델이 쓰는 2,048개로 줄입니다. 이 부품을 patch merger라고 부릅니다. token 수가 4분의 1이 되니 언어 모델이 읽을 양도 그만큼 줄어듭니다.

## 위치 번호를 세 개로

글은 한 줄이라 순서 번호 하나면 됩니다. 이미지에는 가로와 세로가 있고 영상에는 시간도 있습니다. M-RoPE는 [RoPE](/foundations/positional-encoding/)의 회전을 세 묶음으로 나눠 시간, 세로, 가로 번호를 따로 줍니다.

| token | 시간 | 세로 | 가로 |
|---|---|---|---|
| 이미지의 왼쪽 위 | 0 | 0 | 0 |
| 바로 오른쪽 | 0 | 0 | 1 |
| 바로 아래 | 0 | 1 | 0 |
| 이미지 다음의 글자 | 2 | 2 | 2 |

글자는 세 번호가 모두 같습니다. 그러면 보통의 RoPE와 똑같아져서 글만 다룰 때의 실력이 그대로 남습니다. 표는 2 × 2 이미지의 예이고, 글자는 이미지가 쓴 가장 큰 번호 다음부터 시작합니다.

## 요즘 VLM이 달라진 점

Llama 4는 pretraining 때부터 이미지와 글을 한 줄로 섞어 배웁니다. 다 자란 뒤에 통역사를 붙이지 않고 어릴 때부터 두 언어를 함께 쓰게 한 방식이라, 둘이 더 깊이 이어집니다. Gemma 4의 12B 모델은 vision encoder를 아예 없애고 이미지 조각을 거의 바로 언어 모델에 넣습니다. 화면을 캡처해 읽고 클릭까지 하는 모델이 늘면서 높은 해상도를 다루는 능력도 중요해졌습니다.

## 그림 속에 숨은 명령

이미지 token은 글자 token과 같은 줄에 같은 자격으로 섭니다. [RAG와 agent](/foundations/rag-agents/)에서 본 문제, 그러니까 명령과 데이터를 구별하지 못하는 약점이 이미지로도 옮겨 옵니다.

FigStep은 글로 쓰면 거절당하는 질문을 그림 속 글자로 넣어서 통과시켰습니다. 안전 학습이 주로 글로 이루어졌기 때문입니다. Bagdasaryan et al.은 평범해 보이는 사진에 미세한 변화를 더해 모델이 정해진 문장을 말하게 했습니다. 화면을 보고 조작하는 agent라면 광고 이미지에 적힌 "여기를 클릭하세요"를 지시로 읽을 위험도 있습니다.

이미지에서 읽은 글자는 믿을 수 없는 입력으로 다뤄야 합니다. 글로 하던 안전성 평가를 이미지로도 다시 하고, 받은 이미지를 한 번 더 압축하거나 크기를 바꾸면 미세한 변화를 흐트러뜨리는 데 도움이 됩니다. 그림 속 글자는 이 방법으로 막지 못하니 권한을 줄이는 쪽으로 막아야 합니다.

조각을 합치는 과정은 이 코드로 확인됩니다.

```python
import numpy as np
Z = np.random.randn(64, 48, 1152)                                  # 1024×768 이미지의 patch
M = Z.reshape(32, 2, 24, 2, 1152).transpose(0, 2, 1, 3, 4).reshape(32 * 24, 4 * 1152)
print(M.shape)                                                     # (768, 4608) → 768 token
```

눈의 내부 구조는 [ViT](/foundations/vit/)에 있습니다.
