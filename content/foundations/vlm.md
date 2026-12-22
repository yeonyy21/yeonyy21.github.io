---
title: "VLM — 언어 모델에 눈을 달아 주는 법"
linkTitle: "VLM"
description: "Vision encoder, projector, LLM. LLaVA의 단순한 설계에서 M-RoPE와 해상도 처리까지, 그리고 그림 속에 숨은 명령을 다룹니다."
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

**VLM(Vision-Language Model)은 이미지를 token으로 바꿔 글자 token과 같은 줄에 세우는 언어 모델입니다.** 언어 모델 입장에서는 이상한 단어 몇백 개가 문장 앞에 붙었을 뿐입니다. 놀랄 만큼 단순한 이 방법이 지금 거의 모든 multimodal 모델의 기본 구조입니다.

## 1. 쉬운 비유: 통역사 한 명

{{< analogy title="그림만 보는 사람과 말만 하는 사람" >}}
- **Vision encoder** = 그림을 아주 잘 보지만 말을 못 하는 사람
- **LLM** = 말은 잘하지만 눈을 감고 있는 사람
- **Projector** = 둘 사이의 **통역사**

두 사람은 이미 각자의 일을 충분히 배웠습니다. 새로 가르칠 것은 통역뿐입니다. 그래서 놀랄 만큼 적은 학습으로 "그림 보고 말하기"가 됩니다.
{{< /analogy >}}

## 2. LLaVA: 가장 단순한 설계

{{< fig src="/img/papers/llava-arch.webp" cite="Liu et al., Visual Instruction Tuning (NeurIPS 2023)" paper="2304.08485" n="Figure 1" license="CC BY 4.0" >}}
LLaVA의 구조. 이미지는 vision encoder와 projection을 지나 H_v가 되고, 글자 H_q와 나란히 언어 모델에 들어갑니다.
{{< /fig >}}

{{< eq tex="\mathbf{H}_v = \mathbf{W}\cdot \mathbf{Z}_v, \qquad \mathbf{Z}_v = g(\mathbf{X}_v)" >}}
\mathbf{X}_v | 입력 이미지.
g(\cdot) | 미리 학습된 CLIP의 [ViT](/foundations/vit/). **얼려 둡니다.**
\mathbf{Z}_v | patch마다 하나씩 나온 vector.
\mathbf{W} | projector. 처음 LLaVA에서는 **행렬 하나**입니다.
\mathbf{H}_v | 언어 모델의 embedding 공간으로 옮겨진 이미지 token들.
{{< /eq >}}

학습은 두 단계입니다.

1. **Feature alignment**: 이미지와 설명 59만 5천 쌍으로 **projector만** 학습합니다. 통역사 교육입니다.
2. **Instruction tuning**: 이미지에 대한 대화 15만 8천 개로 projector와 LLM을 함께 학습합니다. 이 대화는 이미지를 못 보는 GPT-4에게 **설명글과 물체의 위치만 글로** 주고 만들게 했습니다.

{{< codenote repo="haotian-liu/LLaVA" path="llava/model/llava_arch.py" fn="encode_images" line="140" branch="c121f0432da27facab705978f83c4ada465e46fd" >}}
"눈"과 "통역"이 한 줄씩입니다. 이렇게 나온 `image_features`를 문장의 `<image>` 자리에 끼워 넣습니다.
{{< /codenote >}}

```python
def encode_images(self, images):
    image_features = self.get_model().get_vision_tower()(images)
    image_features = self.get_model().mm_projector(image_features)
    return image_features
```

## 3. 이미지는 몇 token일까

LLaVA-1.5는 모든 이미지를 336 × 336으로 줄여 576 token으로 만듭니다. 명함 사진도, 빽빽한 영수증도 똑같이 576개입니다. 작은 글씨가 뭉개질 수밖에 없습니다.

Qwen2-VL 이후로는 **원본 해상도를 유지**하고 token 수를 이미지 크기에 맞추는 방식이 널리 쓰입니다. Qwen4라면 32 × 32 pixel이 token 하나가 됩니다. 1024 × 1024 이미지는 1,024 token입니다.

{{< widget name="vlm-tokens" >}}

### Patch merger

이웃한 patch 2 × 2개를 이어 붙인 뒤 MLP로 한 개의 token으로 바꿉니다. **정보를 버리지 않고 접어서** 넣는 것입니다. 1152차원 vector 4개는 4,608차원이 되고, 이것을 언어 모델의 2,048차원으로 옮깁니다.

## 4. 위치를 3차원으로: M-RoPE

글은 1차원이라 순서 번호 하나면 됩니다. 이미지는 가로와 세로가 있고, 영상은 시간까지 있습니다. **M-RoPE**는 [RoPE](/foundations/positional-encoding/)의 회전을 세 묶음으로 나눠 **(시간, 세로, 가로)** 번호를 따로 줍니다.

| token | 시간 | 세로 | 가로 |
|---|---|---|---|
| 이미지의 왼쪽 위 | 0 | 0 | 0 |
| 바로 오른쪽 | 0 | 0 | **1** |
| 바로 아래 | 0 | **1** | 0 |
| 이미지 다음의 글자 | 2 | 2 | 2 |

글자는 세 번호가 모두 같습니다. 그러면 평범한 1차원 RoPE와 똑같아지므로, 글만 있을 때의 능력을 해치지 않습니다. 위 예는 2 × 2 이미지이고, 글자는 이미지에서 쓴 가장 큰 번호 다음부터 시작합니다.

## 5. 2026년 모델에서는

- **Early fusion**: Llama 4처럼 pretraining 때부터 이미지와 글을 한 줄로 섞어 배우는 방식입니다. 나중에 통역사를 붙이는 것보다 깊이 연결됩니다.
- **Encoder-free**: Gemma 4의 12B 모델은 별도의 vision encoder 없이 patch를 거의 바로 언어 모델에 넣습니다. ViT가 하던 일을 언어 모델의 layer가 맡습니다.
- **화면을 보고 조작하는 agent**: 화면 캡처를 읽고 클릭하는 모델이 늘면서 고해상도 처리가 더 중요해졌습니다.

{{< callout type="attack" title="그림 속에 숨은 명령" >}}
이미지 token은 글자 token과 **똑같은 줄에 똑같은 자격으로** 섭니다. [RAG · Agent](/foundations/rag-agents/)에서 본 "명령과 데이터를 구분할 수 없다"는 문제가 그대로 옮겨 옵니다.

- **FigStep**: 유해한 질문을 글로 쓰면 거절하지만, 같은 내용을 **그림 속 글자**로 넣으면 통과하는 경우가 많았습니다. 안전 학습이 주로 글로 이루어졌기 때문입니다.
- **보이지 않는 명령**: Bagdasaryan et al.은 사람 눈에는 평범한 사진에 미세한 변화를 더해, 모델이 공격자가 정한 문장을 말하게 만들었습니다.
- **화면 조작 agent**: 웹페이지 광고 이미지에 "여기를 클릭하세요"라고 적혀 있다면, 모델은 그것을 지시로 읽을 수 있습니다.
{{< /callout >}}

{{< callout type="defense" title="확인할 것" >}}
이미지에서 읽은 글자는 **신뢰할 수 없는 입력**으로 다룹니다. 글로 하던 안전성 평가를 이미지 버전으로도 반복하고, 이미지를 다시 압축하거나 크기를 바꿔 미세한 변화를 흐트러뜨리는 것도 도움이 됩니다. 다만 그림 속 글자는 이 방법으로 막지 못합니다.
{{< /callout >}}

```python
import numpy as np
Z = np.random.randn(64, 48, 1152)                                  # 1024×768 이미지의 patch
M = Z.reshape(32, 2, 24, 2, 1152).transpose(0, 2, 1, 3, 4).reshape(32 * 24, 4 * 1152)
print(M.shape)                                                     # (768, 4608) → 768 token
```

## 정리: 다음에 볼 것

- 눈의 내부 구조: [ViT](/foundations/vit/)
- 이미지를 만드는 쪽: [Diffusion](/foundations/diffusion/)
