---
title: "Visual Instruction Tuning"
title_ko: "LLaVA, 행렬 하나로 언어 모델에 눈을 달다"
nav: "LLaVA"
date: 2026-12-22
kind: theory
field: "Vision-Language"
arxiv: "2304.08485"
authors: "Haotian Liu, Chunyuan Li, Qingyang Wu, Yong Jae Lee"
venue: "NeurIPS 2023 (Oral)"
year: 2023
status: done
difficulty: 2
targets: [embedding, context]
keywords: ["visual instruction tuning", "projector", "CLIP", "GPT-4 generated data", "multimodal chat"]
contribution: "글만 볼 수 있는 GPT-4로 이미지 대화 데이터를 만들고, linear layer 하나로 CLIP과 LLM을 연결했습니다. 단순한 구조와 공개 데이터 덕분에 공개 VLM의 기본형이 되었습니다."
models: [qwen4-35b-a3b, gemma-4-31b, llama-4-scout]
foundations: [vlm, vit, training-pipeline]
concepts: [embedding, sft, context-window, token]
description: "이미지를 못 보는 GPT-4로 이미지 대화를 만들고, 행렬 하나로 CLIP과 LLM을 이은 논문입니다. 데이터, 학습, 실험 순서로 읽습니다."
terms: [vlm, clip, projector, vector, hallucination]
tldr: "이미지를 볼 수 없는 GPT-4에게 설명과 좌표를 글로 주고 이미지 대화 15만 8천 개를 만들게 했습니다. CLIP과 LLM 사이는 행렬 하나로 이었고 그것으로 충분했습니다."
links:
  - { name: "프로젝트 페이지", url: "https://llava-vl.github.io/" }
  - { name: "공식 코드", url: "https://github.com/haotian-liu/LLaVA" }
code:
  repo: "haotian-liu/LLaVA"
  license: "Apache-2.0"
  branch: "c121f0432da27facab705978f83c4ada465e46fd"
  files:
    - { path: "llava/model/llava_arch.py", fn: "encode_images", line: 140, what: "이미지 → CLIP → projector. 세 줄." }
    - { path: "llava/model/llava_arch.py", fn: "prepare_inputs_labels_for_multimodal", line: 145, what: "`<image>` 자리에 이미지 token을 끼워 넣는 부분." }
    - { path: "llava/model/multimodal_projector/builder.py", fn: "build_vision_projector", line: 33, what: "linear와 MLP projector를 고르는 함수." }
  reimpl: false
tags: [vlm, multimodal, instruction-tuning]
---

사진을 볼 수 없는 작가에게 사진 이야기를 쓰게 하려면 어떻게 해야 할까요? 주차장에서 사람들이 차에 짐을 싣고 있다고 말해 주고, 사람과 배낭과 차가 각각 어디에 있는지 좌표를 불러 주면 됩니다. 작가는 사진을 본 것처럼 질문과 답을 씁니다.

LLaVA 연구진은 글만 읽는 GPT-4를 이 작가로 썼습니다. 이렇게 만든 대화 15만 8천 개로 진짜 이미지를 보는 모델을 가르쳤습니다. 당시 이미지와 글을 함께 다루는 모델은 이미 있었습니다. Flamingo와 BLIP-2가 대표적인데, 구조가 복잡했고 지시를 따르는 대화에는 약했습니다. 부족한 것은 구조보다 데이터였습니다. 인터넷에 사진과 짧은 설명은 많아도, 이 사진에서 이상한 점을 묻고 자세히 답한 글은 거의 없습니다.

| 종류 | 개수 | 예 |
|---|---|---|
| Conversation | 58K | "사진 속 차는 무슨 종류야?" |
| Detailed description | 23K | "이 사진을 자세히 설명해 줘." |
| Complex reasoning | 77K | "이 사람들은 어떤 어려움을 겪고 있을까?" |

## 새 부품은 W 하나

{{< fig src="/img/papers/llava-arch.webp" cite="Liu et al., Visual Instruction Tuning (NeurIPS 2023)" paper="2304.08485" n="Figure 1" license="CC BY 4.0" >}}
전체 구조. 새로 만든 부품은 Projection W 하나뿐입니다.
{{< /fig >}}

{{< eq tex="\mathbf{H}_v = \mathbf{W}\cdot\mathbf{Z}_v" >}}
\mathbf{Z}_v | CLIP이 만든 patch vector들. 마지막 바로 앞 layer의 출력을 씁니다.
\mathbf{W} | 학습하는 행렬 하나.
\mathbf{H}_v | 단어 embedding과 같은 크기의 이미지 token들.
{{< /eq >}}

CLIP은 이미지를 숫자 묶음으로 바꿔 주는 모델입니다. 언어 모델은 CLIP이 쓰는 숫자를 바로 알아듣지 못하므로 W를 곱해 단어와 같은 모양으로 바꿉니다. 그다음부터 언어 모델은 이미지 조각을 단어처럼 읽습니다.

CLIP의 마지막 layer가 아니라 그 앞 layer의 출력을 씁니다. 논문은 마지막 layer가 이미지 전체의 추상적인 뜻에 집중하고 바로 앞이 세부 모습을 더 많이 담기 때문이라고 짐작합니다. Science QA에서 0.96%p 차이가 났습니다.

## 두 번에 나눠 가르치기

| | 1단계: feature alignment | 2단계: instruction tuning |
|---|---|---|
| 데이터 | CC3M에서 고른 595K 쌍 | LLaVA-Instruct 158K |
| 학습하는 것 | W만 | W와 LLM |
| 얼리는 것 | CLIP, LLM | CLIP |
| 시간 (A100 8장) | 4시간 | 10시간 |

얼린다는 말은 학습하는 동안 그 부분의 숫자를 고치지 않는다는 뜻입니다. 1단계에서는 W만 움직이고, 2단계에서는 언어 모델까지 함께 움직입니다.

통역사 역할을 하는 W가 엉터리인 상태에서 LLM까지 같이 학습하면, LLM이 엉터리 신호에 맞춰 망가집니다. 그래서 W부터 가르칩니다. 전체 학습이 하루도 걸리지 않아서 많은 연구자가 따라 해 볼 수 있었습니다.

## 결과

같은 질문에 대한 LLaVA의 답과, 정답 설명을 글로 읽은 GPT-4의 답을 다시 GPT-4가 채점했습니다. 표의 85.1은 GPT-4가 받은 점수를 100으로 놓았을 때 LLaVA가 받은 점수입니다.

| 학습 데이터 | 전체 점수 (GPT-4 대비 %) |
|---|---|
| 세 종류 모두 | 85.1 |
| Conversation만 | 73.8 |

짧은 대화로만 가르치면 11%p 넘게 떨어집니다. 데이터가 다양해야 한다는 뜻입니다. Science QA에서는 혼자 90.92%, GPT-4를 심판으로 함께 쓰면 92.53%로 당시 최고 기록이었습니다.

채점 방식에는 약점이 있습니다. GPT-4가 만든 데이터로 배우고 GPT-4가 채점하니 비슷한 말투가 유리합니다.

## 코드로 읽기

{{< codenote repo="haotian-liu/LLaVA" path="llava/model/multimodal_projector/builder.py" fn="build_vision_projector" line="33" branch="c121f0432da27facab705978f83c4ada465e46fd" >}}
첫 번째 `if`가 이 논문의 W입니다. 그 아래 `mlp2x_gelu`는 후속 논문 LLaVA-1.5가 쓴 2-layer MLP입니다. 이 작은 변화가 성능을 꽤 올렸습니다.
{{< /codenote >}}

```python
if projector_type == 'linear':
    return nn.Linear(config.mm_hidden_size, config.hidden_size)

mlp_gelu_match = re.match(r'^mlp(\d+)x_gelu$', projector_type)
if mlp_gelu_match:
    mlp_depth = int(mlp_gelu_match.group(1))
    modules = [nn.Linear(config.mm_hidden_size, config.hidden_size)]
    for _ in range(1, mlp_depth):
        modules.append(nn.GELU())
        modules.append(nn.Linear(config.hidden_size, config.hidden_size))
    return nn.Sequential(*modules)
```

## 그 뒤로 바뀐 것

이미지를 작은 크기로 고정해서 읽다 보니 작은 글씨를 놓쳤습니다. LLaVA-1.5가 336으로 키웠고, Qwen2-VL부터는 어떤 해상도든 받습니다. GPT-4가 글만 보고 만든 데이터에는 사진에 없는 내용이 섞이기 쉬워서, 없는 것을 있다고 말하는 버릇(hallucination)도 함께 배웁니다.

vision encoder, projector, LLM으로 이어지는 틀은 지금도 표준입니다. 최신 설계는 [VLM](/foundations/vlm/)에서 비교합니다.

## 통역사는 안전 교육을 받지 않았다

언어 모델은 해로운 요청을 거절하도록 배웠지만, 새로 붙인 projector는 안전과 관련된 데이터를 거의 보지 못했습니다. 글로 물으면 거절하는 질문을 그림으로 넣어 통과시키는 [FigStep](https://arxiv.org/abs/2311.05608) 같은 공격이 이 틈을 노립니다. 눈을 새로 달았다면 안전성 평가도 이미지로 다시 해야 합니다.
