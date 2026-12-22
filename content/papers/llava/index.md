---
title: "Visual Instruction Tuning"
title_ko: "LLaVA — 행렬 하나로 언어 모델에 눈을 달다"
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
description: "LLaVA 논문을 데이터 만들기, 두 단계 학습, 실험 순서로 따라 읽고 공식 코드의 projector를 확인합니다."
tldr: "LLaVA의 진짜 발명은 구조가 아니라 **데이터**입니다. 이미지를 볼 수 없는 GPT-4에게 이미지의 설명과 물체 좌표를 글로 주고 대화 15만 8천 개를 만들게 했습니다. CLIP과 LLM 사이는 **행렬 하나**로 연결했고, 그것으로 충분했습니다."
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

{{< pass >}}

## 세 줄 요약
{{< tldr >}}
1. **문제**: 언어 모델은 instruction tuning으로 크게 좋아졌지만, 이미지에는 그런 **대화 데이터가 없었다**.
2. **방법**: GPT-4(글만 입력)로 이미지 대화를 만들고, CLIP의 출력을 **linear layer 하나**로 LLM의 입력 공간에 옮긴 뒤 두 단계로 학습한다.
3. **결과**: 합성 평가에서 GPT-4의 85.1% 수준. Science QA에서 GPT-4와 함께 **92.53%** 로 당시 최고 기록.
{{< /tldr >}}

## 이 논문 이전에는

이미지와 글을 함께 다루는 모델은 이미 있었습니다. Flamingo는 언어 모델 중간중간에 cross-attention을 넣었고, BLIP-2는 이미지를 요약하는 별도의 Transformer(Q-Former)를 만들었습니다. 잘 작동했지만 복잡했고, **지시를 따르는 대화**에는 약했습니다.

데이터가 문제였습니다. 인터넷에는 (이미지, 짧은 설명) 쌍은 많지만 "이 사진에서 이상한 점은 뭐야?" 같은 질문과 자세한 답은 거의 없습니다.

## 핵심 아이디어

{{< analogy title="눈을 감은 작가에게 사진을 말로 설명하기" >}}
작가(GPT-4)는 사진을 볼 수 없습니다. 대신 이렇게 말해 줍니다.

- **설명**: "주차장에서 사람들이 차에 짐을 싣고 있다."
- **물체의 위치**: "사람 [0.68, 0.24, …], 배낭 [0.38, 0.70, …], 차 …"

이 정도면 작가는 사진을 **본 것처럼** 질문과 답을 쓸 수 있습니다. 이렇게 만든 대화로 진짜 이미지를 보는 모델을 가르칩니다.
{{< /analogy >}}

만든 데이터는 세 종류, 모두 15만 8천 개입니다.

| 종류 | 개수 | 예 |
|---|---|---|
| Conversation | 58K | "사진 속 차는 무슨 종류야?" |
| Detailed description | 23K | "이 사진을 자세히 설명해 줘." |
| Complex reasoning | 77K | "이 사람들은 어떤 어려움을 겪고 있을까?" |

## 방법 — 논문 따라 읽기

{{< fig src="/img/papers/llava-arch.webp" cite="Liu et al., Visual Instruction Tuning (NeurIPS 2023)" paper="2304.08485" n="Figure 1" license="CC BY 4.0" >}}
전체 구조. 새로 만든 부품은 Projection W 하나뿐입니다.
{{< /fig >}}

### Section 4.1 — 구조

{{< eq tex="\mathbf{H}_v = \mathbf{W}\cdot\mathbf{Z}_v" >}}
\mathbf{Z}_v | CLIP이 만든 patch vector들. 마지막 바로 **앞** layer의 출력을 씁니다.
\mathbf{W} | 학습하는 행렬 하나.
\mathbf{H}_v | 단어 embedding과 같은 크기의 이미지 token들.
{{< /eq >}}

왜 마지막이 아니라 그 앞 layer일까요? 논문의 추측은 이렇습니다. CLIP의 마지막 layer는 이미지 전체의 **추상적인 의미**에 집중하고, 바로 앞은 **세부 모습**을 더 많이 담고 있기 때문입니다. Science QA에서 0.96%p 차이가 났습니다.

### Section 4.2 — 두 단계 학습

| | 1단계: feature alignment | 2단계: instruction tuning |
|---|---|---|
| 데이터 | CC3M에서 고른 595K 쌍 | LLaVA-Instruct 158K |
| 학습하는 것 | **W만** | W와 LLM |
| 얼리는 것 | CLIP, LLM | CLIP |
| 시간 (A100 8장) | 4시간 | 10시간 |

통역사(W)가 엉터리인 상태에서 LLM까지 함께 학습하면, LLM이 엉터리 신호에 맞춰 망가질 수 있습니다. 그래서 통역사부터 가르칩니다. **전체 학습이 하루도 걸리지 않습니다.** 이 논문이 폭발적으로 퍼진 이유입니다.

## 실험 결과

평가 방법도 새로웠습니다. 같은 질문에 대한 LLaVA의 답과 (글로 된 정답 설명을 본) GPT-4의 답을 GPT-4가 채점합니다. Table 4의 결과입니다.

| 학습 데이터 | 전체 점수 (GPT-4 대비 %) |
|---|---|
| 세 종류 모두 | **85.1** |
| Conversation만 | 73.8 |

짧은 대화만 배우면 11%p 넘게 떨어집니다. **데이터의 다양성**이 구조보다 중요하다는 증거입니다.

Science QA에서는 LLaVA 혼자 90.92%, GPT-4를 "심판"으로 함께 쓰면 **92.53%** 였습니다.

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

## 한계와 이후 연구

- **낮은 고정 해상도**: 작은 글씨를 읽지 못합니다. LLaVA-1.5는 336으로 올렸고, Qwen2-VL은 어떤 해상도든 받습니다.
- **없는 것을 있다고 말하기(hallucination)**: GPT-4가 글만 보고 만든 데이터에는 사진에 없는 내용이 섞일 수 있습니다. 모델도 그 버릇을 배웁니다.
- **평가의 순환**: GPT-4가 만든 데이터로 배우고 GPT-4가 채점합니다. 비슷한 말투가 유리할 수 있습니다.

## 2026년 모델에서의 흔적

"vision encoder → projector → LLM"이라는 틀은 지금도 표준입니다. 달라진 점은 projector가 patch를 합치는 일까지 맡게 되었고(patch merger), 이미지를 pretraining 단계부터 함께 배우는 모델이 늘었다는 것입니다. [VLM](/foundations/vlm/)에서 최신 설계를 비교합니다.

## 남은 질문

{{< callout type="question" title="통역사는 안전 교육을 받았을까" >}}
언어 모델은 alignment를 거쳤지만, 새로 붙인 projector는 안전과 관련된 데이터를 거의 보지 못했습니다. 글로 물으면 거절하는 질문을 이미지로 물으면 통과하는 [FigStep](https://arxiv.org/abs/2311.05608) 같은 공격은 이 틈을 노립니다. projector만 다시 학습해서 막을 수 있을까요?
{{< /callout >}}
