---
title: "Attention Residuals"
title_ko: "Attention Residuals, 앞 layer의 메모를 골라 읽기"
nav: "Attention Residuals"
date: 2026-12-31T10:16:00+09:00
kind: theory
field: "Residual · Architecture"
arxiv: "2603.15031"
authors: "Kimi Team (Moonshot AI)"
venue: "Technical report"
year: 2026
status: done
difficulty: 3
targets: [residual, attention]
keywords: ["residual connection", "depth-wise attention", "PreNorm", "Kimi Linear"]
contribution: "모든 layer의 결과를 똑같이 더하던 residual connection을 layer끼리의 attention으로 바꾸고, 큰 모델에서 쓸 수 있도록 block 단위로 줄인 방법을 제시했습니다."
models: [kimi-k3]
foundations: [residual-norm, attention, transformer-block]
concepts: [residual, attention]
description: "Transformer는 층마다 나온 결과를 전부 같은 비중으로 더합니다. 이 덧셈을 attention으로 바꾼 Kimi 팀의 논문을 공식 코드 다섯 줄과 함께 읽습니다."
terms: [residual, attention, layernorm, softmax, layer]
tldr: "층이 깊어질수록 앞 층의 메모가 묻힙니다. 어느 층의 메모를 읽을지 층마다 고르게 했더니 계산량을 1.25배 쓴 기존 모델과 같은 loss가 나왔습니다."
links:
  - { name: "공식 저장소", url: "https://github.com/MoonshotAI/Attention-Residuals" }
code:
  repo: "MoonshotAI/Attention-Residuals"
  license: ""
  branch: "85e22310fe5ee860b4a023de312d791de8a5a5e6"
  files:
    - { path: "README.md", fn: "block_attn_res", line: 53, what: "논문이 공개한 PyTorch 예시. layer 사이 attention이 열 줄 남짓." }
  reimpl: true
tags: [architecture, residual]
---

공유 문서 하나를 100명이 차례로 고친다고 해 보겠습니다. 다들 자기 메모를 끝에 덧붙이고, 아무도 앞사람의 메모를 지우지 않습니다. 100번째 사람은 99명의 메모가 한 덩어리로 섞인 글을 받습니다. 세 번째 사람이 쓴 요점만 다시 보고 싶어도 골라낼 방법이 없습니다.

Transformer의 [residual connection](/foundations/residual-norm/)이 이렇게 움직입니다. 층마다 계산한 결과를 앞의 합에 그냥 더합니다.

$$\mathbf{h}_l = \mathbf{v}_0 + \mathbf{v}_1 + \cdots + \mathbf{v}_{l-1}$$

v가 층 하나의 메모, h가 다음 층이 받는 합입니다. 어느 메모든 비중이 1로 똑같습니다. 메모가 4개일 때 하나가 차지하는 몫은 4분의 1이지만 64개가 되면 64분의 1입니다. 합의 크기도 계속 자랍니다. 길이가 1인 무작위 vector를 쌓아 보니 4개일 때 1.92, 16개일 때 4.02, 64개일 때 7.82가 나왔습니다. 뒤쪽 층이 자기 의견을 내려면 점점 더 크게 외쳐야 합니다.

## 더하기를 attention으로

단어를 순서대로 읽던 RNN도 같은 고생을 했습니다. 앞 내용을 한 덩어리에 계속 섞다 보니 오래된 내용이 묻혔고, attention이 나와서 필요한 단어를 직접 골라 보게 되었습니다. Kimi 팀은 같은 해법을 층 방향으로 돌려 적용했습니다.

{{< eq tex="\mathbf{h}_l = \sum_i \alpha_{i\to l}\,\mathbf{v}_i,\qquad \alpha_{i\to l} = \mathrm{softmax}_i\big(\mathbf{w}_l^\top\,\mathrm{RMSNorm}(\mathbf{v}_i)\big)" >}}
\mathbf{v}_i | i번째 층이 남긴 메모.
\mathbf{w}_l | l번째 층이 배우는 질문 vector. 층마다 하나뿐입니다.
\alpha_{i\to l} | l번째 층이 i번째 메모를 읽는 비중. 모두 더하면 1입니다.
{{< /eq >}}

메모 네 개의 점수가 2, 0, 1, 0이라면 softmax를 거친 비중은 0.61, 0.08, 0.22, 0.08입니다. 첫 메모를 많이 읽고 셋째 메모를 조금 읽습니다. 비중의 합이 1이라서 층이 깊어져도 크기가 마구 불어나지 않습니다. 메모의 내용에 따라 점수가 달라지므로 같은 층이라도 단어마다 다른 메모를 고릅니다.

w는 0으로 시작해야 합니다. 그러면 처음에는 모든 메모를 같은 비중으로 평균 내고, 학습하면서 천천히 취향이 생깁니다. 다른 값에서 시작하면 학습 초반이 흔들렸다고 합니다.

## 큰 모델에서는 묶어서

층이 128개인 모델이 메모를 전부 들고 있으려면 메모리가 많이 듭니다. 그래서 층을 여덟 묶음쯤으로 나눕니다. 묶음 안에서는 예전처럼 더하고, 묶음끼리만 골라 읽습니다. 이것이 Block AttnRes입니다.

| | validation loss (낮을수록 좋음) |
|---|---|
| 보통 residual | 1.766 |
| DenseFormer (층마다 정해진 비중) | 1.767 |
| mHC (줄기를 여러 개로 나눔) | 1.747 |
| Block AttnRes | 1.746 |
| Full AttnRes | 1.737 |

모두 크기와 계산량이 같은 16층 모델입니다. DenseFormer도 앞의 메모를 전부 볼 수 있지만 비중이 고정되어 있어 이득이 없습니다. 메모의 내용을 보고 비중을 정해야 효과가 납니다. mHC는 [residual 글](/foundations/residual-norm/)에서 다룬 방법입니다.

여러 크기로 학습해 비교하니 Block AttnRes는 계산량을 1.25배 쓴 보통 모델과 같은 loss에 도달했습니다. 답을 만들 때 늘어나는 시간은 2% 미만이라고 합니다.

## 48B 모델의 점수

연구팀은 Kimi Linear 구조(전체 48B, 한 번에 쓰는 parameter 3B)에 이 방법을 넣고 1.4조 token으로 학습했습니다.

| 시험 | 보통 residual | AttnRes |
|---|---|---|
| MMLU | 73.5 | 74.6 |
| MMLU-Pro | 52.2 | 52.2 |
| GPQA-Diamond | 36.9 | 44.4 |
| MATH | 53.5 | 57.1 |
| HumanEval | 59.1 | 62.2 |

여러 단계를 밟아야 하는 GPQA와 수학에서 많이 올랐고 MMLU-Pro는 그대로입니다. 논문에 실린 열다섯 시험에서 낮아진 것은 없습니다. 같은 팀이 만든 모델끼리의 비교이고, 다른 연구팀의 재현 결과는 이 논문에 없습니다. 그 뒤에 나온 Kimi K3(93층)에도 이 구조가 들어갔습니다.

## 코드로 읽기

{{< codenote repo="MoonshotAI/Attention-Residuals" path="README.md" fn="block_attn_res" line="53" branch="85e22310fe5ee860b4a023de312d791de8a5a5e6" >}}
`blocks`는 끝난 묶음들의 메모이고 `partial_block`은 지금 묶음에서 쌓는 중인 메모입니다. 첫 `einsum`이 질문 vector와 메모를 곱해 점수를 냅니다. `softmax(0)`의 0은 단어 방향이 아니라 층 방향으로 비율을 만든다는 뜻입니다.
{{< /codenote >}}

```python
V = torch.stack(blocks + [partial_block])  # [N+1, B, T, D]
K = norm(V)
logits = torch.einsum('d, n b t d -> n b t', proj.weight.squeeze(), K)
h = torch.einsum('n b t, n b t d -> b t d', logits.softmax(0), V)
```

## 보안을 공부하는 사람에게

[모델 속을 들여다보는 연구](/foundations/interpretability/)는 residual이 단순한 덧셈이라는 점에 많이 기대 왔습니다. 층마다 무엇을 보탰는지 빼 보면 알 수 있기 때문입니다. [거절 방향](/papers/refusal-direction/)을 찾아 지우는 공격도 같은 줄기 위에서 일어납니다. 메모를 골라 읽는 모델에서는 어느 층이 어느 층을 읽었는지가 α에 숫자로 남습니다. 분석하는 사람에게는 새 단서이고, 기존 도구는 이 구조에 맞게 고쳐야 합니다. 안전 판단을 담은 메모의 α가 특정 입력에서 0에 가까워지는지는 확인해 볼 만한 질문입니다.
