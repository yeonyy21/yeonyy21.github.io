---
title: "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"
title_ko: "ViT, 이미지는 16×16 단어로 된 문장"
nav: "ViT"
date: 2026-12-22
kind: theory
field: "Vision"
arxiv: "2010.11929"
authors: "Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai et al."
venue: "ICLR 2021"
year: 2020
status: done
difficulty: 2
targets: [embedding, attention]
keywords: ["Vision Transformer", "patch embedding", "class token", "inductive bias", "transfer learning"]
contribution: "Transformer를 거의 고치지 않고 이미지에 그대로 적용했습니다. 충분히 큰 데이터로 pretraining하면 CNN의 inductive bias 없이도 더 적은 비용으로 더 좋은 성능을 낸다는 것을 보였습니다."
models: [qwen4-35b-a3b, gemma-4-31b, kimi-k3]
foundations: [vit, vlm, attention, transformer-block]
concepts: [embedding, attention, token]
description: "ViT 논문을 식과 실험 순서로 따라 읽습니다. 데이터가 많아야 했던 이유와 지금 모델의 눈이 되기까지의 과정을 정리했습니다."
terms: [vit, patch, attention, token, clip]
tldr: "이미지를 16×16 조각으로 잘라 단어처럼 Transformer에 넣었습니다. ImageNet만으로는 CNN에 졌지만 3억 장으로 학습하자 뒤집었습니다."
links:
  - { name: "공식 코드 (JAX)", url: "https://github.com/google-research/vision_transformer" }
code:
  repo: "google-research/vision_transformer"
  license: "Apache-2.0"
  branch: "64801f1b3b367b3611cc27a3d45cc22870a36fb3"
  files:
    - { path: "vit_jax/models_vit.py", fn: "VisionTransformer", line: 211, what: "patch 자르기부터 분류까지 전체 흐름." }
    - { path: "vit_jax/models_vit.py", fn: "AddPositionEmbs", line: 37, what: "학습되는 position embedding을 더하는 부분." }
    - { path: "vit_jax/models_vit.py", fn: "Encoder", line: 159, what: "Transformer encoder. 텍스트용과 똑같습니다." }
  reimpl: true
tags: [vision, transformer, classic]
---

이미지는 pixel이라는 색점의 모음입니다. pixel 하나를 단어 하나로 보면 224 × 224 이미지는 50,176단어짜리 글이 됩니다. attention은 모든 단어가 서로를 보는 점수표를 만드니 표는 50,176 × 50,176, 약 25억 칸입니다.

그래서 앞선 연구들은 가까운 pixel끼리만 보거나, 가로와 세로를 따로 보거나, CNN으로 줄인 뒤에 attention을 붙였습니다. 이런 특수한 구조는 GPU에서 빠르게 돌리기 어려웠습니다.

이 논문은 반대로 갔습니다. 되도록 아무것도 고치지 않았습니다. 글을 읽을 때 획을 하나하나 보지 않고 단어로 읽듯이, 이미지를 16 × 16 덩어리로 읽습니다. 가로 14개, 세로 14개로 잘리니 5만 글자짜리 글이 196단어짜리 문장으로 바뀝니다. 점수표도 25억 칸에서 4만 칸 아래로 줄어듭니다. 언어 모델에서 쌓인 빠른 구현도 그대로 가져다 쓰게 됐습니다.

{{< widget name="vit-patch" >}}

## 식 네 개로 끝나는 모델

{{< eq tex="\begin{aligned}\mathbf{z}_0 &= [\mathbf{x}_{\mathrm{class}};\, \mathbf{x}^1_p\mathbf{E};\, \cdots;\, \mathbf{x}^N_p\mathbf{E}] + \mathbf{E}_{pos}\\ \mathbf{z}'_\ell &= \mathrm{MSA}(\mathrm{LN}(\mathbf{z}_{\ell-1})) + \mathbf{z}_{\ell-1}\\ \mathbf{z}_\ell &= \mathrm{MLP}(\mathrm{LN}(\mathbf{z}'_\ell)) + \mathbf{z}'_\ell\\ \mathbf{y} &= \mathrm{LN}(\mathbf{z}^0_L)\end{aligned}" caption="논문 식 (1)–(4)" >}}
\mathbf{x}^i_p\mathbf{E} | i번째 patch를 펴서 linear layer E를 곱한 것.
\mathrm{MSA} | multi-head self-attention. mask가 없습니다.
\mathrm{LN} | LayerNorm. 앞에 두는 pre-norm 방식입니다.
\mathbf{z}^0_L | 마지막 layer의 0번 자리, 즉 class token. 이것으로 분류합니다.
{{< /eq >}}

첫 줄은 이미지 조각을 숫자 묶음으로 바꾸고 순서를 붙이는 일입니다. 둘째 줄에서 조각끼리 서로를 살펴보고, 셋째 줄에서 조각마다 따로 정리합니다. 둘째와 셋째 줄을 층의 수만큼 되풀이합니다. 마지막 줄에서는 이미지 전체를 대표하는 칸 하나를 꺼내 답을 냅니다.

두 번째와 세 번째 식은 [Transformer block](/foundations/transformer-block/)과 같습니다. 새로운 것은 이미지를 자르고 펴서 행렬 하나를 곱하는 첫 줄뿐입니다.

224로 학습한 모델에 384 이미지를 넣으면 조각이 196개에서 576개로 늘어나 위치 번호가 모자랍니다. 논문은 위치 번호를 2차원 격자로 보고 사이를 채워 늘렸습니다. 이미지가 2차원이라는 사실을 사람이 직접 알려 주는 곳은 조각 자르기와 이 부분뿐이라고 합니다.

## 데이터를 늘리자 뒤집힌 결과

| | ViT-H/14 (JFT) | ViT-L/16 (JFT) | BiT-L (ResNet) | Noisy Student (EfficientNet) |
|---|---|---|---|---|
| ImageNet | 88.55 | 87.76 | 87.54 | 88.4 / 88.5 |
| 학습 비용 | 2.5k | 0.68k | 9.9k | 12.3k |

JFT는 Google이 내부에서 쓰는 3억 장짜리 사진 모음입니다. 첫 줄은 사진 1,000종류를 맞히는 ImageNet 시험의 정답률이고, 둘째 줄은 학습에 든 계산량(TPU를 며칠 썼는지, k는 천)입니다. 정답률은 높을수록, 비용은 낮을수록 좋습니다.

ViT-L/16은 비슷한 정확도의 BiT-L보다 약 15분의 1 비용으로 학습했습니다.

데이터 크기를 바꿔 본 실험이 더 재미있습니다. ImageNet 130만 장만 쓰면 ViT가 비슷한 크기의 ResNet보다 몇 % 낮습니다. 1,400만 장에서 비슷해지고 3억 장에서 앞섭니다. CNN은 가까운 pixel이 중요하다는 상식을 구조에 담고 있어서 데이터가 적을 때 유리합니다. 데이터가 충분하면 스스로 배운 규칙이 더 낫습니다.

## 코드로 읽기

{{< codenote repo="google-research/vision_transformer" path="vit_jax/models_vit.py" fn="VisionTransformer" line="211" branch="64801f1b3b367b3611cc27a3d45cc22870a36fb3" >}}
class token을 만들어 맨 앞에 붙이는 부분입니다. 0으로 시작한 vector 하나를 batch 크기만큼 복사(`tile`)해서 이어 붙입니다.
{{< /codenote >}}

```python
# If we want to add a class token, add it here.
if self.classifier in ['token', 'token_unpooled']:
  cls = self.param('cls', nn.initializers.zeros, (1, 1, c))
  cls = jnp.tile(cls, [n, 1, 1])
  x = jnp.concatenate([cls, x], axis=1)

x = self.encoder(name='Transformer', **self.transformer)(x, train=train)
```

parameter 수도 직접 세어 봤습니다. 논문이 말한 86M과 맞습니다.

```python
D, L, mlp, P = 768, 12, 3072, 16                       # ViT-B/16
attn = 4 * (D * D + D)                                 # Q, K, V, 출력 (bias 포함)
ffn  = (D * mlp + mlp) + (mlp * D + D)
patch, pos = P * P * 3 * D + D, 197 * D
total = L * (attn + ffn + 2 * 2 * D) + patch + pos + D + 2 * D
print(total / 1e6)                                     # 85.8 → 논문의 86M
```

## 그 뒤로 바뀐 것

데이터가 많이 필요하다는 약점은 이미지를 변형해 늘리는 방법과 정답 없이 배우는 방법(MAE, DINO)으로 크게 줄었습니다. 맨 앞에 붙이던 class token도 꼭 필요하지는 않았습니다. 모든 조각의 평균을 써도 비슷합니다.

지금 ViT는 이미지를 분류하는 일보다 언어 모델의 눈으로 더 많이 쓰입니다. Qwen4, Gemma 4, Kimi K3의 vision encoder가 모두 27 layer짜리 ViT입니다. Gemma 4의 12B 모델은 encoder마저 없애고 조각을 바로 언어 모델에 넣습니다. 이어지는 이야기는 [VLM](/foundations/vlm/)에 있습니다.

보안 쪽에서 볼 점도 있습니다. 표지판에 스티커를 붙이듯 이미지의 작은 부분만 바꾸는 공격자를 생각해 봅시다. CNN에서는 영향이 주변부터 퍼지지만 ViT에서는 첫 layer부터 모든 조각에 닿습니다. 작은 조각 하나가 전체를 흔들 길이 처음부터 열려 있습니다.
