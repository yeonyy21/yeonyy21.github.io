---
title: "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"
title_ko: "이미지는 16×16 단어로 된 문장이다"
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
description: "ViT 논문을 식 (1)부터 실험까지 따라 읽습니다. 왜 데이터가 많아야 했는지, 지금 multimodal 모델의 눈이 된 과정을 정리합니다."
tldr: "이미지를 16×16 patch로 잘라 **단어처럼** Transformer에 넣었습니다. ImageNet만으로 학습하면 ResNet에 지지만, 3억 장(JFT-300M)으로 pretraining하면 역전합니다. 논문의 결론은 **large scale training trumps inductive bias**입니다."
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

{{< pass >}}

## 세 줄 요약
{{< tldr >}}
1. **문제**: 이미지 분야는 여전히 CNN이 지배했고, attention을 섞은 시도들은 특수한 구조 때문에 큰 규모로 키우기 어려웠다.
2. **방법**: 이미지를 patch로 자르고 linear layer 하나로 embedding한 뒤, **표준 Transformer encoder**에 그대로 넣는다.
3. **결과**: JFT-300M으로 pretraining한 ViT-H/14가 ImageNet **88.55%**. 비교한 CNN보다 학습 비용은 훨씬 적었다.
{{< /tldr >}}

## 이 논문 이전에는

pixel 하나를 token 하나로 보면 224 × 224 이미지는 50,176 token입니다. attention의 점수표는 25억 칸이 됩니다. 그래서 이전 연구들은 가까운 pixel끼리만 보거나, 가로축과 세로축을 따로 보거나, CNN이 줄여 준 뒤에 attention을 붙였습니다. 이런 특수한 구조는 GPU에서 빠르게 돌리기 어려웠습니다.

이 논문의 태도는 정반대입니다. "가능한 한 **아무것도 고치지 않는다**." 언어 모델에서 쌓인 효율적인 구현과 scaling의 교훈을 공짜로 가져오기 위해서입니다.

## 핵심 아이디어

{{< analogy title="글자가 아니라 단어 단위로 읽기" >}}
글을 읽을 때 획 하나하나를 보지 않고 단어로 읽습니다. 이미지도 pixel이 아니라 **16 × 16 덩어리**로 읽으면 됩니다. 5만 글자짜리 글이 196단어짜리 문장이 됩니다.
{{< /analogy >}}

{{< widget name="vit-patch" >}}

## 방법 — 논문 따라 읽기

논문의 모델은 식 네 개가 전부입니다.

{{< eq tex="\begin{aligned}\mathbf{z}_0 &= [\mathbf{x}_{\mathrm{class}};\, \mathbf{x}^1_p\mathbf{E};\, \cdots;\, \mathbf{x}^N_p\mathbf{E}] + \mathbf{E}_{pos}\\ \mathbf{z}'_\ell &= \mathrm{MSA}(\mathrm{LN}(\mathbf{z}_{\ell-1})) + \mathbf{z}_{\ell-1}\\ \mathbf{z}_\ell &= \mathrm{MLP}(\mathrm{LN}(\mathbf{z}'_\ell)) + \mathbf{z}'_\ell\\ \mathbf{y} &= \mathrm{LN}(\mathbf{z}^0_L)\end{aligned}" caption="논문 식 (1)–(4)" >}}
\mathbf{x}^i_p\mathbf{E} | i번째 patch를 펴서 linear layer E를 곱한 것.
\mathrm{MSA} | multi-head self-attention. **mask가 없습니다.**
\mathrm{LN} | LayerNorm. 앞에 두는 pre-norm 방식입니다.
\mathbf{z}^0_L | 마지막 layer의 0번 자리, 즉 class token. 이것으로 분류합니다.
{{< /eq >}}

두 번째와 세 번째 식은 [Transformer Block](/foundations/transformer-block/)에서 본 그대로입니다.

### 해상도가 바뀌면

224로 학습한 모델을 384 이미지에 쓰면 patch가 196개에서 576개로 늘어납니다. position embedding이 모자라게 됩니다. 논문은 기존 position embedding을 2차원 격자로 보고 **보간(interpolation)해서 늘립니다**. 논문은 이 조절과 patch 자르기가 이미지의 2차원 구조를 직접 넣어 주는 **유일한** 지점이라고 말합니다.

## 실험 결과

Table 2입니다. 비용은 TPUv3 core-day입니다.

| | ViT-H/14 (JFT) | ViT-L/16 (JFT) | BiT-L (ResNet) | Noisy Student (EfficientNet) |
|---|---|---|---|---|
| ImageNet | **88.55** | 87.76 | 87.54 | 88.4 / 88.5 |
| 학습 비용 | 2.5k | **0.68k** | 9.9k | 12.3k |

ViT-L/16은 비슷한 정확도의 BiT-L보다 **약 15분의 1** 비용으로 학습했습니다.

더 흥미로운 것은 데이터 크기 실험입니다. ImageNet(130만 장)만 쓰면 ViT가 비슷한 크기의 ResNet보다 몇 % 낮습니다. ImageNet-21k(1,400만 장)에서 비슷해지고, JFT-300M(3억 장)에서 앞섭니다.

{{< callout type="insight" title="이 결과가 말하는 것" >}}
CNN은 "가까운 pixel이 중요하다"는 상식을 **미리 알고** 태어납니다. 데이터가 적을 때는 이 상식이 큰 도움이 됩니다. 데이터가 충분하면 스스로 배운 규칙이 더 낫고, 오히려 심어 둔 상식이 제약이 됩니다.
{{< /callout >}}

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

크기 감각을 위해 parameter 수를 직접 세어 보겠습니다.

```python
D, L, mlp, P = 768, 12, 3072, 16                       # ViT-B/16
attn = 4 * (D * D + D)                                 # Q, K, V, 출력 (bias 포함)
ffn  = (D * mlp + mlp) + (mlp * D + D)
patch, pos = P * P * 3 * D + D, 197 * D
total = L * (attn + ffn + 2 * 2 * D) + patch + pos + D + 2 * D
print(total / 1e6)                                     # 85.8 → 논문의 86M
```

## 한계와 이후 연구

- **많은 데이터가 필요하다**는 점은 이후 강한 augmentation, self-supervised learning(MAE, DINO)으로 크게 줄었습니다.
- **Class token은 필수가 아니었습니다.** 모든 patch의 평균을 써도 비슷합니다. 위 코드에도 `'gap'` 옵션이 있습니다.
- **모든 patch가 모두를 본다**는 비용은 고해상도에서 문제가 됩니다. 지금의 multimodal 모델은 patch를 합쳐서 token 수를 줄입니다.

## 2026년 모델에서의 흔적

ViT는 이제 이미지 분류기보다 **언어 모델의 눈**으로 더 많이 쓰입니다. Qwen4, Gemma 4, Kimi K3의 vision encoder가 모두 27 layer짜리 ViT입니다. 한편 Gemma 4의 12B 모델은 encoder를 없애고 patch를 바로 언어 모델에 넣습니다. "아무것도 고치지 않는다"는 이 논문의 정신을 끝까지 밀어붙인 셈입니다. 이어지는 이야기는 [VLM](/foundations/vlm/)에 있습니다.

## 남은 질문

{{< callout type="question" title="patch 하나만 바꾸면" >}}
이미지의 작은 부분만 바꿀 수 있는 공격자가 있다고 합시다(예: 표지판에 스티커 붙이기). CNN에서는 그 영향이 주변부터 퍼지지만, ViT에서는 **첫 layer부터 모든 patch에** 닿을 수 있습니다. 어느 쪽이 더 방어하기 쉬울까요?
{{< /callout >}}
