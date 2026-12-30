---
title: "Vision Transformer, 이미지를 단어처럼 읽는 모델"
linkTitle: "ViT"
description: "이미지를 작은 조각으로 잘라 Transformer에 넣습니다. 글과 이미지를 연결한 CLIP의 학습 방법, 눈에 안 보이는 변화로 모델을 속이는 공격까지 봅니다."
terms: [attention, token, vector, embedding, gradient]
weight: 80
stage: 8
icon: "🖼️"
components: [embedding, attention]
widgets: [vit-patch]
models: [qwen4-35b-a3b, gemma-4-31b, kimi-k3]
refs:
  papers:
    - { t: "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale", who: "Dosovitskiy et al.", y: 2020, arxiv: "2010.11929", note: "ViT. 제목이 곧 아이디어입니다." }
    - { t: "Learning Transferable Visual Models From Natural Language Supervision", who: "Radford et al.", y: 2021, arxiv: "2103.00020", note: "CLIP. 이미지와 글을 같은 공간에." }
    - { t: "Sigmoid Loss for Language Image Pre-Training", who: "Zhai et al.", y: 2023, arxiv: "2303.15343", note: "SigLIP. softmax 대신 sigmoid로 단순하게." }
    - { t: "Visual Adversarial Examples Jailbreak Aligned Large Language Models", who: "Qi et al.", y: 2023, arxiv: "2306.13213", note: "이미지 한 장으로 여러 유해 지시를 통과시킨 공격." }
  code:
    - { repo: "google-research/vision_transformer", ref: "64801f1b3b367b3611cc27a3d45cc22870a36fb3", path: "vit_jax/models_vit.py", line: 211, fn: "VisionTransformer", what: "공식 구현. 모델 전체가 100줄 정도입니다." }
    - { repo: "openai/CLIP", ref: "d05afc436d78f1c48dc0dbf8e5980a9d471f35f6", path: "clip/model.py", line: 206, fn: "VisionTransformer", what: "PyTorch로 된 짧은 ViT. 처음 읽기에 더 편합니다." }
---

그림을 퍼즐처럼 잘라 한 줄로 늘어놓았다고 해 봅시다. 조각 하나만 보면 그냥 파란색이지만 다른 조각과 비교하면 하늘인지 바다인지 알 수 있습니다. 조각끼리 비교하는 일이라면 [attention](/foundations/attention/)이 잘합니다.

Vision Transformer(ViT)는 이 생각을 그대로 옮겼습니다. 이미지를 16 × 16 pixel 조각(patch)으로 자르고, 조각 하나를 단어 하나처럼 다룹니다. 그다음은 [Transformer block](/foundations/transformer-block/)과 똑같습니다. 이미지를 읽는 요즘 AI 모델의 눈은 대부분 ViT입니다.

{{< widget name="vit-patch" >}}

## 224 × 224 이미지를 따라가 보기

컴퓨터에게 이미지는 숫자표입니다. pixel 하나가 빨강, 초록, 파랑의 세기를 숫자 세 개로 적습니다. 그래서 가로 224, 세로 224인 사진은 224 × 224 × 3개의 숫자입니다. 아래 식은 이 숫자들을 단어처럼 한 줄로 세우는 과정입니다.

{{< eq tex="\mathbf{z}_0 = [\mathbf{x}_{\mathrm{class}};\; \mathbf{x}^1_p\mathbf{E};\; \mathbf{x}^2_p\mathbf{E};\; \cdots;\; \mathbf{x}^N_p\mathbf{E}] + \mathbf{E}_{pos}" caption="ViT 논문 식 (1)" >}}
\mathbf{x}^i_p | i번째 patch를 한 줄로 편 것. 16 × 16 × 3 = 768개의 숫자입니다.
\mathbf{E} | patch embedding. 768개의 숫자를 D차원 vector로 바꾸는 linear layer 하나.
\mathbf{x}_{\mathrm{class}} | 이미지 전체를 대표할 학습 가능한 token. BERT의 [CLS]에서 가져왔습니다.
\mathbf{E}_{pos} | 위치 정보. 처음 ViT는 위치마다 vector 하나를 학습했습니다.
{{< /eq >}}

식을 풀어 쓰면 이렇습니다. 조각마다 숫자 768개를 한 줄로 펴고, 행렬 E를 곱해 모델이 쓰는 숫자 묶음으로 바꿉니다. 맨 앞에는 이미지 전체를 대표할 빈칸을 하나 붙입니다. 마지막으로 몇 번째 조각인지 알려 주는 숫자를 더합니다. 이것이 없으면 모델은 퍼즐 조각이 어디에 있던 것인지 모릅니다.

| 단계 | shape (ViT-B/16) |
|---|---|
| 이미지 | 224 × 224 × 3 |
| patch로 자르기 | 196개 × 768 |
| linear projection | 196 × 768 |
| class token 추가 | 197 × 768 |
| Transformer 12 layer | 197 × 768 |
| class token만 꺼내 분류 | 768 → 클래스 수 |

ViT-B/16이라는 이름의 16이 patch 크기입니다. patch의 한 변을 반으로 줄이면 가로로 두 배, 세로로 두 배가 되어 조각이 4배로 늘어납니다. attention은 모든 조각이 서로를 보는 점수표를 만드니 표는 4 × 4 = 16배가 됩니다. 자세히 볼수록 계산이 급하게 늘어납니다.

글을 다룰 때와 다른 점이 있습니다. 글을 쓰는 모델은 뒤의 단어를 못 보게 가리지만, 이미지에는 앞뒤 순서가 없어서 모든 조각이 서로를 봅니다.

{{< codenote repo="google-research/vision_transformer" path="vit_jax/models_vit.py" fn="VisionTransformer" line="211" branch="64801f1b3b367b3611cc27a3d45cc22870a36fb3" >}}
"자르고, 펴고, linear layer를 곱한다"를 convolution 한 번으로 끝냅니다. kernel과 stride가 모두 patch 크기라서 겹치지 않게 한 칸씩 건너뛰며 계산합니다. 주석도 "it's the same"이라고 말합니다.
{{< /codenote >}}

```python
# We can merge s2d+emb into a single conv; it's the same.
x = nn.Conv(
    features=self.hidden_size,
    kernel_size=self.patches.size,
    strides=self.patches.size,
    padding='VALID',
    name='embedding')(
        x)
```

## 많이 보여 주면 이긴다

이전에 이미지를 다루던 CNN은 작은 돋보기를 사진 위에서 조금씩 옮기며 무늬를 찾는 모델입니다. 돋보기로 보니 가까운 pixel끼리 함께 보게 되고, 같은 돋보기를 사진 전체에 쓰니 고양이가 어디에 있든 똑같이 찾습니다. 이런 상식이 구조에 들어 있습니다. ViT에는 그런 상식이 거의 없어서 데이터에서 모두 배워야 합니다.

데이터가 적으면 ViT가 집니다. 수억 장으로 학습하면 뒤집힙니다. 논문은 "large scale training trumps inductive bias"라고 적었습니다. 구조에 넣어 둔 상식을 inductive bias라고 하는데, 상식을 넣어 주는 것보다 많이 보여 주는 편이 낫더라는 이야기입니다.

## 이미지와 글을 같은 지도에 놓기

ViT만으로는 이미지와 글이 이어지지 않습니다. CLIP은 인터넷에서 모은 이미지와 설명 4억 쌍으로 둘을 함께 학습시켰습니다. 진짜 짝은 가깝게, 짝이 아니면 멀게 놓는 규칙 하나면 됩니다.

{{< diagram caption="CLIP의 contrastive learning. batch 안의 모든 이미지와 글을 비교하고, 대각선(진짜 짝)만 크게 만듭니다. 숫자는 예시입니다." >}}<svg viewBox="0 0 720 230" role="img" aria-label="CLIP의 유사도 행렬">
<g style="fill:var(--secondary);font-size:13px;text-anchor:middle"><text x="330" y="28">"강아지"</text><text x="430" y="28">"비행기"</text><text x="530" y="28">"피자"</text></g>
<g style="font-size:26px;text-anchor:middle"><text x="240" y="82">🐶</text><text x="240" y="138">✈️</text><text x="240" y="194">🍕</text></g>
<g style="fill:var(--c-defense)"><rect x="284" y="46" width="92" height="50" rx="8" opacity=".85"/><rect x="384" y="102" width="92" height="50" rx="8" opacity=".75"/><rect x="484" y="158" width="92" height="50" rx="8" opacity=".68"/></g>
<g style="fill:var(--c-attn)"><rect x="384" y="46" width="92" height="50" rx="8" opacity=".2"/><rect x="484" y="46" width="92" height="50" rx="8" opacity=".12"/><rect x="284" y="102" width="92" height="50" rx="8" opacity=".26"/><rect x="484" y="102" width="92" height="50" rx="8" opacity=".2"/><rect x="284" y="158" width="92" height="50" rx="8" opacity=".12"/><rect x="384" y="158" width="92" height="50" rx="8" opacity=".26"/></g>
<g style="fill:var(--primary);font-size:15px;font-weight:700;text-anchor:middle"><text x="330" y="77">0.9</text><text x="430" y="77">0.2</text><text x="530" y="77">0.1</text><text x="330" y="133">0.3</text><text x="430" y="133">0.8</text><text x="530" y="133">0.2</text><text x="330" y="189">0.1</text><text x="430" y="189">0.3</text><text x="530" y="189">0.7</text></g>
<g style="fill:var(--secondary);font-size:12.5px"><text x="596" y="76">가로 softmax:</text><text x="596" y="94">이 이미지의 글은?</text><text x="596" y="136">세로 softmax:</text><text x="596" y="154">이 글의 이미지는?</text><text x="20" y="76">image encoder</text><text x="20" y="94">(ViT)가 만든 vector</text></g></svg>{{< /diagram >}}

{{< eq tex="\mathcal{L} = -\frac{1}{2n}\sum_{i=1}^{n}\left[\log\frac{e^{s_{ii}/\tau}}{\sum_j e^{s_{ij}/\tau}} + \log\frac{e^{s_{ii}/\tau}}{\sum_j e^{s_{ji}/\tau}}\right]" caption="CLIP의 symmetric cross-entropy loss" >}}
s_{ij} | i번째 이미지와 j번째 글의 cosine similarity.
\tau | temperature. 학습되는 값이며 0.07에서 시작합니다. 작을수록 0.9와 0.8의 차이를 크게 봅니다.
{{< /eq >}}

식은 복잡해 보여도 객관식 문제입니다. 강아지 사진 하나를 놓고 글 n개 가운데 진짜 짝을 고르게 합니다. 첫 번째 항이 이 문제이고, 두 번째 항은 거꾸로 글 하나를 놓고 사진 n장 가운데 짝을 고르는 문제입니다. 정답에 준 확률이 낮을수록 벌점이 커집니다.

이렇게 배우면 분류를 따로 가르치지 않아도 됩니다. 강아지 사진이라는 글과 고양이 사진이라는 글을 이미지와 비교해서 더 가까운 쪽을 고르면 끝입니다.

뒤에 나온 SigLIP은 짝마다 맞는지 아닌지만 따로 물어보게 바꿨습니다. 전체를 한꺼번에 비교하지 않아도 돼서 학습이 간단해졌고, 요즘 모델의 눈으로 많이 쓰입니다.

## 최신 모델의 눈

표의 layer는 층의 수, hidden은 조각 하나를 나타내는 숫자의 개수, patch는 조각 한 변의 pixel 수입니다.

| 모델 | layer | hidden | patch | 합치기 |
|---|---|---|---|---|
| Qwen4-35B-A3B | 27 | 1152 | 16 | 2 × 2 patch → token 1개 |
| Gemma 4 31B | 27 | 1152 | 16 | 3 × 3 patch → token 1개 |
| Kimi K3 (MoonViT-V2) | 27 | 1024 | 14 | 2 × 2 patch → token 1개 |

이웃한 조각을 합쳐서 언어 모델에 넘길 token 수를 줄이는 점이 비슷합니다. Mistral 5도 patch 14에 2 × 2를 합칩니다. 언어 모델에 연결하는 이야기는 [VLM](/foundations/vlm/)에서 이어집니다.

## pixel은 조금씩 바꿀 수 있다

글을 바꿔서 모델을 속이기는 어렵습니다. 단어는 띄엄띄엄 떨어져 있습니다. 고양이라는 단어를 0.1만큼만 바꿀 수는 없고, 바꾸면 아예 다른 단어가 됩니다. [GCG](/papers/gcg/)가 엄청난 계산을 쓰는 이유도 여기에 있습니다. 반면 pixel의 색은 0.001씩도 움직입니다. 어느 쪽으로 바꾸면 모델이 틀리는지 알려 주는 gradient를 따라, 사람 눈에 띄지 않을 만큼만 바꾸면 됩니다.

Qi et al.은 이렇게 만든 이미지 한 장으로 안전 학습을 받은 모델을 무너뜨렸습니다. 이미지를 만들 때 쓰지 않은 다른 유해한 요청까지 따르게 됐습니다. 모델에 눈을 달면 공격할 곳도 함께 늘어납니다.

이미지를 조각으로 자르는 일은 numpy 한 줄로 됩니다.

```python
import numpy as np
img = np.random.rand(224, 224, 3); P = 16; g = 224 // P
patches = img.reshape(g, P, g, P, 3).transpose(0, 2, 1, 3, 4).reshape(g * g, P * P * 3)
print(patches.shape)                                         # (196, 768)
print(np.allclose(patches[g + 2], img[16:32, 32:48].ravel()))  # True: 2행 3열의 patch
```

같은 방법으로 이미지를 만들어 내는 이야기는 [Diffusion](/foundations/diffusion/)에 있습니다.
