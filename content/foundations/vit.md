---
title: "Vision Transformer — 이미지를 16×16 단어로 읽기"
linkTitle: "ViT"
description: "이미지를 patch로 잘라 token처럼 다룹니다. ViT의 단순한 아이디어와 CLIP의 contrastive learning, 그리고 이미지로 하는 공격까지."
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

**Vision Transformer(ViT)는 이미지를 작은 정사각형 patch로 자르고, patch 하나를 단어 하나처럼 Transformer에 넣는 모델입니다.** 이미지 전용 장치는 거의 없습니다. 자르고, 펴고, 줄 세우면 나머지는 [Transformer Block](/foundations/transformer-block/)과 똑같습니다. 지금 나오는 multimodal 모델의 "눈"은 대부분 ViT입니다.

## 1. 쉬운 비유: 퍼즐 조각으로 그림 읽기

{{< analogy title="조각마다 번호를 붙이고 서로 비교한다" >}}
그림을 퍼즐 조각으로 나눠 뒤섞지 않고 한 줄로 늘어놓습니다. 조각 하나만 봐서는 "파란 부분"일 뿐이지만, 다른 조각들과 비교하면 "하늘"인지 "바다"인지 알 수 있습니다. 이 비교가 [attention](/foundations/attention/)입니다.

조각을 한 줄로 늘어놓으면 원래 위치를 잊게 되므로, 뒷면에 **번호**를 적어 둡니다. 이것이 position embedding입니다.
{{< /analogy >}}

{{< widget name="vit-patch" >}}

## 2. 224 × 224 이미지를 따라가 보자

{{< eq tex="\mathbf{z}_0 = [\mathbf{x}_{\mathrm{class}};\; \mathbf{x}^1_p\mathbf{E};\; \mathbf{x}^2_p\mathbf{E};\; \cdots;\; \mathbf{x}^N_p\mathbf{E}] + \mathbf{E}_{pos}" caption="ViT 논문 식 (1)" >}}
\mathbf{x}^i_p | i번째 patch를 한 줄로 편 것. 16 × 16 × 3 = 768개의 숫자입니다.
\mathbf{E} | **patch embedding**. 768개의 숫자를 D차원 vector로 바꾸는 linear layer 하나.
\mathbf{x}_{\mathrm{class}} | 이미지 전체를 대표할 학습 가능한 token. BERT의 [CLS]에서 가져왔습니다.
\mathbf{E}_{pos} | 위치 정보. 처음 ViT는 위치마다 vector 하나를 학습했습니다.
{{< /eq >}}

| 단계 | shape (ViT-B/16) |
|---|---|
| 이미지 | 224 × 224 × 3 |
| patch로 자르기 | 196개 × 768 |
| linear projection | 196 × 768 |
| class token 추가 | **197** × 768 |
| Transformer 12 layer | 197 × 768 |
| class token만 꺼내 분류 | 768 → 클래스 수 |

"ViT-B/**16**"의 16이 patch 크기입니다. patch를 반으로 줄이면 token은 4배, attention의 점수표는 **16배**가 됩니다.

텍스트와 다른 점이 하나 더 있습니다. **causal mask가 없습니다.** 이미지에는 앞뒤 순서가 없으므로 모든 patch가 서로를 볼 수 있습니다.

{{< codenote repo="google-research/vision_transformer" path="vit_jax/models_vit.py" fn="VisionTransformer" line="211" branch="64801f1b3b367b3611cc27a3d45cc22870a36fb3" >}}
"자르고, 펴고, linear layer를 곱한다"를 **convolution 한 번**으로 끝냅니다. kernel과 stride가 모두 patch 크기라서 겹치지 않게 한 칸씩 건너뛰며 계산합니다. 주석도 "it's the same"이라고 말합니다.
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

## 3. CNN보다 나을까: inductive bias 이야기

CNN은 "가까운 pixel끼리 관련이 있다", "고양이는 왼쪽에 있든 오른쪽에 있든 고양이다"라는 상식을 구조에 **미리 심어** 두었습니다. 이것을 **inductive bias**라고 합니다. ViT에는 거의 없습니다. 전부 데이터에서 배워야 합니다.

그래서 데이터가 적으면 ViT가 집니다. 하지만 수억 장으로 학습하면 역전합니다. 논문의 표현으로는 "large scale training trumps inductive bias"입니다. 상식을 심어 주는 것보다 많이 보여주는 편이 결국 낫다는, 딥러닝에서 반복되는 교훈입니다.

## 4. CLIP: 이미지와 글을 같은 지도 위에

ViT만으로는 이미지와 글을 연결할 수 없습니다. **CLIP**은 인터넷의 (이미지, 설명) 4억 쌍으로 두 encoder를 함께 학습했습니다. 규칙은 간단합니다. **짝은 가깝게, 짝이 아니면 멀게.**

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

이렇게 배우면 **zero-shot 분류**가 공짜로 됩니다. "강아지 사진", "고양이 사진"이라는 글과 이미지를 비교해 더 가까운 쪽을 고르면 됩니다. 한 번도 분류를 배운 적이 없어도요.

**SigLIP**은 softmax를 없애고 쌍마다 "짝이 맞나?"를 sigmoid로 따로 묻습니다. batch 전체를 비교할 필요가 없어서 학습이 간단해졌고, 요즘 multimodal 모델의 vision encoder에 자주 쓰입니다.

## 5. 2026년 모델의 눈

| 모델 | layer | hidden | patch | 합치기 |
|---|---|---|---|---|
| Qwen4-35B-A3B | 27 | 1152 | 16 | 2 × 2 patch → token 1개 |
| Gemma 4 31B | 27 | 1152 | 16 | 3 × 3 patch → token 1개 |
| Kimi K3 (MoonViT-V2) | 27 | 1024 | 14 | 2 × 2 patch → token 1개 |

이웃한 patch를 합쳐서 언어 모델에 넘길 token 수를 줄이는 것이 공통점입니다. 그 뒤의 이야기는 [VLM](/foundations/vlm/)에서 이어집니다.

{{< callout type="attack" title="pixel은 연속값이라 더 공격하기 쉽다" >}}
글자를 바꾸는 공격은 어렵습니다. token은 띄엄띄엄 떨어져 있어서 "조금만" 바꿀 수 없기 때문입니다([GCG](/papers/gcg/)가 그렇게 많은 계산을 쓰는 이유입니다). 하지만 pixel은 0.001씩 움직일 수 있습니다. gradient를 따라 사람 눈에 안 보일 만큼만 바꾸면 됩니다.

Qi et al.은 이렇게 만든 **이미지 한 장**이 alignment된 모델을 무너뜨려, 최적화할 때 쓰지 않은 다른 유해 지시까지 따르게 만든다는 것을 보였습니다. 눈을 달아 준 순간 공격 표면이 연속 공간으로 넓어진 것입니다.
{{< /callout >}}

```python
import numpy as np
img = np.random.rand(224, 224, 3); P = 16; g = 224 // P
patches = img.reshape(g, P, g, P, 3).transpose(0, 2, 1, 3, 4).reshape(g * g, P * P * 3)
print(patches.shape)                                         # (196, 768)
print(np.allclose(patches[g + 2], img[16:32, 32:48].ravel()))  # True: 2행 3열의 patch
```

## 정리: 다음에 볼 것

- 이 눈을 언어 모델에 연결하기: [VLM](/foundations/vlm/)
- 같은 patch 아이디어로 이미지를 **만들기**: [Diffusion](/foundations/diffusion/)
