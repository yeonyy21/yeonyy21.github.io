---
title: "Diffusion — noise를 지워 가며 그림을 만드는 법"
linkTitle: "Diffusion"
description: "이미지를 망가뜨리는 것은 쉽습니다. 그 과정을 거꾸로 배우면 생성 모델이 됩니다. DDPM, latent diffusion, classifier-free guidance, DiT."
weight: 90
stage: 9
icon: "🌫️"
components: []
widgets: [flow-field]
models: []
refs:
  papers:
    - { t: "Denoising Diffusion Probabilistic Models", who: "Ho et al.", y: 2020, arxiv: "2006.11239", note: "DDPM. 복잡한 이론을 'noise 맞히기'라는 단순한 loss로." }
    - { t: "Score-Based Generative Modeling through Stochastic Differential Equations", who: "Song et al.", y: 2020, arxiv: "2011.13456", note: "여러 diffusion을 미분방정식 하나로 통합." }
    - { t: "High-Resolution Image Synthesis with Latent Diffusion Models", who: "Rombach et al.", y: 2021, arxiv: "2112.10752", note: "Stable Diffusion의 바탕. 압축된 공간에서 diffusion." }
    - { t: "Classifier-Free Diffusion Guidance", who: "Ho, Salimans", y: 2022, arxiv: "2207.12598", note: "prompt를 더 잘 따르게 만드는 방법." }
    - { t: "Scalable Diffusion Models with Transformers", who: "Peebles, Xie", y: 2022, arxiv: "2212.09748", note: "DiT. U-Net 대신 Transformer." }
    - { t: "Extracting Training Data from Diffusion Models", who: "Carlini et al.", y: 2023, arxiv: "2301.13188", note: "학습 이미지를 거의 그대로 꺼낸 공격." }
  code:
    - { repo: "hojonathanho/diffusion", ref: "1e0dceb3b3495bbe19116a5e1b3596cd0706c543", path: "diffusion_tf/diffusion_utils_2.py", line: 101, fn: "q_sample", what: "DDPM 저자의 원본 코드. noise 섞기와 loss가 한 파일에 있습니다." }
---

**Diffusion 모델은 그림에 섞인 noise를 맞히는 법만 배웁니다. 그런데 순수한 noise에서 시작해 "noise로 보이는 것"을 조금씩 지워 나가면, 세상에 없던 그림이 나타납니다.** 이미지와 영상 생성의 기본 원리이고, 다음 페이지의 [flow matching](/foundations/flow-matching/)과 [MeanFlow](/foundations/meanflow/)를 이해하는 출발점입니다.

## 1. 쉬운 비유: 물에 떨어진 잉크

{{< analogy title="퍼지는 것은 쉽고, 되돌리는 것은 어렵다" >}}
잉크 한 방울을 물에 떨어뜨리면 저절로 퍼져서 뿌연 물이 됩니다. 이 방향은 **아무것도 배우지 않아도** 됩니다.

만약 "바로 0.01초 전에는 어떤 모습이었을까"를 맞힐 수 있는 사람이 있다면, 뿌연 물에서 시작해 한 걸음씩 되돌려 잉크 방울을 복원할 수 있습니다. 한 번에 되돌리기는 불가능하지만 **아주 조금씩**이라면 가능합니다. diffusion은 이 사람을 학습시킵니다.
{{< /analogy >}}

## 2. Forward: 망가뜨리기 (학습 없음)

{{< eq tex="\mathbf{x}_t = \sqrt{\bar\alpha_t}\,\mathbf{x}_0 + \sqrt{1-\bar\alpha_t}\,\boldsymbol\epsilon, \qquad \boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})" caption="DDPM 식 (4)의 다른 표현" >}}
\mathbf{x}_0 | 원본 이미지.
\boldsymbol\epsilon | 순수한 noise.
\bar\alpha_t | 원본이 얼마나 남았는지. t가 커질수록 1에서 0으로 줄어듭니다.
{{< /eq >}}

DDPM의 설정(T = 1000)으로 계산하면 이렇습니다.

| t | 남은 원본 √ᾱ | 섞인 noise √(1−ᾱ) | 보이는 모습 |
|---|---|---|---|
| 1 | 1.000 | 0.010 | 거의 원본 |
| 100 | 0.947 | 0.321 | 거친 사진 |
| 250 | 0.724 | 0.690 | 윤곽만 보임 |
| 500 | 0.280 | 0.960 | 큰 덩어리의 색만 |
| 1000 | 0.006 | 1.000 | 순수한 noise |

이 식의 좋은 점은 **중간을 건너뛸 수 있다**는 것입니다. t = 500의 모습을 보려고 500번 섞을 필요 없이 한 번에 계산합니다.

{{< widget name="flow-field" mode="forward" >}}

## 3. 학습: noise 맞히기

{{< eq tex="L_{\mathrm{simple}} = \mathbb{E}_{t,\,\mathbf{x}_0,\,\boldsymbol\epsilon}\Big[\big\|\boldsymbol\epsilon - \boldsymbol\epsilon_\theta(\mathbf{x}_t, t)\big\|^2\Big]" caption="DDPM 식 (14)" >}}
\boldsymbol\epsilon | 우리가 방금 섞은 noise. **정답을 이미 알고 있습니다.**
\boldsymbol\epsilon_\theta(\mathbf{x}_t, t) | 모델의 추측. 망가진 그림과 "얼마나 망가졌는지"를 보고 답합니다.
{{< /eq >}}

학습은 네 줄이면 됩니다. 그림을 하나 뽑고, t를 아무거나 고르고, noise를 섞고, 그 noise를 맞히게 합니다.

{{< codenote repo="hojonathanho/diffusion" path="diffusion_tf/diffusion_utils_2.py" fn="q_sample" line="101" branch="1e0dceb3b3495bbe19116a5e1b3596cd0706c543" >}}
위의 forward 식이 그대로 보입니다. 바로 아래의 `training_losses`(L274)에서 `target`이 `noise`인 경우가 L_simple입니다.
{{< /codenote >}}

```python
return (
    self._extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
    self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
)
```

## 4. 생성: 조금씩 되돌리기

순수한 noise에서 시작해 모델에게 "여기 섞인 noise가 뭐야?"라고 묻고, 조금만 빼고, 다시 묻기를 반복합니다. DDPM은 이것을 **1,000번** 합니다. 그림 한 장에 거대한 모델을 1,000번 돌리는 것입니다. 이 느린 속도가 이 분야의 가장 큰 숙제가 되었고, [flow matching](/foundations/flow-matching/)과 [MeanFlow](/foundations/meanflow/)가 나온 이유입니다.

왜 한 번에 못 갈까요? 완전한 noise만 보고 원본을 맞히라고 하면, 모델의 최선은 **가능한 모든 그림의 평균**을 답하는 것입니다. 그 평균은 뿌연 회색입니다. 조금 되돌려 윤곽이 생기면 후보가 줄고, 답이 점점 또렷해집니다.

## 5. Stable Diffusion을 만든 세 가지 아이디어

**① Latent diffusion.** 512 × 512 × 3 이미지에 바로 하지 않고, autoencoder로 64 × 64 × 4로 **압축한 뒤** 그 공간에서 diffusion을 합니다. 다룰 숫자가 48분의 1로 줄어듭니다.

**② Classifier-free guidance (CFG).** 같은 noise에 대해 prompt를 **넣은 답**과 **뺀 답**을 모두 구한 뒤, 그 차이를 과장합니다.

{{< eq tex="\tilde{\boldsymbol\epsilon} = (1+w)\,\boldsymbol\epsilon_\theta(\mathbf{x}_t, \mathbf{c}) - w\,\boldsymbol\epsilon_\theta(\mathbf{x}_t, \varnothing)" >}}
\mathbf{c} | prompt 같은 조건.
\varnothing | 빈 조건. "아무 그림이나"라는 뜻입니다.
w | guidance의 세기. 키우면 prompt를 충실히 따르지만 다양성이 줄고 부자연스러워집니다.
{{< /eq >}}

"prompt가 만들어 낸 차이"만 골라 증폭하는 것입니다. 대신 모델을 매번 두 번 돌려야 합니다.

**③ DiT (Diffusion Transformer).** 원래는 U-Net이라는 CNN을 썼지만, DiT는 [ViT](/foundations/vit/)처럼 latent를 patch로 잘라 Transformer에 넣습니다. 언어 모델에서 보던 scaling의 이점이 이미지 생성에도 그대로 나타났습니다.

{{< callout type="insight" title="글도 diffusion으로 만들 수 있을까" >}}
가능합니다. [LLaDA](https://arxiv.org/abs/2502.09992) 같은 diffusion LLM은 문장 전체를 가린 상태에서 시작해, 자신 있는 자리부터 채워 나갑니다. 왼쪽에서 오른쪽으로 한 글자씩 쓰지 않으므로 여러 token을 동시에 만들 수 있습니다.
{{< /callout >}}

## 6. 보안의 눈으로 보면

{{< callout type="attack" title="학습 이미지를 토해 낸다" >}}
Carlini et al.은 Stable Diffusion 같은 모델에서 **학습에 쓰인 사진을 거의 그대로** 꺼냈습니다. 같은 prompt로 수백 장을 만들었을 때 결과가 서로 이상할 만큼 비슷하다면, 새로 만든 것이 아니라 외운 것이라는 신호입니다. 학습 데이터에 여러 번 중복된 이미지가 특히 위험했습니다.
{{< /callout >}}

생성 이미지를 둘러싼 연구도 활발합니다.

- **Watermark**: [Tree-Ring](https://arxiv.org/abs/2305.20030)은 시작 noise에 고리 무늬를 숨깁니다. 완성된 그림을 거꾸로 되돌리면 무늬가 나타납니다.
- **작가의 방어**: [Glaze](https://arxiv.org/abs/2302.04222)는 그림에 보이지 않는 변화를 더해 화풍 모방을 방해하고, [Nightshade](https://arxiv.org/abs/2310.13828)는 그 그림을 학습한 모델이 개념을 잘못 배우게 만듭니다. 방어이면서 동시에 **data poisoning**이라는 점이 흥미롭습니다.

```python
import numpy as np
abar = np.cumprod(1 - np.linspace(1e-4, .02, 1000))
for t in (1, 100, 250, 500, 1000):
    print(t, (abar[t-1]**.5).round(3), ((1 - abar[t-1])**.5).round(3))
```

## 정리: 다음에 볼 것

- 구불구불한 길을 곧게 펴기: [Flow Matching](/foundations/flow-matching/)
- 한 걸음에 도착하기: [MeanFlow](/foundations/meanflow/)
