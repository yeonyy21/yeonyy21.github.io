---
title: "Diffusion, 노이즈를 지워 가며 그림 만들기"
linkTitle: "Diffusion"
description: "그림을 망가뜨리는 과정을 거꾸로 배우면 그림을 만드는 모델이 됩니다. DDPM의 식과 코드, Stable Diffusion을 만든 아이디어를 차례로 봅니다."
terms: [loss, vector, vit, embedding, data-poisoning]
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

잉크 한 방울을 물에 떨어뜨리면 저절로 퍼져 뿌연 물이 됩니다. 거꾸로 되돌리기는 어렵습니다. 그런데 0.01초 전에 어떤 모습이었는지를 잘 맞히는 사람이 있다면, 조금씩 되돌려서 처음의 잉크 방울까지 돌아갈 수 있습니다.

diffusion 모델이 이 사람입니다. 그림에 섞인 noise를 맞히는 법만 배운 다음, 순수한 noise에서 출발해 noise로 보이는 것을 조금씩 지워 갑니다. 그러면 세상에 없던 그림이 나타납니다.

## 망가뜨리기

noise는 아무 뜻 없는 무작위 숫자입니다. 신호가 끊긴 옛날 텔레비전의 지지직거리는 화면을 떠올리면 됩니다. pixel마다 무작위 숫자를 조금씩 더하면 그림이 망가집니다. 이 일에는 학습이 필요 없습니다.

{{< eq tex="\mathbf{x}_t = \sqrt{\bar\alpha_t}\,\mathbf{x}_0 + \sqrt{1-\bar\alpha_t}\,\boldsymbol\epsilon, \qquad \boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})" caption="DDPM 식 (4)의 다른 표현" >}}
\mathbf{x}_0 | 원본 이미지.
\boldsymbol\epsilon | 순수한 noise.
\bar\alpha_t | 원본이 얼마나 남았는지. t가 커질수록 1에서 0으로 줄어듭니다.
{{< /eq >}}

원본에 0.8을 곱하고 noise에 0.6을 곱해 더하는 식입니다. 원본의 비중을 줄인 만큼 noise의 비중을 늘립니다. 두 비중을 제곱해서 더하면 언제나 1이라(0.64 + 0.36) 그림 전체의 밝기 폭이 일정하게 유지됩니다.

DDPM의 설정(T = 1000)으로 계산하면 이렇습니다.

| t | 남은 원본 √ᾱ | 섞인 noise √(1−ᾱ) | 보이는 모습 |
|---|---|---|---|
| 1 | 1.000 | 0.010 | 거의 원본 |
| 100 | 0.947 | 0.321 | 거친 사진 |
| 250 | 0.724 | 0.690 | 윤곽만 보임 |
| 500 | 0.280 | 0.960 | 큰 덩어리의 색만 |
| 1000 | 0.006 | 1.000 | 순수한 noise |

이 식 덕분에 중간 과정을 건너뜁니다. t = 500의 모습을 보려고 500번 섞지 않고 한 번에 계산합니다.

{{< widget name="flow-field" mode="forward" >}}

## 섞인 noise 맞히기

{{< eq tex="L_{\mathrm{simple}} = \mathbb{E}_{t,\,\mathbf{x}_0,\,\boldsymbol\epsilon}\Big[\big\|\boldsymbol\epsilon - \boldsymbol\epsilon_\theta(\mathbf{x}_t, t)\big\|^2\Big]" caption="DDPM 식 (14)" >}}
\boldsymbol\epsilon | 우리가 방금 섞은 noise. 정답을 이미 알고 있습니다.
\boldsymbol\epsilon_\theta(\mathbf{x}_t, t) | 모델의 추측. 망가진 그림과 "얼마나 망가졌는지"를 보고 답합니다.
{{< /eq >}}

세로줄 두 개로 감싼 부분은 정답과 추측이 얼마나 떨어져 있는지를 뜻하고, 앞의 $\mathbb{E}$는 여러 그림과 여러 t에 대해 평균을 낸다는 뜻입니다. 줄이면 "섞은 noise와 맞힌 noise의 차이를 제곱해서 평균 낸다"입니다.

그림을 하나 뽑고, t를 아무거나 고르고, noise를 섞고, 그 noise를 맞히게 합니다. 섞은 noise를 우리가 알고 있으니 정답지는 공짜로 생깁니다.

{{< codenote repo="hojonathanho/diffusion" path="diffusion_tf/diffusion_utils_2.py" fn="q_sample" line="101" branch="1e0dceb3b3495bbe19116a5e1b3596cd0706c543" >}}
위의 forward 식이 그대로 보입니다. 바로 아래의 `training_losses`(L274)에서 `target`이 `noise`인 경우가 L_simple입니다.
{{< /codenote >}}

```python
return (
    self._extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
    self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
)
```

## 조금씩 되돌리기

생성할 때는 순수한 noise에서 시작합니다. 여기 섞인 noise가 무엇인지 모델에게 묻고, 조금 빼고, 다시 묻기를 되풀이합니다. DDPM은 1,000번 반복합니다. 그림 한 장에 큰 모델을 1,000번 돌리니 느립니다. [flow matching](/foundations/flow-matching/)과 [MeanFlow](/foundations/meanflow/)가 이 속도를 줄이려고 나왔습니다.

한 번에 가지 못하는 이유가 있습니다. noise만 보고 원본을 맞히라고 하면 모델은 가능한 모든 그림의 평균을 답합니다. 그 평균은 뿌연 회색입니다. 조금 되돌려 윤곽이 생기면 후보가 줄고, 답이 점점 또렷해집니다.

## Stable Diffusion이 더한 것

512 × 512 × 3짜리 이미지에는 숫자가 78만 개 들어 있습니다. Stable Diffusion은 이것을 바로 다루지 않고 64 × 64 × 4, 약 1만 6천 개로 줄인 공간에서 diffusion을 합니다. 다룰 숫자가 48분의 1로 줄어듭니다. 줄이고 되돌리는 일은 따로 학습한 압축 모델이 맡습니다. 줄인 공간을 latent라고 불러서 이 방법이 latent diffusion입니다.

prompt를 더 잘 따르게 하는 요령도 있습니다. 같은 noise에 대해 prompt를 넣은 답과 뺀 답을 모두 구하고 둘의 차이를 키웁니다. prompt를 넣은 답이 0.5이고 뺀 답이 0.3이라면 0.2가 prompt의 영향입니다. 이 차이를 두 배 더해 0.9로 만듭니다. classifier-free guidance(CFG)라고 부릅니다. 매번 모델을 두 번 돌려야 한다는 값을 치릅니다.

{{< eq tex="\tilde{\boldsymbol\epsilon} = (1+w)\,\boldsymbol\epsilon_\theta(\mathbf{x}_t, \mathbf{c}) - w\,\boldsymbol\epsilon_\theta(\mathbf{x}_t, \varnothing)" >}}
\mathbf{c} | prompt 같은 조건.
\varnothing | 빈 조건. "아무 그림이나"라는 뜻입니다.
w | guidance의 세기. 키우면 prompt를 충실히 따르지만 다양성이 줄고 부자연스러워집니다.
{{< /eq >}}

원래는 U-Net이라는 CNN을 썼습니다. 이미지를 점점 작게 줄이며 큰 모양을 보고, 다시 키우며 세부를 채우는 신경망입니다. DiT는 이것을 [ViT](/foundations/vit/)처럼 줄인 이미지를 조각내 Transformer에 넣는 방식으로 바꿨습니다. 모델을 키울수록 좋아지는 성질이 이미지 생성에서도 나타났습니다.

글도 diffusion으로 씁니다. [LLaDA](https://arxiv.org/abs/2502.09992)는 문장 전체를 가린 상태에서 시작해 자신 있는 자리부터 채웁니다.

## 외운 사진을 토해 낸다

Carlini et al.은 Stable Diffusion 같은 모델에서 학습에 쓰인 사진을 거의 그대로 꺼냈습니다. 같은 prompt로 수백 장을 만들었는데 결과가 이상할 만큼 서로 비슷하다면, 새로 그리지 않고 외운 사진을 꺼냈다고 봅니다. 학습 데이터에 여러 번 들어간 이미지가 특히 위험했습니다.

만들어진 이미지를 가려내거나 작가를 지키는 연구도 활발합니다. [Tree-Ring](https://arxiv.org/abs/2305.20030)은 시작 noise에 고리 무늬를 숨겨 두고, 완성된 그림을 거꾸로 되돌려 무늬를 확인합니다. [Glaze](https://arxiv.org/abs/2302.04222)는 그림에 보이지 않는 변화를 더해 화풍 흉내를 방해합니다. [Nightshade](https://arxiv.org/abs/2310.13828)는 그 그림을 학습한 모델이 개념을 잘못 배우게 만듭니다. 학습 데이터에 독을 타는 data poisoning을 작가의 방어로 쓴 예입니다.

표의 숫자는 이 코드로 나옵니다.

```python
import numpy as np
abar = np.cumprod(1 - np.linspace(1e-4, .02, 1000))
for t in (1, 100, 250, 500, 1000):
    print(t, (abar[t-1]**.5).round(3), ((1 - abar[t-1])**.5).round(3))
```
