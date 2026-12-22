---
title: "Fast Inference from Transformers via Speculative Decoding"
title_ko: "출력은 한 글자도 바꾸지 않고 2~3배 빠르게"
date: 2026-12-22
kind: theory
field: "Inference efficiency"
arxiv: "2211.17192"
authors: "Yaniv Leviathan, Matan Kalman, Yossi Matias"
venue: "ICML 2023 (Oral)"
year: 2022
status: done
difficulty: 3
targets: [decoding, gpu]
keywords: ["speculative decoding", "speculative sampling", "draft model", "acceptance rate", "rejection sampling"]
contribution: "작은 모델의 초안을 큰 모델이 한 번에 검증하는 방법과, 출력 분포가 정확히 보존된다는 증명을 제시했습니다. 다시 학습하거나 구조를 바꿀 필요가 없습니다."
models: [deepseek-v3, deepseek-v4-pro, qwen4-35b-a3b]
foundations: [speculative-decoding, decoding-sampling, gpu-architecture, mtl-mtp]
concepts: [speculative, logits, temperature, kv-cache]
description: "Speculative decoding 논문의 알고리즘과 증명, Table 2의 실험을 따라 읽고 transformers의 실제 구현과 나란히 비교합니다."
tldr: "큰 모델이 token을 하나씩 만드는 동안 GPU는 대부분 메모리를 기다립니다. 이 논문은 작은 모델이 쓴 초안 여러 token을 큰 모델이 **한 번에 검증**하게 해서 그 시간을 활용합니다. **결과의 분포는 수학적으로 똑같고**, T5-XXL에서 최대 3.4배 빨라졌습니다."
links:
  - { name: "비슷한 시기의 DeepMind 논문", url: "https://arxiv.org/abs/2302.01318" }
code:
  repo: "huggingface/transformers"
  license: "Apache-2.0"
  branch: "d21dedb0b9e270a24da1f0df4cc169510b54dd8d"
  files:
    - { path: "src/transformers/generation/utils.py", fn: "_speculative_sampling", line: 4487, what: "논문의 Algorithm 1. 변수 이름까지 논문과 맞췄습니다." }
    - { path: "src/transformers/generation/utils.py", fn: "_assisted_decoding", line: 3954, what: "초안 만들기 → 검증 → cache 자르기를 반복하는 바깥쪽 loop." }
    - { path: "src/transformers/generation/candidate_generator.py", fn: "AssistedCandidateGenerator", line: 73, what: "작은 모델로 초안을 만들고 길이를 자동으로 조절하는 class." }
  reimpl: true
tags: [inference, decoding, efficiency]
---

{{< pass >}}

## 세 줄 요약
{{< tldr >}}
1. **문제**: 큰 모델은 token을 하나씩만 만들 수 있고, 그동안 계산 능력은 대부분 놀고 있다.
2. **방법**: 작은 모델이 γ개의 token을 미리 쓰고, 큰 모델이 한 번의 실행으로 모두 검증한다. 확률 비율로 수락하고, 거절하면 **보정된 분포**에서 다시 뽑는다.
3. **결과**: 출력 분포는 그대로이고, T5-XXL 11B에서 번역 최대 **3.4배**, 요약 최대 3.1배 빨라졌다.
{{< /tldr >}}

## 이 논문 이전에는

추론을 빠르게 하려면 무언가를 **포기**해야 했습니다. distillation과 quantization은 품질을 조금 잃고, early exit이나 새로운 구조는 모델을 다시 학습해야 합니다.

논문은 두 가지 관찰에서 출발합니다.

1. 어려운 일에도 **쉬운 부분**이 섞여 있다. 그 부분은 작은 모델도 잘한다.
2. 큰 모델의 병목은 계산이 아니라 **메모리 대역폭**이다. 그러니 계산을 조금 더 시켜도 시간은 거의 늘지 않는다.

CPU가 분기 결과를 기다리지 않고 미리 실행해 두는 **speculative execution**과 같은 발상이고, 이름도 거기에서 왔습니다.

## 핵심 아이디어

{{< fig src="/img/papers/specdec-fig1.webp" cite="Leviathan et al., Fast Inference from Transformers via Speculative Decoding (ICML 2023)" paper="2211.17192" n="Figure 1" license="CC BY 4.0" >}}
한 줄이 큰 모델의 실행 1회입니다. 초록은 수락, 빨강은 거절, 파랑은 수정된 token입니다. 38 token을 만드는 데 큰 모델을 아홉 번만 실행했습니다.
{{< /fig >}}

쉬운 설명과 token 3개짜리 손계산은 [Speculative Decoding 기초](/foundations/speculative-decoding/)에 있습니다. 여기서는 논문의 순서대로 증명과 분석을 따라갑니다.

## 방법 — 논문 따라 읽기

### Section 2.3 — Speculative Sampling

x를 q(x)에서 뽑은 뒤

- q(x) ≤ p(x)이면 **항상** 수락합니다.
- q(x) > p(x)이면 1 − p(x)/q(x)의 확률로 거절하고, p′에서 다시 뽑습니다.

{{< eq tex="p'(x) = \mathrm{norm}\big(\max(0,\; p(x) - q(x))\big)" >}}
p(x) | 큰 모델(target)의 분포.
q(x) | 작은 모델(draft)의 분포.
\mathrm{norm} | 합이 1이 되도록 나누기.
{{< /eq >}}

### Appendix A.1 — 왜 정확히 p가 되는가

증명은 네 줄입니다. x가 최종으로 나오는 길은 두 가지, **수락되거나 거절 후 다시 뽑히거나**입니다.

$$P(x) = \underbrace{\min(p(x), q(x))}_{\text{수락}} + \underbrace{(1-\beta)}_{\text{거절 확률}}\cdot\underbrace{\frac{p(x) - \min(p(x), q(x))}{1-\beta}}_{p'(x)} = p(x)$$

여기서 β = Σ min(p(x), q(x))는 수락될 확률입니다. p′의 분모가 마침 거절 확률 1 − β와 똑같아서 **깔끔하게 지워집니다**. 이 우연 같은 필연이 논문의 핵심입니다.

### Section 3 — 얼마나 빨라지나

{{< eq tex="\mathbb{E}(\#\text{generated tokens}) = \frac{1-\alpha^{\gamma+1}}{1-\alpha}" caption="논문 식 (1)" >}}
\alpha | 수락률 β의 평균. 두 모델이 비슷할수록 1에 가깝습니다.
\gamma | 초안의 길이.
{{< /eq >}}

α는 두 분포의 거리로도 쓸 수 있습니다. 논문은 α = 1 − E[D(p, q)]임을 보입니다. D는 겹치지 않는 부분의 넓이입니다. "**수락률은 두 모델이 겹치는 정도**"라고 기억하면 됩니다.

{{< widget name="spec-decode" >}}

## 실험 결과

Table 2에서 T5-XXL(11B)의 결과입니다. 어떤 draft가 가장 빨랐을까요?

| 작업 | draft 모델 | γ | α | 속도 |
|---|---|---|---|---|
| EN→DE (argmax) | **T5-small (77M)** | 7 | 0.75 | **3.4배** |
| | T5-base | 7 | 0.80 | 2.8배 |
| | T5-large | 7 | 0.82 | 1.7배 |
| CNN/DM 요약 (argmax) | **T5-small** | 5 | 0.65 | **3.1배** |
| | T5-large | 3 | 0.74 | 2.2배 |

{{< callout type="insight" title="가장 똑똑한 비서가 최고의 비서는 아니다" >}}
T5-large는 수락률이 가장 높지만 가장 느립니다. 초안을 쓰는 시간(c = 0.11)이 너무 길기 때문입니다. T5-small은 덜 정확하지만 거의 공짜(c = 0.02)입니다. 논문은 target보다 **약 100배 작은** 모델이 대체로 가장 좋았다고 말합니다.
{{< /callout >}}

temperature를 1로 올리면 α가 낮아지고(0.75 → 0.62) 속도 이득도 줄어듭니다(3.4배 → 2.6배). 무작위성이 커질수록 맞히기 어려워지기 때문입니다.

## 코드로 읽기

{{< codenote repo="huggingface/transformers" path="src/transformers/generation/utils.py" fn="_speculative_sampling" line="4487" branch="d21dedb0b9e270a24da1f0df4cc169510b54dd8d" >}}
위의 식과 한 줄씩 대응합니다. `p_prime`이 논문의 p′, `gamma`가 γ입니다. 모두 수락되면 큰 모델이 이미 계산해 둔 **다음 위치의 분포**에서 token 하나를 덤으로 뽑습니다.
{{< /codenote >}}

```python
gamma = candidate_logits.shape[1]
p_n_plus_1 = p[:, n_matches, :]
if n_matches < gamma:
    q_n_plus_1 = q[:, n_matches, :]
    p_prime = torch.clamp((p_n_plus_1 - q_n_plus_1), min=0)
    # … 정규화 …
else:
    p_prime = p_n_plus_1
t = torch.multinomial(p_prime, num_samples=1).squeeze(1)[None, :]
```

전체 과정을 10줄로 흉내 내서 분포가 보존되는지 실험할 수 있습니다.

```python
import numpy as np
rng = np.random.default_rng(0)
p, q = np.array([.5, .3, .2]), np.array([.7, .2, .1])
res = np.maximum(p - q, 0); res /= res.sum()
def one():
    x = rng.choice(3, p=q)
    return x if rng.random() < p[x] / q[x] else rng.choice(3, p=res)
print(np.bincount([one() for _ in range(50000)]) / 50000)   # [0.5 0.3 0.2] 근처
```

## 한계와 이후 연구

- **draft 모델이 따로 필요합니다.** EAGLE은 큰 모델의 hidden feature를 이어 쓰는 작은 head로, MTP는 학습 때부터 함께 만든 module로 이 문제를 풉니다.
- **batch가 크면 이득이 줄어듭니다.** 여러 사용자를 한꺼번에 처리하면 GPU가 이미 바쁘기 때문입니다.
- **새로운 정보 유출 통로가 됩니다.** 수락 패턴이 응답의 리듬에 나타나는 문제는 [기초 페이지](/foundations/speculative-decoding/)의 마지막에서 다룹니다.

## 2026년 모델에서의 흔적

이제는 **초안 생성기를 함께 배포하는 것이 기본**입니다. DeepSeek-V3와 V4, Qwen4, GLM-5.3, MiniMax-M3가 모두 MTP module을 포함하고, DeepSeek-V4-Pro의 model card는 DSpark라는 방식을 서버 옵션 한 줄로 켜도록 안내합니다. [MTL · MTP](/foundations/mtl-mtp/)에서 그 구조를 볼 수 있습니다.

## 남은 질문

{{< callout type="question" title="정말로 '똑같은' 출력일까" >}}
증명은 두 분포를 **정확히** 계산할 수 있다고 가정합니다. 실제 GPU에서는 batch 크기에 따라 반올림이 조금씩 달라집니다. 안전성 평가를 speculative decoding 없이 했다면, 켠 상태로 다시 할 필요가 있을까요?
{{< /callout >}}
