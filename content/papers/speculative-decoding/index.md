---
title: "Fast Inference from Transformers via Speculative Decoding"
title_ko: "Speculative decoding, 출력은 그대로 두고 세 배 빠르게"
nav: "Speculative decoding"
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
description: "작은 모델의 초안을 큰 모델이 한 번에 검토하는 방법을 제안한 논문입니다. 네 줄짜리 증명과 실험을 따라 읽고 실제 구현과 비교합니다."
terms: [speculative, acceptance-rate, inference, temperature, distillation, mtp]
tldr: "작은 모델이 쓴 초안 여러 단어를 큰 모델이 한 번에 검토합니다. 결과의 분포는 수학적으로 똑같고 T5-XXL에서 최대 3.4배 빨라졌습니다."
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

모델을 빠르게 만들려면 보통 무언가를 포기해야 합니다. 작은 모델로 옮기거나 숫자를 짧게 적으면 품질을 조금 잃고, 구조를 바꾸면 다시 학습해야 합니다. 이 논문은 아무것도 포기하지 않았습니다.

출발점은 두 가지 관찰입니다. 어려운 일에도 쉬운 부분이 섞여 있고, 그 부분은 작은 모델도 잘합니다. 그리고 큰 모델은 계산이 아니라 메모리를 읽느라 느립니다. 계산을 조금 더 시켜도 시간이 거의 늘지 않습니다. CPU가 갈림길의 결과를 기다리지 않고 미리 실행해 두는 speculative execution과 같은 생각이고, 이름도 거기서 왔습니다.

{{< fig src="/img/papers/specdec-fig1.webp" cite="Leviathan et al., Fast Inference from Transformers via Speculative Decoding (ICML 2023)" paper="2211.17192" n="Figure 1" license="CC BY 4.0" >}}
한 줄이 큰 모델의 실행 1회입니다. 초록은 수락, 빨강은 거절, 파랑은 수정된 token입니다. 38 token을 만드는 데 큰 모델을 아홉 번만 실행했습니다.
{{< /fig >}}

쉬운 설명과 단어 세 개짜리 손계산은 [기초 글](/foundations/speculative-decoding/)에 있습니다. 여기서는 증명과 실험을 따라갑니다.

## 통과시키는 규칙

모델은 다음 단어를 고를 때 단어마다 확률을 매깁니다. 큰 모델의 확률을 p, 작은 모델의 확률을 q라고 하겠습니다. 작은 모델이 단어 x를 뽑았다고 합시다. 큰 모델이 x를 더 좋아하면(q(x) ≤ p(x)) 무조건 통과시킵니다. 작은 모델이 지나치게 좋아한 단어라면 1 − p(x)/q(x)의 확률로 떨어뜨리고 아래 분포에서 다시 뽑습니다.

작은 모델이 0.5, 큰 모델이 0.4를 준 단어라면 1 − 0.4/0.5 = 0.2, 다섯 번에 한 번꼴로 떨어뜨립니다. 작은 모델이 0.5의 확률로 뽑고 그중 80%가 통과하니 최종 확률은 0.4입니다. 큰 모델이 바라던 값과 같습니다.

{{< eq tex="p'(x) = \mathrm{norm}\big(\max(0,\; p(x) - q(x))\big)" >}}
p(x) | 큰 모델(target)의 분포.
q(x) | 작은 모델(draft)의 분포.
\mathrm{norm} | 합이 1이 되도록 나누기.
{{< /eq >}}

## 네 줄짜리 증명

x가 최종으로 나오는 길은 두 가지입니다. 통과하거나, 떨어진 다음 다시 뽑히거나.

$$P(x) = \underbrace{\min(p(x), q(x))}_{\text{수락}} + \underbrace{(1-\beta)}_{\text{거절 확률}}\cdot\underbrace{\frac{p(x) - \min(p(x), q(x))}{1-\beta}}_{p'(x)} = p(x)$$

β는 통과할 확률입니다. 다시 뽑는 분포의 분모가 떨어질 확률 1 − β와 똑같아서 깔끔하게 지워집니다. 남는 것은 큰 모델의 확률 p(x)뿐입니다.

## 얼마나 빨라지나

{{< eq tex="\mathbb{E}(\#\text{generated tokens}) = \frac{1-\alpha^{\gamma+1}}{1-\alpha}" caption="논문 식 (1)" >}}
\alpha | 수락률 β의 평균. 두 모델이 비슷할수록 1에 가깝습니다.
\gamma | 초안의 길이.
{{< /eq >}}

α는 두 모델의 분포가 겹치는 넓이와 같습니다. 두 모델이 비슷할수록 1에 가까워집니다. α가 0.75이고 초안이 7단어라면 큰 모델을 한 번 돌릴 때마다 평균 3.6단어가 나옵니다. 원래는 한 번에 한 단어였습니다.

{{< widget name="spec-decode" >}}

실제 실험에서는 뜻밖의 결과가 나왔습니다. 큰 모델은 모두 T5-XXL이고, 표의 draft는 초안을 쓰는 작은 모델입니다. argmax는 언제나 확률이 가장 높은 단어를 고른다는 뜻입니다.

| 작업 | draft 모델 | γ | α | 속도 |
|---|---|---|---|---|
| EN→DE (argmax) | T5-small (77M) | 7 | 0.75 | 3.4배 |
| | T5-base | 7 | 0.80 | 2.8배 |
| | T5-large | 7 | 0.82 | 1.7배 |
| CNN/DM 요약 (argmax) | T5-small | 5 | 0.65 | 3.1배 |
| | T5-large | 3 | 0.74 | 2.2배 |

T5-large는 통과율이 가장 높은데 가장 느립니다. 초안을 쓰는 데 시간을 너무 많이 쓰기 때문입니다. T5-small은 덜 정확해도 거의 공짜입니다. 논문은 큰 모델보다 약 100배 작은 모델이 대체로 가장 좋았다고 말합니다. temperature를 1로 올리면 통과율이 0.75에서 0.62로 내려가고 속도도 3.4배에서 2.6배로 줄어듭니다.

## 코드로 읽기

{{< codenote repo="huggingface/transformers" path="src/transformers/generation/utils.py" fn="_speculative_sampling" line="4487" branch="d21dedb0b9e270a24da1f0df4cc169510b54dd8d" >}}
위의 식과 한 줄씩 대응합니다. `p_prime`이 논문의 p′, `gamma`가 γ입니다. 모두 수락되면 큰 모델이 이미 계산해 둔 다음 위치의 분포에서 token 하나를 덤으로 뽑습니다.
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

전체 과정을 흉내 내서 분포가 정말 그대로인지 세어 볼 수도 있습니다.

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

## 지금은 기본 장비

작은 모델을 따로 준비해야 한다는 약점은 뒤에 나온 방법들이 풀었습니다. EAGLE은 큰 모델의 중간 계산을 이어받는 작은 head를 쓰고, MTP는 학습할 때부터 초안용 부품을 함께 만듭니다. DeepSeek-V3와 V4, Qwen4, GLM-5.3, MiniMax-M3, Mistral 5가 모두 이런 부품을 갖추고 나옵니다. 구조는 [MTL과 MTP](/foundations/mtl-mtp/)에 있습니다. 여러 사용자를 한꺼번에 처리할 때는 GPU가 이미 바빠서 이득이 줄어듭니다.

증명은 두 분포를 정확히 계산한다고 가정합니다. 실제 GPU에서는 묶음 크기에 따라 반올림이 조금씩 달라집니다. 안전성 평가를 이 기능 없이 했다면 실제 서비스와 같은 설정으로 한 번 더 확인하는 편이 좋습니다. 통과 패턴이 응답의 리듬으로 새어 나가는 문제는 [기초 글](/foundations/speculative-decoding/) 끝에서 다뤘습니다.
