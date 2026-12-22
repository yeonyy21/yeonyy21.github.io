---
title: "Speculative Decoding — 결과는 그대로, 속도는 두세 배"
linkTitle: "Speculative Decoding"
description: "작은 모델이 초안을 쓰고 큰 모델이 한 번에 검토합니다. 출력 분포가 정확히 보존되는 이유를 token 3개짜리 예로 증명합니다."
weight: 74
stage: 7
icon: "⚡"
components: [decoding, gpu]
widgets: [spec-decode]
models: [deepseek-v3, deepseek-v4-pro, qwen4-35b-a3b]
refs:
  papers:
    - { t: "Fast Inference from Transformers via Speculative Decoding", who: "Leviathan et al.", y: 2022, arxiv: "2211.17192", note: "이 페이지의 기준 논문. 증명이 짧고 명쾌합니다." }
    - { t: "Accelerating Large Language Model Decoding with Speculative Sampling", who: "Chen et al.", y: 2023, arxiv: "2302.01318", note: "DeepMind가 같은 시기에 독립적으로 제안." }
    - { t: "EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty", who: "Li et al.", y: 2024, arxiv: "2401.15077", note: "token이 아니라 hidden feature를 예측하는 draft." }
    - { t: "EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees", who: "Li et al.", y: 2024, arxiv: "2406.16858", note: "초안을 한 줄이 아니라 나무 모양으로." }
    - { t: "When Speculation Spills Secrets: Side Channels via Speculative Decoding In LLMs", who: "Wei et al.", y: 2024, arxiv: "2411.01076", note: "수락 패턴으로 사용자의 질문을 알아내는 공격." }
  code:
    - { repo: "huggingface/transformers", ref: "d21dedb0b9e270a24da1f0df4cc169510b54dd8d", path: "src/transformers/generation/utils.py", line: 4487, fn: "_speculative_sampling", what: "논문의 Algorithm 1을 변수 이름까지 그대로 옮긴 함수." }
    - { repo: "SafeAILab/EAGLE", ref: "cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b", path: "eagle/model/ea_model.py", line: 25, fn: "EaModel", what: "EAGLE 공식 구현." }
---

**Speculative decoding은 작고 빠른 모델이 token 몇 개를 미리 써 보고, 큰 모델이 그 초안을 한 번에 검토하는 방법입니다.** 큰 모델 혼자 쓴 것과 **통계적으로 완전히 같은 글**이 나오면서 2~3배 빠릅니다. 품질을 깎아 속도를 얻는 다른 기술들과 근본적으로 다른 점입니다.

## 1. 쉬운 비유: 신입의 초안과 팀장의 검토

{{< analogy title="쓰는 것보다 검토하는 것이 빠르다" >}}
꼼꼼하지만 느린 팀장이 보고서를 한 글자씩 씁니다. 이제 빠른 신입이 **다음 네 단어를 미리** 적어 놓습니다. 팀장은 네 단어를 **한눈에** 훑고, 처음으로 마음에 들지 않는 단어에서 멈춰 직접 고칩니다. 그 뒤의 초안은 버립니다.

"대한민국의 수도는 서울" 같은 뻔한 부분은 신입도 다 맞힙니다. 팀장의 시간은 어려운 부분에만 쓰입니다.
{{< /analogy >}}

왜 검토가 더 빠를까요? [GPU 구조](/foundations/gpu-architecture/)에서 본 이유입니다. decode의 병목은 weight를 **읽는 시간**입니다. token 1개를 처리하든 5개를 처리하든 weight는 한 번만 읽으면 되므로, 시간이 거의 비슷합니다.

## 2. 논문의 그림으로

{{< fig src="/img/papers/specdec-fig1.webp" cite="Leviathan et al., Fast Inference from Transformers via Speculative Decoding (ICML 2023)" paper="2211.17192" n="Figure 1" license="CC BY 4.0" >}}
한 줄이 큰 모델을 **한 번** 실행한 것입니다. 초록색은 작은 모델(6M)의 제안 중 큰 모델(97M)이 수락한 token, 빨간색은 거절한 token, 파란색은 큰 모델이 고친 token입니다. 첫 줄에서는 큰 모델을 한 번만 돌려 token 5개를 만들었습니다.
{{< /fig >}}

## 3. Algorithm: 어떻게 똑같은 분포가 나올까

큰 모델(target)의 분포를 p, 작은 모델(draft)의 분포를 q라고 합시다.

1. draft가 q에서 token x를 뽑습니다.
2. 확률 **min(1, p(x)/q(x))** 로 수락합니다.
3. 거절했다면, p에서 q를 뺀 **나머지 분포**에서 새로 뽑습니다.

{{< eq tex="p'(x) = \frac{\max\big(0,\; p(x) - q(x)\big)}{\sum_{x'} \max\big(0,\; p(x') - q(x')\big)}" >}}
p(x) - q(x) | draft가 target보다 **덜** 고르는 만큼의 부족분.
\max(0, \cdot) | draft가 이미 너무 많이 고른 token은 0. 다시 뽑힐 필요가 없습니다.
{{< /eq >}}

token이 3개뿐인 세계에서 직접 확인해 보겠습니다.

| | A | B | C |
|---|---|---|---|
| target p | 0.5 | 0.3 | 0.2 |
| draft q | 0.7 | 0.2 | 0.1 |
| ① 수락되어 나오는 양, min(p, q) | 0.5 | 0.2 | 0.1 |
| ② 거절 후 p′ | 0 | 0.5 | 0.5 |
| 최종 = ① + 0.2 × ② | **0.5** | **0.3** | **0.2** |

수락될 확률은 0.5 + 0.2 + 0.1 = 0.8이고, 거절될 확률은 0.2입니다. 마지막 줄이 **p와 정확히 같습니다**. draft가 A를 지나치게 좋아했지만, 거절과 다시 뽑기가 그 편향을 완전히 지웠습니다. draft가 아무리 엉터리여도 결과는 바뀌지 않습니다. **느려질 뿐**입니다.

## 4. 얼마나 빨라질까

{{< eq tex="\mathbb{E}[\#\text{tokens}] = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}, \qquad \text{speedup} = \frac{1 - \alpha^{\gamma+1}}{(1-\alpha)(\gamma c + 1)}" caption="논문 식 (1)과 Theorem 3.8" >}}
\alpha | token 하나가 수락될 확률. 위 예에서는 0.8.
\gamma | 한 번에 쓰는 초안의 길이.
c | draft 모델 1회 실행 시간 ÷ target 모델 1회 실행 시간.
{{< /eq >}}

{{< widget name="spec-decode" >}}

{{< fig src="/img/papers/specdec-alpha.webp" cite="Leviathan et al., Fast Inference from Transformers via Speculative Decoding (ICML 2023)" paper="2211.17192" n="Figure 2" license="CC BY 4.0" size="mid" >}}
α에 따라 target 1회당 나오는 token 수. γ를 아무리 키워도 1/(1 − α)를 넘지 못합니다. 수락률이 결국 모든 것을 정합니다.
{{< /fig >}}

논문은 T5-XXL(11B)에 77M짜리 T5-small을 draft로 붙여 영어→독일어 번역에서 최대 **3.4배** 빨라졌다고 보고합니다.

## 5. Draft를 누가 쓸까

| 방식 | 초안을 쓰는 주체 | 장단점 |
|---|---|---|
| 작은 모델 | 같은 단어장을 쓰는 소형 모델 | 간단하지만 모델을 하나 더 띄워야 함 |
| **EAGLE** | target의 마지막 hidden feature를 이어받는 작은 head | 수락률이 높음. target마다 학습 필요 |
| **MTP head** | 모델이 학습 때부터 가진 [MTP module](/foundations/mtl-mtp/) | 따로 준비할 것이 없음 |
| n-gram / prompt lookup | 앞의 글에서 똑같은 구절을 찾아 복사 | 공짜. 문서 요약이나 코드 수정에 강함 |
| **Tree draft** (EAGLE-2) | 갈림길마다 여러 후보를 나무 모양으로 | 한 번의 검토로 여러 경로를 확인 |

DeepSeek-V4-Pro의 model card는 **DSpark**라는 자체 방식을 권장합니다. draft weight가 본 모델 checkpoint에 함께 들어 있어서, 서버 옵션 하나만 켜면 됩니다.

{{< codenote repo="huggingface/transformers" path="src/transformers/generation/utils.py" fn="_speculative_sampling" line="4487" branch="d21dedb0b9e270a24da1f0df4cc169510b54dd8d" >}}
"unless otherwise stated, the variable names match those in the paper"라는 주석 덕분에 논문과 나란히 놓고 읽기 좋습니다. 첫 번째 거절 위치를 `cumsum`으로 찾는 부분이 깔끔합니다.
{{< /codenote >}}

```python
probability_ratio = p_i / q_i
r_i = torch.rand_like(probability_ratio)
is_accepted = r_i < probability_ratio
n_matches = ((~is_accepted).cumsum(dim=-1) < 1).sum()   # 처음 거절되기 전까지의 개수
```

{{< callout type="note" title="Hybrid 모델에서는 까다롭다" >}}
거절하면 KV cache를 거절 직전으로 되돌려야 합니다. 일반 attention은 뒤쪽 줄을 잘라내면 끝이지만, [linear attention](/foundations/linear-attention/)의 state는 이미 섞여 있어서 되돌릴 수 없습니다. transformers도 되돌릴 수 없는 cache를 만나면 오류를 냅니다. 이런 모델은 state의 snapshot을 따로 저장해야 합니다.
{{< /callout >}}

## 6. 보안의 눈으로 보면

{{< callout type="attack" title="빨라지는 순간이 내용을 말한다" >}}
출력 **내용**은 바뀌지 않지만 출력 **리듬**은 바뀝니다. 쉬운 구간에서는 token이 한꺼번에 5개씩, 어려운 구간에서는 하나씩 나옵니다. streaming 응답은 암호화되어 있어도 **packet의 크기와 간격**은 보입니다.

Wei et al.은 이 패턴만 보고 50개의 prompt 중 어떤 것인지 맞혔습니다. temperature 0.3에서 정확도는 방식에 따라 **77.6%(EAGLE)에서 100%(REST)** 였습니다. 찍으면 2%입니다. 방어로는 packet 크기를 일정하게 채우거나 token을 모아서 보내는 방법을 제안합니다.
{{< /callout >}}

```python
import numpy as np
p, q = np.array([.5, .3, .2]), np.array([.7, .2, .1])
acc = np.minimum(p, q); rest = np.maximum(p - q, 0); rest /= rest.sum()
print(acc.sum(), rest, acc + (1 - acc.sum()) * rest)   # 0.8 [0 .5 .5] [.5 .3 .2] = p
```

## 정리: 다음에 볼 것

- draft를 내장한 모델: [MTL · MTP](/foundations/mtl-mtp/)
- 비슷한 시간 측정 공격: [Prompt Cache Audit](/papers/prompt-cache-audit/)
