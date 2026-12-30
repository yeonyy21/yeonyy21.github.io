---
title: "Speculative decoding, 작은 모델이 쓰고 큰 모델이 검토한다"
linkTitle: "Speculative decoding"
description: "답의 품질은 그대로 두고 두세 배 빨라집니다. 결과가 정확히 같은 이유를 단어 세 개짜리 예로 계산하고, 속도에서 내용이 새는 문제도 봅니다."
terms: [token, inference, logits, temperature, side-channel]
weight: 75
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

꼼꼼하지만 느린 팀장이 보고서를 한 단어씩 쓰고 있습니다. 옆에서 손 빠른 신입이 다음 네 단어를 미리 적어 둡니다. 팀장은 네 단어를 한눈에 훑다가 마음에 안 드는 단어가 나오면 거기서 멈춰 직접 고칩니다. 뻔한 문장은 신입도 다 맞히니 팀장은 어려운 곳에만 시간을 씁니다.

LLM에서는 작은 모델이 신입을, 큰 모델이 팀장을 맡습니다. 검토가 쓰기보다 빠른 이유는 [GPU 구조](/foundations/gpu-architecture/)에 있습니다. 글을 쓸 때는 weight를 읽어 오는 시간이 대부분이라, 한 번 읽은 김에 단어 하나를 처리하든 다섯 개를 처리하든 걸리는 시간이 비슷합니다.

{{< fig src="/img/papers/specdec-fig1.webp" cite="Leviathan et al., Fast Inference from Transformers via Speculative Decoding (ICML 2023)" paper="2211.17192" n="Figure 1" license="CC BY 4.0" >}}
한 줄은 큰 모델을 한 번 실행한 결과입니다. 초록색은 작은 모델(6M)의 제안 중 큰 모델(97M)이 수락한 token, 빨간색은 거절한 token, 파란색은 큰 모델이 고친 token입니다. 첫 줄에서는 큰 모델을 한 번만 돌려 token 5개를 만들었습니다.
{{< /fig >}}

## 결과가 똑같은 이유

속도를 얻으려고 품질을 깎는 기술이 많은데, 이 방법은 큰 모델 혼자 쓴 글과 확률적으로 완전히 같은 글을 냅니다. 큰 모델이 단어 x를 고를 확률을 p(x), 작은 모델이 고를 확률을 q(x)라고 하면 규칙은 이렇습니다. 작은 모델이 쓴 글을 draft, 검토하는 큰 모델을 target이라고도 부릅니다.

1. 작은 모델이 q에 따라 단어 x를 뽑습니다.
2. 확률 min(1, p(x)/q(x))로 통과시킵니다.
3. 탈락하면 p에서 q를 뺀 나머지 분포에서 새로 뽑습니다.

2번이 검토입니다. 작은 모델이 A를 70%로 고르는데 큰 모델은 50%만 고른다면, 작은 모델이 A를 너무 자주 내놓는다는 뜻입니다. 그래서 5/7, 약 71%만 통과시킵니다. 거꾸로 큰 모델이 더 좋아하는 단어라면 언제나 통과시킵니다. 모자란 만큼은 3번에서 채웁니다.

{{< eq tex="p'(x) = \frac{\max\big(0,\; p(x) - q(x)\big)}{\sum_{x'} \max\big(0,\; p(x') - q(x')\big)}" >}}
p(x) - q(x) | draft가 target보다 덜 고르는 만큼의 부족분.
\max(0, \cdot) | draft가 이미 너무 많이 고른 token은 0. 다시 뽑힐 필요가 없습니다.
{{< /eq >}}

단어가 A, B, C 셋뿐인 세계에서 계산해 보겠습니다.

| | A | B | C |
|---|---|---|---|
| target p | 0.5 | 0.3 | 0.2 |
| draft q | 0.7 | 0.2 | 0.1 |
| ① 수락되어 나오는 양, min(p, q) | 0.5 | 0.2 | 0.1 |
| ② 거절 후 p′ | 0 | 0.5 | 0.5 |
| 최종 = ① + 0.2 × ② | 0.5 | 0.3 | 0.2 |

통과할 확률은 0.5 + 0.2 + 0.1 = 0.8이고 탈락할 확률은 0.2입니다. 마지막 줄이 p와 정확히 같습니다. 작은 모델이 A를 지나치게 좋아했지만, 떨어뜨리고 다시 뽑는 과정에서 그 치우침이 모두 지워졌습니다. 작은 모델이 아무리 엉터리여도 결과는 바뀌지 않고 느려지기만 합니다.

## 얼마나 빨라질까

{{< eq tex="\mathbb{E}[\#\text{tokens}] = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}, \qquad \text{speedup} = \frac{1 - \alpha^{\gamma+1}}{(1-\alpha)(\gamma c + 1)}" caption="논문 식 (1)과 Theorem 3.8" >}}
\alpha | token 하나가 수락될 확률. 위 예에서는 0.8.
\gamma | 한 번에 쓰는 초안의 길이.
c | draft 모델 1회 실행 시간 ÷ target 모델 1회 실행 시간.
{{< /eq >}}

앞의 예에서 α는 0.8이었습니다. 초안을 네 단어씩 쓴다면 (1 − 0.8⁵) ÷ 0.2 = 3.36이라, 큰 모델을 한 번 돌릴 때마다 평균 3.36단어가 나옵니다. 작은 모델이 큰 모델보다 20배 빠르다면(c = 0.05) 초안을 쓰는 시간까지 넣어도 약 2.8배 빨라집니다.

{{< widget name="spec-decode" >}}

{{< fig src="/img/papers/specdec-alpha.webp" cite="Leviathan et al., Fast Inference from Transformers via Speculative Decoding (ICML 2023)" paper="2211.17192" n="Figure 2" license="CC BY 4.0" size="mid" >}}
α에 따라 target 1회당 나오는 token 수. γ를 아무리 키워도 1/(1 − α)를 넘지 못합니다. 수락률이 결국 모든 것을 정합니다.
{{< /fig >}}

논문은 T5-XXL(11B) 옆에 77M짜리 T5-small을 붙여 영어를 독일어로 옮기는 작업에서 최대 3.4배 빨라졌다고 보고합니다.

## 초안은 누가 쓰나

| 방식 | 초안을 쓰는 주체 | 장단점 |
|---|---|---|
| 작은 모델 | 같은 단어장을 쓰는 소형 모델 | 간단하지만 모델을 하나 더 띄워야 함 |
| EAGLE | 큰 모델이 마지막에 만든 숫자 묶음(hidden feature)을 이어받는 작은 부품 | 통과하는 비율이 높음. 모델마다 따로 학습해야 함 |
| MTP head | 모델이 학습 때부터 가진 [MTP module](/foundations/mtl-mtp/) | 따로 준비할 것이 없음 |
| n-gram / prompt lookup | 앞의 글에서 똑같은 구절을 찾아 복사 | 공짜. 문서 요약이나 코드 수정에 강함 |
| Tree draft (EAGLE-2) | 갈림길마다 여러 후보를 나무 모양으로 | 한 번의 검토로 여러 경로를 확인 |

DeepSeek-V4-Pro의 model card는 DSpark라는 자체 방식을 권합니다. 초안을 쓰는 weight가 본 모델 파일에 같이 들어 있어서 서버 옵션 하나만 켜면 됩니다. Mistral Large 4에도 DSpark용 draft head가 들어 있습니다.

{{< codenote repo="huggingface/transformers" path="src/transformers/generation/utils.py" fn="_speculative_sampling" line="4487" branch="d21dedb0b9e270a24da1f0df4cc169510b54dd8d" >}}
"unless otherwise stated, the variable names match those in the paper"라는 주석 덕분에 논문과 나란히 놓고 읽기 좋습니다. 첫 번째 거절 위치를 `cumsum`으로 찾는 부분이 깔끔합니다.
{{< /codenote >}}

```python
probability_ratio = p_i / q_i
r_i = torch.rand_like(probability_ratio)
is_accepted = r_i < probability_ratio
n_matches = ((~is_accepted).cumsum(dim=-1) < 1).sum()   # 처음 거절되기 전까지의 개수
```

linear attention을 섞은 모델에서는 조금 까다롭습니다. 초안이 탈락하면 기억을 그 직전으로 되돌려야 하는데, [화이트보드 한 장](/foundations/linear-attention/)에 섞여 버린 내용은 되감지 못합니다. 되돌아갈 지점의 상태를 미리 저장해 둬야 합니다.

## 글이 나오는 리듬에서 내용이 샌다

답의 내용은 그대로지만 나오는 리듬은 달라집니다. 쉬운 구간에서는 단어가 다섯 개씩 쏟아지고 어려운 구간에서는 하나씩 나옵니다. 답은 packet이라는 작은 꾸러미에 담겨 인터넷으로 전송됩니다. 통신이 암호화되어 있으면 꾸러미 속은 보이지 않지만, 크기와 도착하는 간격은 밖에서도 보입니다. 봉투를 뜯지 않아도 두께를 보면 편지가 몇 장인지 짐작이 갑니다.

Wei et al.은 이 패턴만 보고 50개의 prompt 가운데 어떤 것인지 맞혔습니다. temperature 0.3에서 정확도가 방식에 따라 77.6%(EAGLE)에서 100%(REST)였습니다. 찍으면 2%입니다. 연구진은 packet 크기를 일정하게 채우거나 단어를 모아서 보내는 방어를 제안했습니다.

표에서 손으로 한 계산은 이 코드로 확인됩니다.

```python
import numpy as np
p, q = np.array([.5, .3, .2]), np.array([.7, .2, .1])
acc = np.minimum(p, q); rest = np.maximum(p - q, 0); rest /= rest.sum()
print(acc.sum(), rest, acc + (1 - acc.sum()) * rest)   # 0.8 [0 .5 .5] [.5 .3 .2] = p
```

시간을 재서 비밀을 알아내는 공격은 [Prompt Cache Audit](/papers/prompt-cache-audit/)에서도 나옵니다.
