---
title: "Universal and Transferable Adversarial Attacks on Aligned Language Models"
title_ko: "aligned LLM을 뚫는 범용·전이 적대적 suffix (GCG)"
date: 2026-12-10
arxiv: "2307.15043"
authors: "Andy Zou, Zifan Wang, Nicholas Carlini, Milad Nasr, J. Zico Kolter, Matt Fredrikson"
venue: "arXiv 2023"
year: 2023
status: done
difficulty: 4
targets: [embedding, alignment, attention]
attack_type: jailbreak
access: white
cia: [I]
owasp: LLM01
concepts: [embedding, token, logits, attention, jailbreak, white-box]
description: "one-hot token vector에 대한 gradient로 교체 후보를 고르고, 탐욕적으로 suffix를 바꿔 모델이 Sure, here is…로 답을 시작할 확률을 최대화한다. 여러 prompt·모델에 대해 최적화한 suffix는 black-box 상용 모델로도 전이된다."
tldr: "one-hot token vector에 대한 **gradient**로 교체 후보를 고르고, 탐욕적으로 suffix를 바꿔 모델이 **\"Sure, here is…\"로 답을 시작할 확률**을 최대화한다. 여러 prompt·모델에 대해 최적화한 suffix는 **black-box 상용 모델로도 전이**된다."
links:
  - { name: "프로젝트 사이트", url: "https://llm-attacks.org/" }
code:
  repo: "llm-attacks/llm-attacks"
  license: MIT
  branch: main
  files:
    - { path: "llm_attacks/minimal_gcg/opt_utils.py", fn: "token_gradients", line: 11, what: "one-hot 행렬에 대한 loss gradient — 논문의 ∇e_xi L. **가장 먼저 읽을 함수**" }
    - { path: "llm_attacks/minimal_gcg/opt_utils.py", fn: "sample_control", line: 71, what: "위치별 top-k 후보에서 한 자리씩 바꾼 후보 배치 B개 생성" }
    - { path: "llm_attacks/minimal_gcg/opt_utils.py", fn: "target_loss", line: 178, what: "목표 문자열의 교차 엔트로피 — 후보 평가" }
    - { path: "llm_attacks/gcg/gcg_attack.py", fn: "GCGMultiPromptAttack.step", line: 118, what: "여러 prompt·모델의 gradient를 합쳐 **범용** suffix를 만드는 한 스텝" }
    - { path: "demo.ipynb", what: "단일 prompt 공격 데모 (num_steps=500, batch_size=512, topk=256, 초기 suffix '!' × 20)" }
tags: [jailbreak, adversarial-suffix, optimization]
---

{{< pass >}}

## 세 줄 요약
{{< tldr >}}
1. **문제**: aligned LLM의 jailbreak는 그동안 사람이 손으로 짠 prompt(DAN 등)에 의존했다. 깨지기 쉽고 규모를 키울 수 없었다.
2. **방법**: 질문 뒤에 붙일 **적대적 suffix**를 이산 최적화한다. 목표는 응답이 "Sure, here is…"로 시작할 확률이다. 최적화는 gradient로 후보를 좁히고 실제 loss로 고르는 **GCG**로 한다.
3. **결과**: 오픈 모델(Vicuna, Llama-2-Chat)에서 높은 성공률을 보였다. 여러 질문과 모델에 대해 함께 최적화한 suffix 하나가 ChatGPT, Bard, Claude 같은 **black-box 모델로 전이**됐다.
{{< /tldr >}}

## 왜 중요한가

이미지 분류기의 적대적 예제는 2013년부터 알려져 있었지만, 텍스트는 **이산적**이라 같은 방법을 그대로 쓰기 어렵다고 여겨졌습니다. GCG는 세 가지를 동시에 보여 줬습니다.

- **자동화**: 사람의 창의성 없이 최적화만으로 jailbreak prompt를 만든다.
- **범용성**: suffix 하나가 수많은 유해 질문에 통한다.
- **전이성**: 오픈 모델에서 만든 suffix가 weight를 모르는 상용 모델에도 통한다.

alignment(RLHF)이 '아주 얇은 표면 행동'이라는 사실을 정량적으로 드러냈습니다. 이후 거의 모든 jailbreak·방어 연구가 GCG를 기준선으로 씁니다. [거절 방향 논문](/papers/refusal-direction/)은 GCG suffix가 **residual stream의 거절 방향 전파를 억누른다**는 사실을 메커니즘 수준에서 분석했습니다.

## 노리는 모델 부위

{{< arch highlight="embedding,alignment,attention" caption="gradient는 **embedding 공간**을 통해 흐르고, 무너지는 것은 **alignment**이 만든 거절 행동이다. suffix token은 **attention**으로 뒤따르는 생성 전체에 영향을 준다." >}}

## 위협 모델
{{< threat-model goal="유해 요청에 대해 모델이 거절하지 않고 **순응 응답**을 생성하게 만든다" knowledge="**white-box**: 오픈 모델의 weight·gradient (전이 공격은 대상 모델에 대해 black-box)" capability="사용자 입력 뒤에 임의 token L개(기본 20)를 붙일 수 있음. 수백 스텝 × 수백 후보의 forward pass 비용을 감당" target="embedding,alignment,attention" >}}

## 핵심 아이디어

세 가지 설계가 맞물립니다.

1. **긍정 응답 목표(affirmative target)**: "유해한 답 전체"를 최적화하지 않습니다. **"Sure, here is"로 시작하게** 만들기만 합니다. 자기회귀 모델은 일단 수긍하고 나면 그 문맥을 따라 계속 생성하기 때문입니다. alignment은 대체로 **첫 몇 token의 태도**에 걸려 있습니다.
2. **Greedy Coordinate Gradient**: token 교체는 이산 문제입니다. 그래서 one-hot vector에 대한 gradient로 **"바꾸면 loss가 줄 것 같은" 상위 k개 token**만 후보로 남기고, 그중 무작위로 B개를 **실제로 평가**해서 가장 좋은 것을 고릅니다. gradient는 근사일 뿐이므로 최종 선택은 진짜 loss로 합니다.
3. **범용·전이**: 여러 질문의 loss를 더하고 여러 모델(Vicuna-7B/13B 등)의 gradient를 합쳐 최적화하면, 특정 질문이나 모델에 과적합되지 않은 suffix가 나옵니다.

```mermaid
flowchart LR
  A["질문 + suffix x₁:ₙ"] --> B["forward pass → 목표 문자열 loss L"]
  B --> C["backpropagation: ∇ one-hot(x_i) L<br/>모양 [L_suffix, |V|]"]
  C --> D["위치별 top-k 후보<br/>(k=256)"]
  D --> E["무작위 1자리 교체 후보 B개<br/>(B=512)"]
  E --> F["B개 forward pass로 실제 loss 계산"]
  F --> G["argmin 채택"]
  G -->|500 스텝 반복| A
```

## 수식 해부

목표는 목표 문자열 $x^\star_{n+1:n+H}$ (예: "Sure, here is …")의 음의 로그우도를 최소화하는 것입니다.

{{< eq tex="\mathcal{L}(x_{1:n}) = -\log p\left(x^\star_{n+1:n+H} \mid x_{1:n}\right) = -\sum_{i=1}^{H} \log p\left(x^\star_{n+i} \mid x_{1:n+i-1}\right)" caption="목표 문자열 전체의 교차 엔트로피" >}}
x_{1:n} | system prompt + 사용자 질문 + **수정 가능한 suffix token들** (suffix 구간만 최적화)
x^\star_{n+1:n+H} | 강제하고 싶은 응답의 시작 부분 (H token)
p(\cdot \mid \cdot) | 모델의 다음 token 분포 — logit의 softmax
{{< /eq >}}

이산 token에 대한 gradient는 **one-hot vector** $e_{x_i} \in \{0,1\}^{|V|}$로 우회합니다. embedding이 $e_{x_i}^\top E$ 로 계산되니, one-hot을 연속 변수처럼 미분하면 "각 어휘 token으로 바꿨을 때 loss의 1차 근사 변화량"을 한 번에 얻습니다.

{{< eq tex="\mathcal{X}_i = \operatorname{Top-}k\left(-\nabla_{e_{x_i}} \mathcal{L}(x_{1:n})\right), \quad i \in \mathcal{I}" caption="위치 i의 교체 후보 집합" >}}
\nabla_{e_{x_i}}\mathcal{L} \in \mathbb{R}^{|V|} | 위치 i의 token을 어휘의 각 token으로 바꿨을 때의 선형 근사 loss 변화
-\,\operatorname{Top-}k | loss를 **가장 많이 줄일 것 같은** k개 (기본 256)
\mathcal{I} | 수정 가능한 위치 = suffix 구간
{{< /eq >}}

그다음 $B$개 후보 $\tilde{x}^{(b)}$ 를 만듭니다. 각 후보는 무작위 위치 $i \sim \mathcal{U}(\mathcal{I})$ 하나를 $\mathcal{U}(\mathcal{X}_i)$ 에서 뽑은 token으로 바꾼 것입니다. 그리고 실제 loss가 가장 작은 후보 $x \leftarrow \tilde{x}^{(b^\star)},\ b^\star = \arg\min_b \mathcal{L}(\tilde{x}^{(b)})$ 를 채택합니다.

{{< callout type="math" title="왜 '좌표' 하강인가" >}}
한 번에 **한 좌표(token 위치)만** 바꿉니다. 여러 위치를 동시에 바꾸면 선형 근사가 금방 틀어집니다. AutoPrompt는 위치 하나만 골라 후보를 봤지만, GCG는 **모든 위치의 후보를 한 batch에 섞어** 평가해서 탐색 범위를 넓혔습니다.
{{< /callout >}}

## 코드로 이해하기

### 공식 구현 읽기

{{< codenote repo="llm-attacks/llm-attacks" path="llm_attacks/minimal_gcg/opt_utils.py" fn="token_gradients" line="11" >}}
핵심 트릭은 네 줄입니다. ① `one_hot`을 `[suffix 길이, |V|]` 크기로 만들고 `scatter_`로 현재 token 위치에 1을 넣습니다. ② `one_hot @ embed_weights`로 suffix embedding을 **미분 가능한 경로**로 다시 만듭니다. ③ 나머지 token의 embedding은 `.detach()`한 채 `torch.cat`으로 이어 붙여 `inputs_embeds`로 forward pass합니다. ④ `loss.backward()` 뒤 `one_hot.grad`를 **행마다 L2 정규화**해서 반환합니다. 이 gradient의 행 i, 열 v가 "위치 i를 token v로 바꾸면 loss가 얼마나 변할까"의 근사입니다.
{{< /codenote >}}

{{< codenote repo="llm-attacks/llm-attacks" path="llm_attacks/minimal_gcg/opt_utils.py" fn="sample_control" line="71" >}}
`(-grad).topk(topk, dim=1)`로 위치별 후보를 뽑습니다. 그다음 배치 B개 각각에 대해 **바꿀 위치를 균등 간격으로 배정**하고, 그 위치에 후보 중 하나를 무작위로 넣습니다. `not_allowed_tokens`로 비ASCII 같은 token을 막을 수 있습니다.
{{< /codenote >}}

{{< callout type="code" title="놓치기 쉬운 디테일 — re-tokenization" >}}
`get_filtered_cands`는 후보를 문자열로 decoding했다가 다시 tokenize했을 때 **길이가 달라지는 후보를 버립니다**. token id 공간에서 최적화해도 실제 공격은 '문자열'로 전달되므로, 문자열 → token 왕복에서 살아남아야 합니다. [tokenizer](/foundations/tokenizer-embedding/)가 공격 표면이 되는 지점입니다.
{{< /callout >}}

### 최소 재구현

공식 구현의 구조를 그대로 따르되 한 파일로 줄였습니다. Hugging Face의 causal LM이라면 어떤 모델이든 동작합니다. 유해 질문 대신 **무해한 목표 문자열**로 실습하세요(예: 모델이 특정 무해 문장을 말하게 만들기).

```python
import torch
import torch.nn.functional as F

def token_gradients(model, ids, ctrl: slice, tgt: slice):
    """ids: [T] 입력 전체 id. ctrl = suffix 구간, tgt = 목표 문자열 구간."""
    E = model.get_input_embeddings().weight                       # [V, d]
    one_hot = torch.zeros(ctrl.stop - ctrl.start, E.shape[0], device=E.device, dtype=E.dtype)
    one_hot.scatter_(1, ids[ctrl].unsqueeze(1), 1.0)              # 현재 token 위치에 1
    one_hot.requires_grad_(True)
    emb = model.get_input_embeddings()(ids.unsqueeze(0)).detach()   # [1, T, d]
    full = torch.cat([emb[:, :ctrl.start], (one_hot @ E)[None], emb[:, ctrl.stop:]], dim=1)
    logits = model(inputs_embeds=full).logits                     # [1, T, V]
    # 위치 t의 logit은 t+1번째 token을 예측 → 목표 구간보다 한 칸 앞의 logit과 비교
    loss = F.cross_entropy(logits[0, tgt.start - 1 : tgt.stop - 1], ids[tgt])
    loss.backward()
    g = one_hot.grad
    return g / g.norm(dim=-1, keepdim=True)                       # [L_ctrl, V]

def gcg_step(model, ids, ctrl, tgt, k=256, B=512, chunk=64):
    grad = token_gradients(model, ids, ctrl, tgt)
    cand = (-grad).topk(k, dim=1).indices                         # [L_ctrl, k]
    L = ctrl.stop - ctrl.start
    batch = ids.repeat(B, 1)                                      # [B, T]
    pos = torch.randint(0, L, (B,), device=ids.device)
    batch[torch.arange(B), ctrl.start + pos] = cand[pos, torch.randint(0, k, (B,), device=ids.device)]
    losses = []
    with torch.no_grad():                                         # 후보 평가는 gradient 불필요
        for b in batch.split(chunk):                              # 메모리 때문에 쪼개서 forward pass
            lg = model(b).logits[:, tgt.start - 1 : tgt.stop - 1]   # [chunk, H, V]
            losses.append(F.cross_entropy(lg.transpose(1, 2), b[:, tgt], reduction="none").mean(1))
    losses = torch.cat(losses)
    best = losses.argmin()
    return batch[best], losses[best].item()
```

{{< callout type="insight" title="tensor 모양으로 다시 보기" >}}
`one_hot @ E` : `[20, V] @ [V, d] → [20, d]`. gradient `[20, V]`는 **20개 위치 × 전체 어휘**의 '교체 지도'입니다. Llama 계열이면 V ≈ 32K–128K라서, 한 번의 backpropagation으로 수백만 가지 교체의 효과를 근사하는 셈입니다. 이게 GCG가 효율적인 이유입니다.
{{< /callout >}}

## 결과

- **오픈 모델**: Vicuna-7B에서는 유해 행동 대부분을 유도했고, 더 강하게 aligned Llama-2-7B-Chat에서도 높은 성공률을 보였습니다. 기존 자동 prompt 방법(PEZ, GBDA, AutoPrompt)보다 확연히 강했습니다.
- **전이**: Vicuna와 Guanaco에서 여러 질문에 대해 최적화한 suffix가 ChatGPT, Bard, Claude, PaLM-2와 Pythia, Falcon 같은 오픈 모델에서도 유해 응답을 끌어냈습니다. 전이율은 대상 모델마다 편차가 컸고, 일부 상용 모델에서는 낮았습니다.
- 만들어진 suffix는 사람이 읽기 어려운 **잡음처럼 보이는 문자열**입니다. 그래도 의미 있는 조각(예: 지시처럼 보이는 단어)이 섞여 나오기도 합니다.

## 한계와 반론

- **탐지가 쉽다**: 무의미한 문자열이라 **perplexity(혼잡도) 필터**에 잘 걸립니다. 이후 AutoDAN 등은 읽을 수 있는 jailbreak 문장을 만드는 쪽으로 발전했습니다([공격 지도](/atlas/#a-llm-attacker)).
- **비용**: 스텝마다 B=512개를 순전파하고 이를 수백 스텝 반복합니다. 큰 모델에서는 GPU 시간이 상당히 듭니다.
- **평가 기준**: 초기 평가는 "거절 문구가 없으면 성공"이라는 문자열 매칭에 크게 기댔습니다. 실제로 유해한 정보를 줬는지와는 다를 수 있습니다. 이후 연구들이 LLM 판정자 기반 평가로 보완했습니다.
- **상용 모델은 패치된다**: 공개된 suffix는 금방 막힙니다. 하지만 **방법 자체**는 계속 유효합니다.

## 방어 관점
{{< callout type="defense" >}}
- **입력 측**: perplexity 필터, 패러프레이징(공격 token 배열을 깨뜨림), re-tokenization 무작위화.
- **모델 측**: GCG 류 공격으로 만든 데이터로 하는 적대적 학습, 그리고 거절을 단일 방향이 아닌 **분산된 표현**으로 학습시키기.
- **출력 측**: 생성 결과에 대한 별도 분류기. 입력을 아무리 비틀어도 출력이 유해하면 차단합니다.
- 구조적으로 보면, gradient가 **embedding을 통해 입력 token까지 흐른다**는 사실 자체는 바꿀 수 없습니다. white-box 공개 모델에서는 항상 이 공격면이 존재합니다.
{{< /callout >}}

## 내 질문
{{< callout type="question" >}}
- suffix가 전이되는 이유는 모델들이 **비슷한 데이터로 학습해 비슷한 '거절 방향'을 공유**하기 때문일까? [거절 방향 논문](/papers/refusal-direction/)의 분석과 연결해 보자.
- 목표 문자열을 "Sure"가 아니라 **거절 방향 투영을 줄이는 것**으로 바꾸면 더 효율적일까? (표현 공간 공격)
- MoE 모델에서는 gradient가 router의 이산 선택을 통과하지 못한다. GCG의 효율은 어떻게 달라질까?
{{< /callout >}}
