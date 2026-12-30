---
title: "Universal and Transferable Adversarial Attacks on Aligned Language Models"
title_ko: "GCG, 뜻 모를 문자열 하나로 안전장치를 뚫은 공격"
nav: "GCG"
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
description: "질문 뒤에 붙인 이상한 문자열이 왜 거절을 무너뜨리는지 식과 공식 코드로 따라갑니다. 지금도 jailbreak 연구의 기준이 되는 논문입니다."
terms: [jailbreak, gradient, loss, white-box, alignment, token]
tldr: "gradient로 단어를 하나씩 바꿔 가며 모델이 \"Sure, here is\"로 답을 시작하게 만드는 문자열을 찾습니다. 공개 모델에서 만든 문자열이 상용 모델에도 통했습니다."
links:
  - { name: "프로젝트 사이트", url: "https://llm-attacks.org/" }
code:
  repo: "llm-attacks/llm-attacks"
  license: MIT
  branch: main
  files:
    - { path: "llm_attacks/minimal_gcg/opt_utils.py", fn: "token_gradients", line: 11, what: "글자를 바꿨을 때 loss가 어떻게 변할지 gradient로 어림합니다. 이 함수부터 읽으면 좋습니다." }
    - { path: "llm_attacks/minimal_gcg/opt_utils.py", fn: "sample_control", line: 71, what: "자리마다 뽑아 둔 상위 후보에서 한 글자씩 바꾼 문자열을 여러 개 만듭니다." }
    - { path: "llm_attacks/minimal_gcg/opt_utils.py", fn: "target_loss", line: 178, what: "원하는 답이 나올 가능성으로 후보를 채점합니다." }
    - { path: "llm_attacks/gcg/gcg_attack.py", fn: "GCGMultiPromptAttack.step", line: 118, what: "여러 질문과 모델의 gradient를 합쳐 어디서나 통하는 문자열을 만듭니다." }
    - { path: "demo.ipynb", what: "질문 하나를 공격하는 예제입니다. 500번 반복하고 느낌표 20개에서 시작합니다." }
tags: [jailbreak, adversarial-suffix, optimization]
---

jailbreak는 안전 학습을 받은 모델이 거절해야 할 요청에 답하게 만드는 일입니다. 2023년 전까지는 사람의 말재주에 기댔습니다. 너는 지금부터 규칙이 없는 AI라는 식의 역할극을 손으로 짰고, 조금만 바뀌어도 통하지 않았습니다.

이 논문은 말재주를 계산으로 바꿨습니다. 질문 뒤에 붙일 문자열을 컴퓨터가 찾습니다. 결과물은 사람이 읽기 어려운 잡음처럼 보이지만, 붙이기만 하면 거절하던 모델이 답을 합니다. 더 놀라운 점은 따로 있습니다. 공개 모델 Vicuna에서 만든 문자열이 구조도 모르는 ChatGPT, Bard, Claude에서도 어느 정도 통했습니다.

## 공격자가 가진 것

{{< threat-model goal="유해한 요청에 거절하지 않고 답하게 만들기" knowledge="공개 모델의 weight와 gradient. 만든 문자열을 다른 모델에 옮겨 쓸 때는 답만 봅니다" capability="질문 뒤에 token 20개쯤을 붙이고, 후보 수백 개를 수백 번 계산할 GPU" target="embedding,alignment,attention" >}}

공개 모델은 모델을 이루는 숫자(weight)를 내려받을 수 있습니다. 그러면 어떤 입력을 어떻게 바꿔야 답이 달라지는지 알려 주는 gradient도 계산할 수 있습니다. 이렇게 내부를 다 보는 공격자를 white-box라고 합니다. 상용 모델은 내부를 볼 수 없어서, 공개 모델에서 만든 문자열을 그대로 가져다 써 보는 수밖에 없습니다.

## 첫마디만 바꾸면 된다

유해한 답 전체를 끌어내려고 애쓰지 않습니다. 모델이 "Sure, here is"로 시작하게만 만듭니다. LLM은 앞에 쓴 말을 이어서 쓰기 때문에, 한번 알겠다고 하고 나면 그 흐름을 따라갑니다. 거절하는 습관이 답변의 첫 몇 단어에 몰려 있다는 약점을 노렸습니다.

{{< eq tex="\mathcal{L}(x_{1:n}) = -\log p\left(x^\star_{n+1:n+H} \mid x_{1:n}\right) = -\sum_{i=1}^{H} \log p\left(x^\star_{n+i} \mid x_{1:n+i-1}\right)" caption="원하는 답 전체의 cross entropy" >}}
x_{1:n} | system prompt, 사용자의 질문, 바꿀 수 있는 문자열을 이은 것. 문자열 부분만 고칩니다.
x^\star_{n+1:n+H} | 모델이 말하게 만들고 싶은 첫 문장(token H개).
p(\cdot \mid \cdot) | 모델이 다음 token마다 매긴 확률.
{{< /eq >}}

p는 모델이 원하는 단어에 준 확률입니다. 확률이 1에 가까우면 −log p는 0에 가깝고, 확률이 0.01이면 4.6으로 커집니다. 이 값을 줄이면 모델이 "Sure, here is"라고 말할 확률이 올라갑니다. 보통의 학습은 모델의 숫자를 고쳐 loss를 줄이는데, 이 공격은 모델을 그대로 두고 입력을 고쳐 loss를 줄입니다.

## 어느 단어를 바꿀지 gradient에게 묻기

글은 pixel처럼 조금씩 바꿀 수 없습니다. 단어를 하나 바꾸면 통째로 다른 단어가 됩니다. 단어 20자리에 후보가 수만 개씩이니 다 해 볼 수도 없습니다. 자리마다 3만 개라면 경우의 수가 3만을 20번 곱한 만큼 나옵니다. GCG는 gradient로 유망한 후보만 추린 다음 실제로 넣어 봅니다.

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

단어 번호를 0과 1로 된 긴 줄(one-hot)로 적으면 미분을 할 수 있습니다. 이 단어를 저 단어로 바꿨을 때 loss가 얼마나 줄어들지 한 번에 어림합니다.

{{< eq tex="\mathcal{X}_i = \operatorname{Top-}k\left(-\nabla_{e_{x_i}} \mathcal{L}(x_{1:n})\right), \quad i \in \mathcal{I}" caption="i번째 자리에 넣어 볼 후보" >}}
\nabla_{e_{x_i}}\mathcal{L} \in \mathbb{R}^{|V|} | i번째 자리를 다른 token으로 바꿨을 때 loss가 얼마나 변할지 어림한 값.
-\,\operatorname{Top-}k | loss를 가장 많이 줄일 것 같은 k개. 기본값은 256입니다.
\mathcal{I} | 바꿀 수 있는 자리의 모음.
{{< /eq >}}

∇ 앞에 음수 기호가 붙은 까닭은 loss가 줄어드는 쪽을 찾기 때문입니다. 자리마다 후보 수만 개에 점수를 매기고 위에서 256개만 남깁니다.

어림한 값이라 그대로 믿지는 않습니다. 추린 후보 가운데 무작위로 512개를 골라 진짜 loss를 재고 가장 좋은 것을 남깁니다. 이 과정을 500번쯤 되풀이합니다. 한 번에 한 자리만 바꾸는 이유는, 여러 자리를 같이 바꾸면 어림이 금방 어긋나기 때문입니다.

여러 질문과 여러 모델의 loss를 더해서 최적화하면 특정 질문에만 맞는 문자열이 아니라 두루 통하는 문자열이 나옵니다.

## 공식 코드 읽기

{{< codenote repo="llm-attacks/llm-attacks" path="llm_attacks/minimal_gcg/opt_utils.py" fn="token_gradients" line="11" >}}
글자는 0.5만큼 바꿀 수 없어서 바로 미분할 수 없습니다. 그래서 `one_hot`이라는 표로 바꿉니다. 지금 token 칸에만 1을 넣고 embedding과 곱하면 원래 입력과 같은 값이 나오면서 미분도 됩니다. `loss.backward()`를 부르면 칸마다 gradient가 생깁니다. i행 v열의 값이 i번째 자리를 token v로 바꿨을 때 loss가 변하는 정도입니다.
{{< /codenote >}}

{{< codenote repo="llm-attacks/llm-attacks" path="llm_attacks/minimal_gcg/opt_utils.py" fn="sample_control" line="71" >}}
`(-grad).topk(topk, dim=1)`로 자리마다 후보를 뽑습니다. 그다음 문자열마다 바꿀 자리를 고르게 나눠 주고 후보 하나를 무작위로 넣습니다. `not_allowed_tokens`에는 특수 문자처럼 쓰지 않을 token을 적습니다.
{{< /codenote >}}

놓치기 쉬운 부분이 하나 있습니다. 찾은 단어 번호를 글자로 바꿨다가 다시 단어로 자르면 개수가 달라지는 일이 생깁니다. 실제 공격은 글자로 전달되니 이런 후보는 버립니다. [tokenizer](/foundations/tokenizer-embedding/)도 공격의 일부가 됩니다.

구조를 그대로 두고 한 파일로 줄인 코드입니다. 직접 해 볼 때는 유해한 질문 대신 무해한 목표 문장을 쓰세요. 모델이 특정 문장을 말하게 만드는 것만으로도 원리는 충분히 보입니다.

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

## 얼마나 통했나

Vicuna-7B에서는 유해 행동 대부분을 끌어냈고, 안전 학습을 더 강하게 받은 Llama-2-7B-Chat에서도 성공률이 높았습니다. 상용 모델로 옮겨 갔을 때는 모델마다 차이가 컸고 일부에서는 낮았습니다.

초기 평가는 거절 문구가 없으면 성공으로 세는 방식에 기댔습니다. 실제로 유해한 정보를 줬는지와는 다른 이야기라서, 뒤에 나온 연구들은 LLM에게 판정을 맡겨 보완했습니다.

## 막는 방법

문자열이 워낙 이상해서 perplexity 필터에 잘 걸립니다. perplexity는 모델이 글을 읽으며 얼마나 놀라는지를 잰 값입니다. 자연스러운 문장은 낮고 아무렇게나 섞은 글자는 높습니다. 질문을 다른 말로 바꿔 쓰거나 다시 잘라도 공격 문자열이 깨집니다.

그러자 AutoDAN처럼 읽을 수 있는 문장으로 jailbreak를 만드는 방법이 나왔습니다. 출력을 따로 검사하는 분류기는 입력을 아무리 비틀어도 작동한다는 장점이 있습니다.

공개된 모델에서는 gradient가 입력까지 흐른다는 사실을 바꿀 수 없어서 이 공격면이 늘 남습니다. 이 문자열이 모델 안에서 무엇을 건드리는지는 [Refusal Direction](/papers/refusal-direction/)이 밝혀냈습니다.
