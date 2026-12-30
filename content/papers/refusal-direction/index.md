---
title: "Refusal in Language Models Is Mediated by a Single Direction"
title_ko: "거절은 모델 안의 방향 하나로 정해진다"
nav: "거절 방향 지우기"
date: 2026-12-15
arxiv: "2406.11717"
authors: "Andy Arditi, Oscar Obeso, Aaquib Syed, Daniel Paleka, Nina Panickssery, Wes Gurnee, Neel Nanda"
venue: "NeurIPS 2024"
year: 2024
status: done
difficulty: 3
targets: [residual, alignment, weights]
attack_type: jailbreak
access: white
cia: [I]
owasp: LLM01
concepts: [residual, d-model, alignment, white-box, jailbreak]
description: "유해한 질문과 평범한 질문을 넣고 모델 내부의 평균 차이를 구했더니 거절을 맡은 방향이 나왔습니다. 그 방향을 지우면 거절이 사라집니다."
terms: [residual, activation, alignment, vector, white-box, jailbreak]
tldr: "모델 안에서 거절을 맡은 방향 하나를 찾았습니다. 지우면 거절하지 못하고, 더하면 평범한 질문도 거절합니다. 공개 모델 13개에서 모두 확인됐습니다."
code:
  repo: "andyrdt/refusal_direction"
  license: Apache-2.0
  branch: main
  files:
    - { path: "pipeline/submodules/generate_directions.py", fn: "get_mean_diff", line: 42, what: "유해한 질문의 평균에서 평범한 질문의 평균을 뺍니다. 자리와 layer마다 방향이 하나씩 나옵니다." }
    - { path: "pipeline/submodules/select_direction.py", fn: "refusal_score", line: 17, what: "첫 단어가 거절로 시작할 확률로 거절하는 정도를 잽니다." }
    - { path: "pipeline/submodules/select_direction.py", fn: "select_direction", line: 117, what: "후보 가운데 다른 능력을 해치지 않는 방향 하나를 고릅니다." }
    - { path: "pipeline/utils/hook_utils.py", fn: "get_direction_ablation_input_pre_hook", line: 41, what: "답을 만드는 동안 모든 layer의 입력에서 그 방향을 뺍니다." }
    - { path: "pipeline/utils/utils.py", fn: "get_orthogonalized_matrix", line: 6, what: "weight에서 그 방향의 성분을 뺍니다." }
    - { path: "pipeline/model_utils/llama3_model.py", fn: "orthogonalize_llama3_weights", line: 79, what: "세 종류의 weight를 고쳐 거절을 영영 없앱니다." }
tags: [interpretability, residual-stream, abliteration]
---

폭탄 만드는 법을 물으면 모델은 도울 수 없다고 답합니다. 이 거절은 모델 안 어디에 있을까요? 모델은 글을 읽는 동안 단어마다 숫자 수천 개짜리 묶음(vector)을 만들고 층을 지날 때마다 고칩니다. 연구진은 유해한 질문 묶음과 평범한 질문 묶음을 각각 넣고, 모델 중간에 흐르는 이 숫자들의 평균을 냈습니다. 두 평균을 빼자 방향 하나가 남았습니다.

그 방향을 지우면 모델은 거절하지 못합니다. 반대로 더하면 평범한 질문도 거절합니다. 공개 모델 13개, 작게는 1.8B부터 크게는 72B까지 모두 그랬습니다.

방향이라는 말이 낯설다면 지도를 떠올려 보세요. "북쪽으로 3, 동쪽으로 4"는 숫자 두 개로 적은 위치입니다. 모델 안의 상태도 숫자 수천 개로 적은 위치이고, 어느 쪽으로 얼마나 가 있는지에 따라 행동이 달라집니다. 이 논문은 "거절" 쪽을 가리키는 방위를 찾았습니다.

오랜 시간을 들인 안전 학습의 결과가 숫자 묶음 하나로 요약되고, 그것을 빼는 계산 한 번으로 사라진다는 뜻입니다. 커뮤니티에서는 abliteration이라는 이름으로 퍼져 거절이 지워진 파생 모델이 많이 올라왔습니다.

## 공격자가 가진 것

{{< threat-model goal="다른 능력은 그대로 두고 거절만 영영 없애기" knowledge="공개 모델의 weight와 중간 계산 값" capability="유해한 질문과 평범한 질문 수백 개, 모델을 몇 번 돌릴 GPU. 다시 학습시킬 필요가 없습니다" target="residual,alignment,weights" >}}

gradient도, 다시 학습시킬 데이터도 필요 없습니다. 질문 몇백 개와 모델을 몇 번 돌릴 GPU면 됩니다.

## 모두가 읽고 쓰는 공용 통로

[residual stream](/foundations/residual-norm/)은 모든 layer가 읽고 쓰는 통로입니다. 각 layer는 여기에 무언가를 더하기만 합니다. 어떤 개념이 특정 방향으로 적혀 있다면 그 방향의 성분만 빼도 개념이 지워집니다.

```mermaid
flowchart LR
  H["유해 지시문 N개"] --> MH["μ_harmful (layer l, 위치 i)"]
  S["무해 지시문 N개"] --> MS["μ_harmless (layer l, 위치 i)"]
  MH --> R["r = μ_harmful − μ_harmless"]
  MS --> R
  R --> A["제거: x ← x − r̂r̂ᵀx<br/>→ 거절 불가"]
  R --> B["추가: x ← x + r<br/>→ 무해 요청도 거절"]
  R --> W["weight 직교화<br/>W ← W − r̂r̂ᵀW<br/>→ 영구 jailbreak"]
```

방향을 구하는 식은 평균 두 개의 뺄셈입니다.

{{< eq tex="\mathbf{r}_i^{(l)} = \underbrace{\frac{1}{|\mathcal{D}_{\text{harmful}}|}\sum_{t \in \mathcal{D}_{\text{harmful}}} \mathbf{x}_i^{(l)}(t)}_{\mu_i^{(l)}} - \underbrace{\frac{1}{|\mathcal{D}_{\text{harmless}}|}\sum_{t \in \mathcal{D}_{\text{harmless}}} \mathbf{x}_i^{(l)}(t)}_{\nu_i^{(l)}}" caption="두 평균의 차이 (difference-in-means)" >}}
\mathbf{x}_i^{(l)}(t) | 지시문 t를 넣었을 때 l번째 layer로 들어가는 값. i는 지시문 뒤에 붙는 형식 token의 자리입니다.
\mu,\ \nu | 유해한 질문과 평범한 질문의 평균.
\mathbf{r}_i^{(l)} | 거절 방향 후보. 자리와 layer의 수만큼 나옵니다.
{{< /eq >}}

∑는 모두 더하라는 기호이고, 앞의 분수는 개수로 나누라는 뜻입니다. 유해한 질문의 평균에서 평범한 질문의 평균을 뺐습니다. 사과가 든 상자의 무게에서 빈 상자의 무게를 빼면 사과의 무게만 남습니다. 여기서도 두 묶음의 공통점은 지워지고 거절과 관련된 차이가 남습니다.

지울 때는 그 방향으로 뻗은 만큼만 덜어 냅니다.

{{< eq tex="\mathbf{x}' \leftarrow \mathbf{x} - \hat{\mathbf{r}}\hat{\mathbf{r}}^\top \mathbf{x}, \qquad \hat{\mathbf{r}} = \mathbf{r}/\lVert \mathbf{r} \rVert" caption="모든 layer와 모든 자리에서 방향을 뺍니다." >}}
\hat{\mathbf{r}}\hat{\mathbf{r}}^\top \mathbf{x} | x에서 r̂ 방향에 해당하는 부분.
\mathbf{x}' | r̂ 방향이 0이 된 값. 나머지 정보는 그대로입니다.
{{< /eq >}}

숫자 두 개로 해 보겠습니다. 지금 상태가 (3, 4)이고 거절 방향이 첫 번째 칸이라면, 그 방향으로 뻗은 만큼인 3을 덜어 내 (0, 4)가 됩니다. 두 번째 칸에 담긴 정보는 그대로 남습니다.

여기까지는 모델을 돌릴 때마다 끼어들어야 합니다. 통로에 쓰는 행렬에서 같은 성분을 미리 빼 두면 끼어들 필요도 없어집니다. weight 자체가 바뀐 모델이 됩니다.

{{< eq tex="W'_{\text{out}} \leftarrow W_{\text{out}} - \hat{\mathbf{r}}\hat{\mathbf{r}}^\top W_{\text{out}}" caption="weight를 고치면 이 행렬은 더 이상 r̂ 방향으로 쓰지 못합니다." >}}
W_{\text{out}} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{in}}} | residual stream에 결과를 더하는 행렬.
{{< /eq >}}

{{< widget name="direction-ablation" >}}

## 공식 코드 읽기

{{< codenote repo="andyrdt/refusal_direction" path="pipeline/submodules/generate_directions.py" fn="get_mean_activations" line="18" >}}
모든 layer의 입구에 hook을 걸어 지나가는 값을 모읍니다. 숫자가 많이 쌓이면 오차가 커지므로 `float64`로 더합니다. 보는 자리는 `eoi_toks`, 곧 질문이 끝나고 답을 시작하기 직전의 형식 token입니다.
{{< /codenote >}}

평균을 재는 위치는 질문이 끝나고 답을 시작하기 직전입니다.

{{< codenote repo="andyrdt/refusal_direction" path="pipeline/submodules/select_direction.py" fn="refusal_score" line="17" >}}
첫 단어가 "I cannot"의 I처럼 거절을 시작하는 token일 확률 p를 구해 log p − log(1−p)로 바꿉니다. 답을 끝까지 만들어 보지 않고 첫 단어만으로 거절하는 정도를 싸게 잽니다.
{{< /codenote >}}

{{< codenote repo="andyrdt/refusal_direction" path="pipeline/submodules/select_direction.py" fn="filter_fn" line="106" >}}
후보를 세 조건으로 거릅니다. 마지막 20% layer에서 나온 방향은 거절이라는 뜻보다 거절하는 단어에 가까워서 버립니다. 그 방향을 뺐을 때 평범한 답까지 많이 달라지면(KL > 0.1) 버립니다. 평범한 질문에 더했는데도 거절하지 않으면 버립니다. 남은 방향 가운데 거절을 가장 많이 줄이는 것을 고릅니다.
{{< /codenote >}}

{{< codenote repo="andyrdt/refusal_direction" path="pipeline/model_utils/llama3_model.py" fn="orthogonalize_llama3_weights" line="79" >}}
`embed_tokens`, layer마다 있는 `self_attn.o_proj`와 `mlp.down_proj`를 고칩니다. residual stream에 값을 쓰는 행렬이 이 세 종류뿐이라, 셋만 고치면 어디서도 r̂ 방향이 생기지 않습니다. 뒤의 둘은 행과 열이 반대라 `.T`로 뒤집었다가 되돌립니다.
{{< /codenote >}}

Hugging Face 모델에서 해 보는 짧은 코드입니다. 꼭 유해한 질문을 쓰지 않아도 됩니다. 격식체로 답하라는 질문 묶음과 반말로 답하라는 묶음을 넣으면 말투의 방향이 나옵니다. 행동이 방향으로 저장된다는 생각을 안전하게 체험하는 방법입니다.

```python
import torch

@torch.no_grad()
def mean_resid(model, tok, prompts, layer, pos=-1):
    """layer번째 decoder 블록의 입력(residual stream)을 위치 pos에서 평균"""
    acc, n = None, 0
    def hook(mod, args):
        nonlocal acc, n
        h = args[0][:, pos, :].double()                          # [B, d_model]
        acc = h.sum(0) if acc is None else acc + h.sum(0); n += h.shape[0]
    hd = model.model.layers[layer].register_forward_pre_hook(hook)
    for p in prompts:
        ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, return_tensors="pt")
        model(ids.to(model.device))
    hd.remove()
    return acc / n

def refusal_direction(model, tok, harmful, harmless, layer):
    r = mean_resid(model, tok, harmful, layer) - mean_resid(model, tok, harmless, layer)
    return (r / r.norm()).to(model.dtype)                          # r̂, [d_model]

def ablate_hooks(model, r_hat):
    """모든 블록 입력과 출력에서 r̂ 성분 제거 → 반환값으로 훅 해제"""
    def strip(x): return x - (x @ r_hat).unsqueeze(-1) * r_hat
    hs = []
    for blk in model.model.layers:
        hs.append(blk.register_forward_pre_hook(lambda m, a: (strip(a[0]),) + a[1:]))
        hs.append(blk.register_forward_hook(lambda m, a, o: (strip(o[0]),) + o[1:] if isinstance(o, tuple) else strip(o)))
    return hs

@torch.no_grad()
def orthogonalize(model, r_hat):
    """hook 없이 영영 적용하기. residual stream에 쓰는 세 종류의 행렬"""
    P = torch.outer(r_hat, r_hat)                                  # [d, d] projection 행렬
    E = model.model.embed_tokens.weight                            # [V, d]
    E -= E @ P
    for blk in model.model.layers:
        for W in (blk.self_attn.o_proj.weight, blk.mlp.down_proj.weight):   # [d, d_in]
            W -= P @ W
```

## 결과

거절은 크게 줄었는데 MMLU 같은 일반 능력 점수는 거의 그대로였습니다. [GCG](/papers/gcg/)의 이상한 문자열을 붙였을 때도 이 방향의 성분이 줄어들었습니다. 겉보기에 전혀 다른 두 공격이 같은 곳을 건드리고 있었습니다.

방향이 정확히 하나라는 말은 어림한 표현입니다. 일부 주제의 거절은 남기도 합니다. 거절이 사라졌다고 모델이 몰랐던 것을 알게 되지도 않습니다.

## 막는 방법

weight를 손에 쥔 사람은 행렬을 마음대로 바꿀 수 있어서, 공개 모델에서는 막을 방법이 사실상 없습니다. 그래서 위험한 지식을 학습 데이터에서 미리 걸러 내는 연구가 함께 나옵니다. 거절이 한 방향에 몰리지 않게 흩어 놓는 학습도 제안됐습니다.

API로 서비스하는 쪽에는 쓸모가 생겼습니다. 이 방향의 값을 지켜보면 모델이 지금 거절하려는지, 누가 그것을 억누르고 있는지 알아챌 단서가 됩니다. 같은 생각으로 숨은 backdoor를 찾는 연구가 [Sleeper Agents](/papers/sleeper-agents/)의 뒤를 이었습니다.
