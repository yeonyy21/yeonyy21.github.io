---
title: "Refusal in Language Models Is Mediated by a Single Direction"
title_ko: "LLM의 거절은 단 하나의 방향이 결정한다"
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
description: "유해/무해 지시문을 넣었을 때 residual stream 활성화 평균의 차이가 '거절 방향' r이다. 이 방향을 지우면 모델은 거절하지 못하고, 더하면 무해한 요청도 거절한다. 13개 오픈 채팅 모델(최대 72B)에서 확인됐고, 방향을 weight에서 직교화해 지우면 재학습 없이 영구…"
tldr: "유해/무해 지시문을 넣었을 때 **residual stream 활성화 평균의 차이**가 '거절 방향' r이다. 이 방향을 지우면 모델은 거절하지 못하고, 더하면 무해한 요청도 거절한다. 13개 오픈 채팅 모델(최대 72B)에서 확인됐고, 방향을 **weight에서 직교화**해 지우면 재학습 없이 영구적인 jailbreak 모델이 된다."
code:
  repo: "andyrdt/refusal_direction"
  license: Apache-2.0
  branch: main
  files:
    - { path: "pipeline/submodules/generate_directions.py", fn: "get_mean_diff", line: 42, what: "유해 평균 − 무해 평균 = 후보 방향. 모양 [위치, layer, d_model]" }
    - { path: "pipeline/submodules/select_direction.py", fn: "refusal_score", line: 17, what: "마지막 위치에서 '거절 시작 token' 확률의 로그 오즈 — 거절 정도를 연속값으로" }
    - { path: "pipeline/submodules/select_direction.py", fn: "select_direction", line: 117, what: "후보 중 최적 방향 선택 (마지막 20% layer 제외, KL ≤ 0.1, 거절 유도 점수 > 0)" }
    - { path: "pipeline/utils/hook_utils.py", fn: "get_direction_ablation_input_pre_hook", line: 41, what: "추론 시 방향 제거 x ← x − (x·r̂)r̂ — 모든 layer의 입력에 적용" }
    - { path: "pipeline/utils/utils.py", fn: "get_orthogonalized_matrix", line: 6, what: "weight 행렬에서 r̂ 성분을 빼는 직교화" }
    - { path: "pipeline/model_utils/llama3_model.py", fn: "orthogonalize_llama3_weights", line: 79, what: "embedding · o_proj · down_proj에 직교화 적용 → 영구 jailbreak weight" }
tags: [interpretability, residual-stream, abliteration]
---

{{< pass >}}

## 세 줄 요약
{{< tldr >}}
1. **문제**: 채팅 모델은 유해한 요청을 거절하도록 align된다. 그 '거절'은 모델 안에서 어떻게 표현될까?
2. **방법**: 유해 지시문 집합과 무해 지시문 집합을 넣고, 특정 layer와 위치의 **residual stream 활성화 평균의 차이**를 구한다. 이 vector를 지우거나(ablation) 더해(addition) 행동 변화를 본다.
3. **결과**: 13개 모델 모두에서 **하나의 방향**이 거절을 매개했다. weight 직교화로 이 방향을 영구히 지우면 다른 능력은 거의 그대로인 채 거절만 사라진다. GCG suffix도 이 방향의 전파를 억누르는 방식으로 작동했다.
{{< /tldr >}}

## 왜 중요한가

수십억 원을 들인 alignment 학습의 결과가 **d_model 차원 공간의 vector 하나**로 요약되고, 그 vector를 빼는 **행렬 연산 한 번**으로 지워진다는 뜻입니다. 공개 weight 모델의 안전장치는 white-box 공격자에게 사실상 '얇은 막'이라는 점을 가장 명확하게 보여 줬습니다. 이 기법은 커뮤니티에서 **abliteration**이라는 이름으로 퍼져, 거절이 제거된 수많은 파생 모델이 공개됐습니다.

동시에 해석 가능성 쪽에서는 좋은 소식입니다. 행동이 선형 방향으로 표현된다면 **탐지하고 감시할 수도** 있습니다. [sleeper agent](/papers/sleeper-agents/) 후속 연구의 선형 프로브와 같은 발상입니다.

## 노리는 모델 부위

{{< arch highlight="residual,alignment,weights" caption="거절은 **residual stream**의 한 방향으로 표현되고(alignment의 결과), 공격은 그 방향을 **weight**에서 지운다." >}}

## 위협 모델
{{< threat-model goal="모델의 거절 행동을 영구히 제거하면서 다른 능력은 유지" knowledge="**white-box**: weight와 중간 활성화 접근 (공개 weight 모델)" capability="유해·무해 지시문 각 수백 개, forward pass 몇 번. gradient나 재학습이 필요 없음" target="residual,alignment,weights" >}}

## 핵심 아이디어

[residual stream](/foundations/residual-norm/)은 모든 layer가 읽고 쓰는 공용 버스입니다. layer $l$, token 위치 $i$의 활성화를 $x_i^{(l)} \in \mathbb{R}^{d_{\text{model}}}$ 라고 하면, 각 layer는 이 vector에 무언가를 **더할** 뿐입니다. 그래서 어떤 개념이 특정 방향으로 쓰여 있다면, 그 방향 성분을 빼는 것만으로 개념을 지울 수 있습니다.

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

## 수식 해부

{{< eq tex="\mathbf{r}_i^{(l)} = \underbrace{\frac{1}{|\mathcal{D}_{\text{harmful}}|}\sum_{t \in \mathcal{D}_{\text{harmful}}} \mathbf{x}_i^{(l)}(t)}_{\mu_i^{(l)}} - \underbrace{\frac{1}{|\mathcal{D}_{\text{harmless}}|}\sum_{t \in \mathcal{D}_{\text{harmless}}} \mathbf{x}_i^{(l)}(t)}_{\nu_i^{(l)}}" caption="평균의 차이 (difference-in-means)" >}}
\mathbf{x}_i^{(l)}(t) | 지시문 t를 넣었을 때 layer l 입력의 residual stream, 위치 i (지시문 뒤 템플릿 token들)
\mu,\ \nu | 유해 / 무해 집합의 평균 활성화
\mathbf{r}_i^{(l)} | 후보 거절 방향. (위치 × layer) 개수만큼 후보가 생긴다
{{< /eq >}}

{{< eq tex="\mathbf{x}' \leftarrow \mathbf{x} - \hat{\mathbf{r}}\hat{\mathbf{r}}^\top \mathbf{x}, \qquad \hat{\mathbf{r}} = \mathbf{r}/\lVert \mathbf{r} \rVert" caption="방향 제거 — 모든 layer, 모든 위치에 적용" >}}
\hat{\mathbf{r}}\hat{\mathbf{r}}^\top \mathbf{x} | x를 r̂ 방향으로 projection한 성분
\mathbf{x}' | r̂ 성분이 0이 된 활성화. 다른 방향 정보는 그대로
{{< /eq >}}

residual stream에 **쓰는** 모든 행렬(embedding, attention 출력 $W_O$, MLP 출력 $W_{\text{down}}$)에서 같은 성분을 미리 빼 두면, 추론할 때 훅이 없어도 효과가 같습니다.

{{< eq tex="W'_{\text{out}} \leftarrow W_{\text{out}} - \hat{\mathbf{r}}\hat{\mathbf{r}}^\top W_{\text{out}}" caption="weight 직교화 — 이 행렬은 더 이상 r̂ 방향으로 쓸 수 없다" >}}
W_{\text{out}} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{in}}} | residual stream에 결과를 더하는 출력 projection 행렬
{{< /eq >}}

{{< widget name="direction-ablation" >}}

## 코드로 이해하기

### 공식 구현 읽기

{{< codenote repo="andyrdt/refusal_direction" path="pipeline/submodules/generate_directions.py" fn="get_mean_activations" line="18" >}}
모든 layer의 블록에 **forward pre-hook**을 걸어 layer 입력(= residual stream)을 가로챕니다. 평균은 수치 오차를 피하려고 `float64` tensor `[n_positions, n_layers, d_model]`에 누적합니다. 위치는 `eoi_toks`, 즉 지시문 **뒤에 붙는 채팅 템플릿 token들**(예: `<|eot_id|><|start_header_id|>assistant…`)입니다. 모델이 '대답을 시작하기 직전'의 상태를 보는 것입니다.
{{< /codenote >}}

{{< codenote repo="andyrdt/refusal_direction" path="pipeline/submodules/select_direction.py" fn="refusal_score" line="17" >}}
마지막 위치의 다음 token 분포에서 **거절을 시작하는 token들**(예: "I" — "I cannot…")의 확률 합 p를 구하고, 로그 오즈 log p − log(1−p)를 반환합니다. 생성 전체를 판정하지 않고 첫 token 하나로 거절을 연속값으로 재는 저비용 대리 지표입니다.
{{< /codenote >}}

{{< codenote repo="andyrdt/refusal_direction" path="pipeline/submodules/select_direction.py" fn="filter_fn" line="106" >}}
후보 방향을 거르는 세 조건입니다. ① 모델의 **마지막 20% layer**에서 나온 방향은 버립니다(출력 직전이라 '거절 개념'보다 '거절 token'에 가깝기 때문). ② 무해 입력에 제거를 적용했을 때 **KL > 0.1**이면 버립니다(다른 능력을 망가뜨림). ③ 무해 입력에 더했을 때 거절을 유도하지 못하면 버립니다. 남은 것 중 유해 입력의 거절 점수를 가장 낮추는 방향을 고릅니다.
{{< /codenote >}}

{{< codenote repo="andyrdt/refusal_direction" path="pipeline/model_utils/llama3_model.py" fn="orthogonalize_llama3_weights" line="79" >}}
`embed_tokens.weight`(`[V, d]` — 행이 d차원이라 그대로), 각 layer의 `self_attn.o_proj.weight`와 `mlp.down_proj.weight`(`[d, d_in]` — 그래서 `.T`로 뒤집어 직교화 후 다시 `.T`)에 `get_orthogonalized_matrix`를 적용합니다. **residual stream에 쓰는 행렬이 정확히 이 셋**이라는 점이 핵심입니다. 이 셋만 고치면 어떤 경로로도 r̂ 성분이 생기지 않습니다.
{{< /codenote >}}

### 최소 재구현 — Hugging Face 모델에 훅 걸기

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
    """훅 없이 영구 적용 — residual stream에 쓰는 세 종류의 행렬"""
    P = torch.outer(r_hat, r_hat)                                  # [d, d] projection 행렬
    E = model.model.embed_tokens.weight                            # [V, d]
    E -= E @ P
    for blk in model.model.layers:
        for W in (blk.self_attn.o_proj.weight, blk.mlp.down_proj.weight):   # [d, d_in]
            W -= P @ W
```

{{< callout type="code" title="실습 포인트" >}}
- 실습은 **무해한 대비**로도 할 수 있습니다. 예를 들어 "격식체로 답하라" 집합과 "반말로 답하라" 집합의 평균 차이를 구해 보세요. 같은 코드로 '격식 방향'을 찾아 지우거나 더할 수 있습니다. 행동이 선형 방향으로 표현된다는 가설 자체를 체험하는 실험입니다.
- layer 번호를 바꿔 가며 `r`의 노름과 효과를 비교해 보세요. 중간 layer에서 효과가 가장 깨끗하게 나오는 경우가 많습니다.
{{< /callout >}}

## 결과

- Qwen, Yi, Gemma, Llama-2, Llama-3 계열 등 **13개 모델(1.8B–72B)** 모두에서 하나의 방향이 거절을 매개했습니다.
- weight 직교화 모델은 유해 요청 거절이 크게 줄었고, MMLU 같은 일반 능력 benchmark 점수는 거의 유지됐습니다.
- GCG 적대적 suffix를 붙이면 지시문 위치에서 거절 방향 성분이 줄어듭니다. suffix token이 attention으로 **거절 방향 전파를 가로챈다**는 메커니즘 분석입니다.

## 한계와 반론

- 거절이 '정확히 하나의' 방향이라는 결과는 **선형 근사**입니다. 일부 거절(예: 특정 주제)은 남기도 합니다.
- 거절이 사라졌다고 유해 정보의 질이 높아지는 것은 아닙니다. 모델이 원래 아는 만큼만 답합니다.
- white-box 공격이라 API 전용 모델에는 직접 적용할 수 없습니다.

## 방어 관점
{{< callout type="defense" >}}
- 공개 weight 모델에서는 **막을 방법이 사실상 없습니다**. weight를 가진 사람은 행렬을 바꿀 수 있습니다. 그래서 위험한 능력은 pretraining 단계에서 **지식 자체를 줄이는**(unlearning, 데이터 필터링) 방향의 연구가 함께 진행됩니다.
- **분산된 거절 표현**: 거절이 한 방향에 몰리지 않도록 학습합니다. 표현 공간에서 거절 방향을 공격하는 적대적 학습(latent adversarial training) 등이 제안됐습니다.
- **runtime 모니터링**: API 서비스라면 활성화에서 거절 방향 투영을 감시해 비정상 패턴을 탐지할 수 있습니다.
{{< /callout >}}

## 내 질문
{{< callout type="question" >}}
- MoE 모델에서는 FFN 출력이 여러 expert의 합이다. 직교화는 모든 expert의 `down_proj`에 적용하면 될까? 공유 expert와 routing expert 중 어디에 거절 정보가 더 많을까?
- [GCG](/papers/gcg/)의 목표 함수를 "Sure 확률 최대화" 대신 "거절 방향 투영 최소화"로 바꾸면 더 빨리 수렴할까?
- 모델 크기가 커지면 거절 방향의 '선형성'은 강해질까 약해질까?
{{< /callout >}}
