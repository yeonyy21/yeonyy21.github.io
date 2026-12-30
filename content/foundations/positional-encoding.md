---
title: "Positional encoding, RoPE와 YaRN으로 순서를 알려 주는 법"
linkTitle: "위치 정보와 RoPE"
description: "attention은 단어의 순서를 모릅니다. 숫자를 돌려서 위치를 적는 RoPE와, 짧은 글로 배운 모델에게 긴 글을 읽히는 YaRN을 계산하며 봅니다."
terms: [attention, qkv, vector, dot-product, context-window]
weight: 32
stage: 3
icon: "🧭"
components: [attention, context]
widgets: [rope]
models: [llama-3.1-8b, llama-4-scout, deepseek-v4-pro, gemma-4-31b, qwen4-35b-a3b]
refs:
  papers:
    - { t: "RoFormer: Enhanced Transformer with Rotary Position Embedding", who: "Su et al.", y: 2021, arxiv: "2104.09864", note: "RoPE의 원 논문." }
    - { t: "Extending Context Window of Large Language Models via Positional Interpolation", who: "Chen et al.", y: 2023, arxiv: "2306.15595", note: "위치 번호를 압축해 context를 늘리는 PI." }
    - { t: "YaRN: Efficient Context Window Extension of Large Language Models", who: "Peng et al.", y: 2023, arxiv: "2309.00071", note: "Section 3이 PI → NTK-aware → YaRN의 흐름을 정리합니다." }
    - { t: "Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution", who: "Wang et al.", y: 2024, arxiv: "2409.12191", note: "시간·높이·너비를 함께 회전에 넣는 M-RoPE." }
  code:
    - { repo: "huggingface/transformers", ref: "d21dedb0b9e270a24da1f0df4cc169510b54dd8d", path: "src/transformers/models/llama/modeling_llama.py", line: 127, fn: "apply_rotary_pos_emb", what: "RoPE 적용은 실제로 두 줄입니다." }
    - { repo: "huggingface/transformers", ref: "d21dedb0b9e270a24da1f0df4cc169510b54dd8d", path: "src/transformers/modeling_rope_utils.py", line: 368, fn: "_compute_yarn_parameters", what: "YaRN. 같은 파일에 NTK, llama3, proportional 방식도 모여 있습니다." }
---

개가 사람을 물었다와 사람이 개를 물었다는 전혀 다른 말입니다. 그런데 attention은 단어들을 한 주머니에 넣고 섞어 보기 때문에 두 문장을 구별하지 못합니다. 단어가 몇 번째에 있는지는 계산 어디에도 들어가지 않습니다. 순서를 따로 적어 줘야 합니다.

지금 LLM은 대부분 RoPE라는 방법을 씁니다. 단어의 위치만큼 숫자를 회전시키는 방법이고, 회전 속도를 잘 고르면 100만 token짜리 글도 읽습니다.

## 시계 바늘로 자리 적기

자리 번호를 시계로 적는다고 생각해 봅시다. 초침은 빨리 돌아서 바로 옆 칸인지 두 칸 옆인지 잘 구별하지만, 금방 한 바퀴를 돌아 제자리로 옵니다. 시침은 천천히 돌아서 가까운 차이는 안 보이는 대신 아주 먼 거리를 구별합니다. 바늘 여러 개를 함께 보면 가까운 거리와 먼 거리를 모두 읽습니다.

2017년 Transformer 논문이 이 방법을 썼습니다. sin과 cos은 바늘이 돌 때 끝점의 세로와 가로 위치를 알려 주는 함수입니다. 속도가 다른 바늘을 여러 개 두고, 위치마다 바늘 끝의 좌표를 계산해 embedding에 더했습니다.

{{< eq tex="PE_{(pos,2i)} = \sin\!\big(pos/10000^{2i/d_{\text{model}}}\big),\quad PE_{(pos,2i+1)} = \cos\!\big(pos/10000^{2i/d_{\text{model}}}\big)" >}}
pos | token의 위치 번호.
i | 차원 쌍 번호. i가 클수록 천천히 도는 바늘입니다.
{{< /eq >}}

4차원이라면 위치 0은 `[0, 1, 0, 1]`이고 위치 1은 `[0.841, 0.540, 0.010, 1.000]`입니다. 앞의 두 숫자가 초침, 뒤의 두 숫자가 시침입니다.

더하는 방식에는 아쉬운 점이 있습니다. 단어의 뜻과 위치가 한 숫자에 섞여 버리고, 정작 필요한 두 단어 사이의 거리는 바로 드러나지 않습니다.

## RoPE는 더하지 않고 돌린다

RoPE는 embedding을 건드리지 않습니다. attention을 계산하기 직전에 Query와 Key를 위치만큼 돌립니다. 숫자를 두 개씩 짝지으면 평면 위의 화살표가 됩니다. `[1, 0.5]`라면 오른쪽으로 1, 위로 0.5만큼 간 화살표입니다. 세 번째 단어라면 이 화살표를 세 칸만큼, 열 번째 단어라면 열 칸만큼 돌립니다.

{{< eq tex="\langle R(m\theta)\,q,\; R(n\theta)\,k\rangle = \langle R((m-n)\theta)\,q,\; k\rangle" >}}
R(\cdot) | 2차원 회전 행렬.
m, n | query와 key의 위치.
m-n | 상대 거리. 절대 위치가 사라지고 거리만 남습니다.
{{< /eq >}}

왼쪽에서는 두 화살표를 각자의 위치만큼 돌린 뒤 점수를 내고, 오른쪽에서는 하나만 위치의 차이만큼 돌리고 점수를 냅니다. 둘의 결과가 같습니다. 나란히 선 두 사람이 같은 방향으로 똑같이 돌면 둘 사이의 각도는 바뀌지 않습니다. 그래서 점수에는 두 단어 사이의 거리만 남습니다.

직접 넣어 보면 이렇습니다. q = [1, 0.5], k = [0.8, −0.3]이고 한 칸에 30°씩 돌립니다.

| query 위치 m | key 위치 n | 거리 | 내적 |
|---|---|---|---|
| 3 | 1 | 2 | −0.281 |
| 12 | 10 | 2 | −0.281 |
| 5 | 1 | 4 | −0.931 |

3번과 1번, 12번과 10번은 위치가 전혀 다르지만 거리가 2로 같아서 점수도 같습니다. 문장 앞에서 배운 관계를 뒤에서도 그대로 쓰게 됩니다.

{{< widget name="rope" >}}

### 바늘의 속도

i번째 바늘의 속도는 $\theta_i = \theta^{-2i/d}$로 정합니다. 설정 파일의 `rope_theta`가 이 θ이고, 클수록 가장 느린 바늘이 더 느려집니다.

| 설정 | 가장 빠른 바늘 한 바퀴 | 가장 느린 바늘 한 바퀴 |
|---|---|---|
| θ = 10,000, d = 128 | 6.3 token | 약 5.4만 token |
| θ = 500,000, d = 128 (Llama 3.1) | 6.3 token | 약 256만 token |
| θ = 10,000,000, d = 64 (Qwen4) | 6.3 token | 약 3,800만 token |

느린 바늘이 글이 끝나기 전에 한 바퀴를 돌아 버리면 먼 거리를 헷갈립니다. 시침만 봐서는 오전 3시와 오후 3시를 구별하지 못합니다. 그래서 긴 글을 읽는 모델일수록 θ가 큽니다.

## 배운 것보다 긴 글을 읽히려면

4K token으로 배운 모델은 4,000번째 자리까지의 각도만 본 적이 있습니다. 여기에 32K를 넣으면 처음 보는 각도가 나오고, 모델은 엉뚱한 답을 냅니다. 이것을 해결하는 방법이 차례로 나왔습니다.

처음에는 위치 번호를 전부 8분의 1로 줄였습니다(Position Interpolation). 32,000번째 자리를 4,000번째라고 적는 식입니다. 32K가 4K 안에 들어가긴 하지만, 빠른 바늘까지 느려져서 바로 옆 단어를 구별하는 힘이 떨어집니다. 자의 눈금을 통째로 늘려서 1 mm를 읽지 못하게 된 상황입니다.

NTK-aware 방식은 θ를 키워 느린 바늘을 많이, 빠른 바늘을 조금 늦춥니다. YaRN은 바늘을 세 무리로 나눠 다르게 다룹니다. 빠른 바늘은 그대로 두고, 느린 바늘은 늘린 만큼 늦추고, 중간 바늘은 둘 사이로 맞춥니다.

{{< diagram caption="YaRN이 회전 속도를 조절하는 방식. YaRN 논문 Section 3.2의 정의(α = 1, β = 32)를 바탕으로 새로 그렸습니다." >}}<svg viewBox="0 0 720 190" role="img" aria-label="YaRN의 세 구간">
<rect x="20" y="50" width="220" height="70" rx="10" style="fill:var(--c-attn);opacity:.18;stroke:var(--c-attn)"/>
<rect x="250" y="50" width="220" height="70" rx="10" style="fill:var(--c-model);opacity:.18;stroke:var(--c-model)"/>
<rect x="480" y="50" width="220" height="70" rx="10" style="fill:var(--c-paper);opacity:.18;stroke:var(--c-paper)"/>
<g style="fill:var(--primary);font-size:14px;font-weight:700;text-anchor:middle"><text x="130" y="80">빠른 바늘 (고주파)</text><text x="360" y="80">중간</text><text x="590" y="80">느린 바늘 (저주파)</text></g>
<g style="fill:var(--secondary);font-size:12.5px;text-anchor:middle"><text x="130" y="102">그대로 둔다</text><text x="360" y="102">부드럽게 섞는다</text><text x="590" y="102">1/s로 완전히 늦춘다 (= PI)</text><text x="130" y="146">context 안에서 32바퀴 이상</text><text x="360" y="146">1 ~ 32바퀴</text><text x="590" y="146">한 바퀴도 못 도는 바늘</text></g>
<text x="20" y="30" style="fill:var(--secondary);font-size:12.5px">원래 context 길이 L 안에서 도는 바퀴 수</text>
<path d="M30 168H690" style="stroke:var(--border);stroke-width:2"/><path d="M684 163l8 5-8 5" style="fill:none;stroke:var(--border);stroke-width:2"/>
<text x="360" y="184" style="fill:var(--secondary);font-size:12px;text-anchor:middle">파장이 길어지는 방향</text></svg>{{< /diagram >}}

가까운 거리를 재는 바늘은 그대로 두고 먼 거리를 재는 바늘만 늦춥니다. 글이 길어지면 볼 단어가 많아져 시선이 흩어지기 때문에, attention 점수의 크기도 $0.1\ln(s)+1$배로 살짝 보정합니다. s는 길이를 몇 배로 늘렸는지입니다. DeepSeek-V4는 원래 65,536 token이던 길이를 YaRN으로 16배 늘려 1M까지 읽고, 이때 보정값은 약 1.28입니다. Mistral Small 4는 8K에서 1M으로 128배를 늘렸습니다.

## 일부만 돌리거나 아예 돌리지 않거나

요즘 모델은 숫자의 일부만 돌립니다. 돌린 숫자에는 위치가 섞이기 때문에, 위치와 상관없이 뜻만 보고 찾아야 할 때 방해가 됩니다. 그래서 일부는 돌리지 않고 내용만 보고 찾는 데 쓰라고 남겨 둡니다.

| 방식 | 모델 | 내용 |
|---|---|---|
| Partial RoPE | Qwen4 | head_dim 256 중 25%, 즉 64차원만 회전 |
| Partial RoPE | MiniMax-M3 | 128 중 64차원 |
| Decoupled RoPE | DeepSeek-V3, GLM-5.3, Kimi K3 | content용과 별도로 64차원의 RoPE key를 둠 ([MLA](/foundations/mla/)) |
| p-RoPE (Proportional) | Gemma 4 global layer | 25%만 회전하되, 회전 속도는 head 전체 차원 기준으로 계산 |
| iRoPE | Llama 4 | 4개 layer 중 하나는 RoPE가 아예 없는(NoPE) global layer |

partial RoPE와 p-RoPE는 비슷해 보이지만 다릅니다. partial RoPE는 64차원 안에 빠른 바늘부터 느린 바늘까지 모두 넣습니다. p-RoPE는 512차원짜리 시계를 만들어 놓고 빠른 쪽 25%만 쓰고 나머지는 멈춰 둡니다. 코드에서는 지수의 분모가 `head_dim`인지를 보면 구별됩니다.

2026년 12월에 나온 Mistral 5는 한 걸음 더 나가 RoPE를 완전히 뺐습니다. 앞에서부터 차례로 읽는 linear attention이 순서를 알려 준다고 보았습니다. [Mistral 5 해부](/papers/mistral-5/)에서 자세히 다룹니다.

## 사진과 영상에도 위치가 있다

글은 한 줄로 이어지니 위치를 번호 하나로 적습니다. 사진 조각은 위에서 몇 번째, 왼쪽에서 몇 번째인지 두 가지가 필요하고, 영상이라면 몇 초인지도 필요합니다. M-RoPE는 바늘을 세 묶음으로 나눠 시간, 세로, 가로 좌표로 각각 돌립니다. 글자는 세 좌표를 같은 값으로 두어 원래 RoPE와 똑같이 움직입니다.

Qwen2-VL은 바늘 64쌍을 16, 24, 24개씩 잘라 시간, 세로, 가로에 줬습니다. 이러면 시간은 빠른 바늘만, 가로는 느린 바늘만 갖게 됩니다. Qwen4는 시간, 세로, 가로 순서로 하나씩 번갈아 나눠 줘서 세 좌표가 빠른 바늘과 느린 바늘을 골고루 갖습니다.

## 코드로 보기

{{< codenote repo="huggingface/transformers" path="src/transformers/models/llama/modeling_llama.py" fn="apply_rotary_pos_emb" line="127" branch="d21dedb0b9e270a24da1f0df4cc169510b54dd8d" >}}
회전 행렬을 직접 만들지 않고 cos, sin을 원소별로 곱합니다. value에는 RoPE를 쓰지 않는다는 점도 확인하세요.
{{< /codenote >}}

```python
def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)        # (a, b) → (-b, a): 90° 회전

q_embed = (q * cos) + (rotate_half(q) * sin)   # 회전 = cos·원본 + sin·90° 회전본
k_embed = (k * cos) + (rotate_half(k) * sin)
```

아래 코드를 돌리면 위치가 7과 4일 때, 1007과 1004일 때 같은 값이 나옵니다.

```python
import numpy as np
def rope(x, pos, theta=10000.0):               # x: (d,)
    d = len(x); w = theta ** (-np.arange(0, d, 2) / d) * pos
    c, s = np.r_[np.cos(w), np.cos(w)], np.r_[np.sin(w), np.sin(w)]
    return x * c + np.r_[-x[d//2:], x[:d//2]] * s
q, k = np.random.randn(2, 8)
print(rope(q, 7) @ rope(k, 4), rope(q, 1007) @ rope(k, 1004))   # 같은 값
```

RoPE를 늘리면 1M token을 넣을 수는 있습니다. 그 안에서 필요한 내용을 잘 찾아 쓰는지는 다른 문제이고, [Context Window](/foundations/context-window/)에서 다룹니다.
