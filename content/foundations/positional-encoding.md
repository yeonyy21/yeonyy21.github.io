---
title: "Positional Encoding — sinusoidal에서 RoPE, YaRN, M-RoPE까지"
linkTitle: "Positional Encoding · RoPE"
description: "Attention은 순서를 모릅니다. 회전으로 위치를 심는 RoPE와, 이를 1M context까지 늘리는 방법을 계산하며 이해합니다."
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

**Attention은 순서를 모르는 연산이라서, 위치 정보를 따로 넣어야 합니다. 지금의 표준은 query와 key를 위치만큼 회전시키는 RoPE입니다.** 1M context 모델이 가능해진 이유 중 하나도 이 회전 속도를 정교하게 조절하는 기술입니다.

## 1. 쉬운 비유: 시계 바늘

먼저 문제부터 봅시다. attention은 key들의 **집합**에서 가중 평균을 냅니다. "개가 사람을 물었다"와 "사람이 개를 물었다"를 token만 같게 섞어 놓으면, 위치 정보가 없는 attention은 둘을 구분하지 못합니다.

{{< analogy title="시침·분침·초침으로 시각 적기" >}}
위치 번호를 시계로 적는다고 생각해 봅시다. 초침은 빨리 돌고 시침은 천천히 돕니다.

- **빨리 도는 바늘**은 "바로 옆인지, 두 칸 옆인지"를 잘 구분하지만 금방 한 바퀴를 돌아 헷갈립니다.
- **천천히 도는 바늘**은 가까운 차이는 못 보지만 "아주 멀다"는 것은 압니다.

여러 바늘을 함께 보면 가까운 거리와 먼 거리를 모두 알 수 있습니다. sinusoidal encoding도, RoPE도 이 아이디어입니다.
{{< /analogy >}}

## 2. 원 논문의 방식: 더하기

{{< eq tex="PE_{(pos,2i)} = \sin\!\big(pos/10000^{2i/d_{\text{model}}}\big),\quad PE_{(pos,2i+1)} = \cos\!\big(pos/10000^{2i/d_{\text{model}}}\big)" >}}
pos | token의 위치 번호.
i | 차원 쌍 번호. i가 클수록 천천히 도는 바늘입니다.
{{< /eq >}}

d = 4라면 위치 0은 `[0, 1, 0, 1]`, 위치 1은 `[0.841, 0.540, 0.010, 1.000]`입니다. 앞 두 숫자는 크게, 뒤 두 숫자는 거의 안 변합니다. 이 vector를 embedding에 **더해서** 모델에 넣습니다.

단점은 의미와 위치가 한 vector에 섞인다는 것, 그리고 모델이 필요로 하는 **상대적인 거리**가 직접 드러나지 않는다는 것입니다.

## 3. RoPE: 더하지 말고 돌리기

RoPE는 embedding은 그대로 두고, attention 직전에 **q와 k를 위치만큼 회전**시킵니다. 차원을 두 개씩 짝지어 2차원 평면의 화살표로 봅니다.

{{< eq tex="\langle R(m\theta)\,q,\; R(n\theta)\,k\rangle = \langle R((m-n)\theta)\,q,\; k\rangle" >}}
R(\cdot) | 2차원 회전 행렬.
m, n | query와 key의 위치.
m-n | **상대 거리**. 절대 위치가 사라지고 거리만 남습니다.
{{< /eq >}}

숫자로 확인해 보겠습니다. q = [1, 0.5], k = [0.8, −0.3], 한 칸에 30°씩 돌립니다.

| query 위치 m | key 위치 n | 거리 | 내적 |
|---|---|---|---|
| 3 | 1 | 2 | **−0.281** |
| 12 | 10 | 2 | **−0.281** |
| 5 | 1 | 4 | −0.931 |

문장의 앞에 있든 뒤에 있든 **거리가 2면 점수가 같습니다.** 이것이 RoPE가 거의 모든 LLM에 쓰이는 이유입니다.

{{< widget name="rope" >}}

### 바늘의 속도 정하기: θ

i번째 쌍의 회전 속도는 $\theta_i = \theta^{-2i/d}$입니다. `rope_theta`가 클수록 가장 느린 바늘이 더 느려집니다.

| 설정 | 가장 빠른 바늘 한 바퀴 | 가장 느린 바늘 한 바퀴 |
|---|---|---|
| θ = 10,000, d = 128 | 6.3 token | 약 5.4만 token |
| θ = 500,000, d = 128 (Llama 3.1) | 6.3 token | 약 256만 token |
| θ = 10,000,000, d = 64 (Qwen4) | 6.3 token | 약 3,800만 token |

긴 context를 지원하는 모델일수록 θ가 큰 이유가 보입니다. 가장 느린 바늘은 context 전체에서 한 바퀴를 돌지 않는 편이 좋습니다.

## 4. 학습보다 긴 context로 늘리기

4K로 학습한 모델에 32K를 넣으면 한 번도 본 적 없는 회전 각도가 나옵니다. 해결책은 세 단계로 발전했습니다.

1. **Position Interpolation (PI)**: 위치 번호를 전부 1/8로 줄여 32K를 4K 안에 욱여넣습니다. 간단하지만 **빠른 바늘까지 느려져서** 바로 옆 token을 구분하는 능력이 떨어집니다.
2. **NTK-aware**: θ를 키워서 느린 바늘은 많이, 빠른 바늘은 조금만 늦춥니다.
3. **YaRN**: 바늘을 세 부류로 나눕니다.

{{< diagram caption="YaRN이 회전 속도를 조절하는 방식. YaRN 논문 Section 3.2의 정의(α = 1, β = 32)를 바탕으로 새로 그렸습니다." >}}<svg viewBox="0 0 720 190" role="img" aria-label="YaRN의 세 구간">
<rect x="20" y="50" width="220" height="70" rx="10" style="fill:var(--c-attn);opacity:.18;stroke:var(--c-attn)"/>
<rect x="250" y="50" width="220" height="70" rx="10" style="fill:var(--c-model);opacity:.18;stroke:var(--c-model)"/>
<rect x="480" y="50" width="220" height="70" rx="10" style="fill:var(--c-paper);opacity:.18;stroke:var(--c-paper)"/>
<g style="fill:var(--primary);font-size:14px;font-weight:700;text-anchor:middle"><text x="130" y="80">빠른 바늘 (고주파)</text><text x="360" y="80">중간</text><text x="590" y="80">느린 바늘 (저주파)</text></g>
<g style="fill:var(--secondary);font-size:12.5px;text-anchor:middle"><text x="130" y="102">그대로 둔다</text><text x="360" y="102">부드럽게 섞는다</text><text x="590" y="102">1/s로 완전히 늦춘다 (= PI)</text><text x="130" y="146">context 안에서 32바퀴 이상</text><text x="360" y="146">1 ~ 32바퀴</text><text x="590" y="146">한 바퀴도 못 도는 바늘</text></g>
<text x="20" y="30" style="fill:var(--secondary);font-size:12.5px">기준: 원래 context 길이 L 안에서 몇 바퀴 도는가</text>
<path d="M30 168H690" style="stroke:var(--border);stroke-width:2"/><path d="M684 163l8 5-8 5" style="fill:none;stroke:var(--border);stroke-width:2"/>
<text x="360" y="184" style="fill:var(--secondary);font-size:12px;text-anchor:middle">파장이 길어지는 방향</text></svg>{{< /diagram >}}

가까운 거리를 재는 바늘은 건드리지 않고, 먼 거리를 재는 바늘만 늦추는 것이 핵심입니다. 여기에 softmax temperature 보정, 즉 $0.1\ln(s)+1$ 배율을 더합니다. DeepSeek-V4는 원래 길이 65,536에서 16배(s = 16)를 YaRN으로 늘려 1M context를 지원합니다. 이때 배율은 약 1.28입니다.

## 5. 일부만 돌리기, 아예 안 돌리기

최신 모델은 head의 **일부 차원만** 회전시킵니다. 위치와 무관하게 "내용"만으로 찾는 공간을 남겨 두는 것입니다.

| 방식 | 모델 | 내용 |
|---|---|---|
| Partial RoPE | Qwen4 | head_dim 256 중 25%, 즉 64차원만 회전 |
| Partial RoPE | MiniMax-M3 | 128 중 64차원 |
| Decoupled RoPE | DeepSeek-V3, GLM-5.3, Kimi K3 | content용과 별도로 64차원의 RoPE key를 둠 ([MLA](/foundations/mla/)) |
| **p-RoPE** (Proportional) | Gemma 4 global layer | 25%만 회전하되, 회전 속도는 **head 전체 차원 기준**으로 계산 |
| **iRoPE** | Llama 4 | 4개 layer 중 하나는 RoPE가 아예 없는(NoPE) global layer |

partial RoPE와 p-RoPE는 비슷해 보이지만 다릅니다. partial RoPE는 64차원 안에서 빠른 바늘부터 느린 바늘까지 전부 배치합니다. p-RoPE는 512차원짜리 시계를 만든 다음 **빠른 쪽 25%만** 쓰고 나머지 바늘은 멈춰 둡니다. 코드에서 보면 지수의 분모가 `head_dim`이라는 점, 나머지를 0으로 채운다는 점이 그 차이입니다.

## 6. M-RoPE: 이미지와 영상의 위치

이미지 patch의 위치는 번호 하나가 아니라 **(시간, 높이, 너비)** 세 개입니다. M-RoPE는 바늘을 세 묶음으로 나눠 각각 다른 좌표로 돌립니다. text token은 세 좌표가 모두 같아서 원래 RoPE와 똑같아집니다.

- **Qwen2-VL**: 바늘 64쌍을 [16, 24, 24]로 나눠 시간·높이·너비에 **연속으로** 배정합니다. 그러면 시간은 빠른 바늘만, 너비는 느린 바늘만 갖게 됩니다.
- **Qwen4**: 32쌍을 [11, 11, 10]으로 나누되 T, H, W, T, H, W…로 **번갈아** 배정합니다(interleaved). 세 좌표 모두 빠른 바늘과 느린 바늘을 골고루 갖습니다.

## 7. 코드로 확인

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

```python
import numpy as np
def rope(x, pos, theta=10000.0):               # x: (d,)
    d = len(x); w = theta ** (-np.arange(0, d, 2) / d) * pos
    c, s = np.r_[np.cos(w), np.cos(w)], np.r_[np.sin(w), np.sin(w)]
    return x * c + np.r_[-x[d//2:], x[:d//2]] * s
q, k = np.random.randn(2, 8)
print(rope(q, 7) @ rope(k, 4), rope(q, 1007) @ rope(k, 1004))   # 같은 값
```

{{< callout type="insight" title="긴 context는 '지원'과 '활용'이 다르다" >}}
RoPE를 늘리면 1M token을 **넣을 수는** 있지만, 그 안의 정보를 잘 찾아 쓰는지는 별개입니다. [Context Window](/foundations/context-window/)에서 이 차이를 다룹니다.
{{< /callout >}}

## 정리: 다음에 볼 것

- RoPE가 KV 압축과 충돌하는 지점: [MLA](/foundations/mla/)
- 이미지 patch는 어떻게 token이 되나: [ViT](/foundations/vit/), [VLM](/foundations/vlm/)
