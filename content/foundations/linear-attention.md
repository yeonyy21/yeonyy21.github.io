---
title: "Linear Attention — Mamba, Gated DeltaNet, KDA와 hybrid 모델"
linkTitle: "Linear Attention · SSM"
description: "KV cache 대신 고정 크기 메모리 하나로. linear attention이 왜 잊어버리는지, delta rule과 gate가 어떻게 고쳤는지 숫자로 따라갑니다."
weight: 43
stage: 4
icon: "♾️"
components: [attention, kv-cache]
widgets: [linear-attention]
models: [qwen4-35b-a3b, kimi-k3]
refs:
  papers:
    - { t: "Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention", who: "Katharopoulos et al.", y: 2020, arxiv: "2006.16236", note: "softmax를 빼면 attention이 RNN이 된다는 발견." }
    - { t: "Linear Transformers Are Secretly Fast Weight Programmers", who: "Schlag et al.", y: 2021, arxiv: "2102.11174", note: "linear attention을 '메모리에 쓰기'로 해석하고 delta rule을 도입." }
    - { t: "Mamba: Linear-Time Sequence Modeling with Selective State Spaces", who: "Gu, Dao", y: 2023, arxiv: "2312.00752", note: "입력에 따라 기억할지 정하는 selective SSM." }
    - { t: "Gated Delta Networks: Improving Mamba2 with Delta Rule", who: "Yang et al.", y: 2024, arxiv: "2412.06464", notepage: "/papers/gated-deltanet/", note: "Qwen4가 쓰는 Gated DeltaNet." }
    - { t: "Kimi Linear: An Expressive, Efficient Attention Architecture", who: "Kimi Team", y: 2025, arxiv: "2510.26692", note: "KDA와 3:1 hybrid. Section 2.2의 정리가 특히 좋습니다." }
  code:
    - { repo: "huggingface/transformers", ref: "d21dedb0b9e270a24da1f0df4cc169510b54dd8d", path: "src/transformers/models/qwen4_moe/modeling_qwen4_moe.py", line: 380, fn: "torch_recurrent_gated_delta_rule", what: "Gated delta rule을 for문으로 쓴 버전. 수식과 일대일로 대응됩니다." }
    - { repo: "fla-org/flash-linear-attention", ref: "7b7d446077bf1ee715a46f138ba6123e1304802e", path: "fla/ops/gated_delta_rule/naive.py", line: 13, fn: "naive_recurrent_gated_delta_rule", what: "논문 저자들의 linear attention 라이브러리." }
---

**Linear attention은 지나간 token을 하나씩 저장하는 대신, 크기가 고정된 행렬 하나에 계속 덮어쓰며 기억합니다.** context가 1천이든 1백만이든 메모리도 속도도 똑같습니다. 오랫동안 "빠르지만 성능이 떨어진다"는 평가를 받았지만, **delta rule과 gate**가 들어오면서 달라졌습니다. Qwen4는 layer의 75%, Kimi K3는 74%가 linear attention입니다.

## 1. 쉬운 비유: 회의록 대신 화이트보드

{{< analogy title="무한히 길어지는 회의록 vs 크기가 정해진 화이트보드" >}}
[KV cache](/foundations/kv-cache/)는 발언마다 한 줄씩 늘어나는 회의록입니다. 완벽하지만 끝없이 길어집니다.

Linear attention은 **화이트보드 하나**입니다. 새 내용이 나오면 같은 보드에 적습니다. 보드 크기는 그대로지만 문제가 생깁니다.

1. **그냥 겹쳐 쓰기** → 글씨가 뒤엉켜 못 읽습니다. *(초기 linear attention)*
2. **같은 항목은 지우고 고쳐 쓰기** → 훨씬 낫습니다. *(DeltaNet)*
3. **주제가 바뀌면 보드를 닦기** → 더 낫습니다. *(Gated DeltaNet)*
{{< /analogy >}}

## 2. softmax를 빼면 무슨 일이 생기나

attention에서 softmax를 떼어내면 행렬 곱의 순서를 바꿀 수 있습니다.

$$\underbrace{(QK^\top)}_{n\times n}V \;=\; Q\underbrace{(K^\top V)}_{d\times d}$$

왼쪽은 n × n 표를 만들지만 오른쪽은 **d × d 행렬 하나**면 됩니다. n이 100만이어도 상관없습니다. 이 행렬을 token마다 갱신하는 식으로 쓰면 RNN과 똑같아집니다.

{{< eq tex="\mathbf{S}_t = \mathbf{S}_{t-1} + \boldsymbol{k}_t\boldsymbol{v}_t^\top, \qquad \boldsymbol{o}_t = \mathbf{S}_t^\top \boldsymbol{q}_t" caption="Linear attention (Kimi Linear 논문의 notation)" >}}
\mathbf{S}_t \in \mathbb{R}^{d_k\times d_v} | **state**. 지금까지의 모든 (key, value) 쌍을 더해 놓은 화이트보드.
\boldsymbol{k}_t\boldsymbol{v}_t^\top | "k를 찾으면 v가 나오게" 하는 기록 한 건. rank-1 행렬입니다.
\boldsymbol{o}_t | 읽기. query와 비슷한 key로 저장한 value가 나옵니다.
{{< /eq >}}

## 3. 문제와 해결을 숫자로

value가 숫자 하나인 아주 작은 예로 보겠습니다. "수도 → 3"을 기억했다가, "수도 → 5"로 **정정**하는 상황입니다. key는 [1, 0]입니다.

| 순서 | 그냥 더하기 | delta rule |
|---|---|---|
| "수도 = 3" 저장 | S = [3, 0] | S = [3, 0] |
| "수도 = 5"로 정정 | S = [**8**, 0] | S = [**5**, 0] |
| "수도?" 하고 읽기 | **8** (틀림) | **5** (맞음) |

그냥 더하면 옛 값과 새 값이 합쳐집니다. **delta rule**은 쓰기 전에 먼저 읽어 보고, **차이만큼만** 고칩니다.

{{< eq tex="\mathbf{S}_t = \mathbf{S}_{t-1} + \beta_t\, \boldsymbol{k}_t\big(\boldsymbol{v}_t - \mathbf{S}_{t-1}^\top\boldsymbol{k}_t\big)^\top = (\mathbf{I} - \beta_t\boldsymbol{k}_t\boldsymbol{k}_t^\top)\mathbf{S}_{t-1} + \beta_t\boldsymbol{k}_t\boldsymbol{v}_t^\top" caption="DeltaNet" >}}
\mathbf{S}_{t-1}^\top\boldsymbol{k}_t | 이 key로 지금 읽으면 나오는 옛 값.
\boldsymbol{v}_t - \mathbf{S}_{t-1}^\top\boldsymbol{k}_t | **오차(delta)**. 이미 맞으면 0이라서 아무것도 바꾸지 않습니다.
\beta_t \in [0,1] | 얼마나 세게 고칠지. token마다 모델이 정합니다.
{{< /eq >}}

이 식은 사실 "$\mathbf{S}^\top k$가 v가 되게 하라"는 loss에 대한 **gradient descent 한 걸음**입니다. 모델이 문장을 읽는 동안 작은 학습을 계속하고 있는 셈입니다.

key가 서로 비슷하면 간섭은 여전히 남습니다. 위 예에서 [0.6, 0.8]이라는 비슷한 key에 1을 저장하면, 그 key는 정확히 1이 되지만 "수도"를 다시 읽으면 5가 아니라 3.8이 나옵니다. 고정 크기 메모리의 근본적인 한계입니다.

### Gate: 잊을 줄도 알아야 한다

{{< eq tex="\mathbf{S}_t = \alpha_t(\mathbf{I} - \beta_t\boldsymbol{k}_t\boldsymbol{k}_t^\top)\mathbf{S}_{t-1} + \beta_t\boldsymbol{k}_t\boldsymbol{v}_t^\top" caption="Gated DeltaNet (GDN). KDA는 α를 차원별 값 Diag(α)로 바꾼 것입니다." >}}
\alpha_t \in [0,1] | forget gate. 1이면 그대로, 0에 가까우면 보드를 닦습니다. 역시 token마다 모델이 정합니다.
{{< /eq >}}

delta rule은 **같은 key**를 고칠 때만 지웁니다. 주제가 바뀌어 다시는 안 쓸 key들은 영원히 남아 자리를 차지합니다. gate는 전체를 한꺼번에 흐리게 만들어 이 문제를 해결합니다.

{{< widget name="linear-attention" >}}

## 4. 이름이 많지만 결국 한 가족

| 이름 | α (잊기) | delta rule (고쳐 쓰기) | 쓰는 곳 |
|---|---|---|---|
| Linear attention (2020) | 없음 | 없음 | – |
| Mamba / Mamba2 | 있음 | 없음 | 여러 hybrid 모델 |
| DeltaNet | 없음 | 있음 | – |
| **Gated DeltaNet** | 있음 (head마다 숫자 하나) | 있음 | Qwen3-Next, **Qwen4** |
| **KDA** | 있음 (차원마다 다름) | 있음 | **Kimi K3** |

Mamba는 state space model(SSM)이라는 다른 출발점에서 왔지만, 후속 논문이 SSM과 linear attention이 같은 틀로 설명된다는 것을 보였습니다([Transformers are SSMs](https://arxiv.org/abs/2405.21060)).

## 5. 왜 전부 linear로 바꾸지 않을까: hybrid

고정 크기 메모리는 **정확한 복사**에 약합니다. "3만 token 앞에 나온 비밀번호를 그대로 말해 봐" 같은 일은 화이트보드보다 회의록이 훨씬 잘합니다. 그래서 최신 모델은 둘을 섞습니다.

{{< diagram caption="Qwen4의 layer 배치. 3개의 Gated DeltaNet 뒤에 1개의 sparse attention이 오는 묶음을 10번 반복합니다." >}}<svg viewBox="0 0 720 150" role="img" aria-label="3대1 hybrid 배치">
<g style="fill:var(--c-attn);opacity:.3;stroke:var(--c-attn)"><rect x="20" y="30" width="120" height="50" rx="8"/><rect x="150" y="30" width="120" height="50" rx="8"/><rect x="280" y="30" width="120" height="50" rx="8"/></g><rect x="410" y="30" width="150" height="50" rx="8" style="fill:var(--c-mem);opacity:.4;stroke:var(--c-mem)"/>
<g style="fill:var(--primary);font-size:13px;font-weight:700;text-anchor:middle"><text x="80" y="60">GDN</text><text x="210" y="60">GDN</text><text x="340" y="60">GDN</text><text x="485" y="60">Sparse attention</text><text x="630" y="62" style="font-size:22px">× 10</text></g>
<g style="fill:var(--secondary);font-size:12px;text-anchor:middle"><text x="210" y="106">state 약 1 MB로 고정 · 전체 흐름을 요약</text><text x="485" y="106">KV cache · 정확한 내용 찾기</text><text x="290" y="136">각 layer 뒤에는 MoE FFN이 붙는다 (그림에서는 생략)</text></g></svg>{{< /diagram >}}

Qwen4의 실제 설정으로 계산하면 이 배치의 효과가 분명해집니다.

- GDN layer 하나의 state: 32 head × 128 × 128 = 524,288개, BF16이면 **약 1 MB**. context 길이와 무관합니다.
- Sparse attention layer 하나의 KV: token당 2 × 2 head × 256 = 1,024개. 1M token이면 **2.1 GB**입니다.
- 40 layer가 전부 KV cache를 쓴다면 86 GB, 실제로는 10 layer만 쓰므로 **21 GB**입니다.

Kimi Linear 논문도 같은 3:1 비율에서 KV cache를 최대 75% 줄이고, 1M context에서 decoding 처리량이 최대 6배가 되었다고 보고합니다.

## 6. 코드로 확인

{{< codenote repo="huggingface/transformers" path="src/transformers/models/qwen4_moe/modeling_qwen4_moe.py" fn="torch_recurrent_gated_delta_rule" line="380" branch="d21dedb0b9e270a24da1f0df4cc169510b54dd8d" >}}
위의 수식을 그대로 옮긴 loop입니다. 실제 학습에서는 같은 결과를 chunk 단위로 병렬 계산하는 바로 위의 함수를 씁니다.
{{< /codenote >}}

```python
for i in range(sequence_length):
    q_t, k_t, v_t = query[:, :, i], key[:, :, i], value[:, :, i]
    decay_t = decay[:, :, i].exp()[..., None, None]
    last_recurrent_state = last_recurrent_state * decay_t                    # ① 잊기 (α)
    beta_t = beta[:, :, i].unsqueeze(-1)
    kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)          # ② 옛 값 읽기
    delta = (v_t - kv_mem) * beta_t                                          # ③ 오차
    last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)  # ④ 고쳐 쓰기
    core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)        # ⑤ 읽기
```

```python
import numpy as np
k1, k2 = np.array([1., 0]), np.array([.6, .8]); add = np.zeros(2); S = np.zeros(2)
for k, v in [(k1, 3), (k1, 5)]:
    add += k * v
    S += k * (v - S @ k)           # delta rule (β = 1)
print(add @ k1, S @ k1)            # 8.0 5.0
S += k2 * (1 - S @ k2)
print(S @ k1, S @ k2)              # 3.8 1.0  ← 비슷한 key끼리의 간섭
```

{{< callout type="question" title="보안 관점의 열린 질문" >}}
prompt injection 방어 중에는 "신뢰할 수 없는 구간의 token을 attention에서 가린다"는 방법이 있습니다. 그런데 linear attention에서는 모든 token이 **하나의 state에 섞여** 들어갑니다. 나중에 특정 구간만 골라 빼기가 어렵습니다. hybrid 구조가 늘어날수록 중요해질 문제입니다.
{{< /callout >}}

## 정리: 다음에 볼 것

- 짝을 이루는 sparse attention: [Efficient Attention](/foundations/efficient-attention/)
- 논문 노트: [Gated Delta Networks](/papers/gated-deltanet/), [Qwen4 해부](/papers/qwen4/)
