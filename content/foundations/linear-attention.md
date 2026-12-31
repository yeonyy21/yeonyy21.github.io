---
title: "Linear attention, 회의록 대신 화이트보드 한 장"
linkTitle: "Linear attention"
description: "읽은 글을 모두 저장하지 않고 크기가 정해진 메모리에 고쳐 적는 attention입니다. 왜 잊어버리는지, Gated DeltaNet이 어떻게 고쳤는지 숫자로 따라갑니다."
terms: [attention, softmax, kv-cache, qkv, sparse-attention]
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

[KV cache](/foundations/kv-cache/)가 발언마다 한 줄씩 늘어나는 회의록이라면, linear attention은 화이트보드 한 장입니다. 새 내용이 나오면 같은 판에 적습니다. 글이 천 단어든 백만 단어든 판의 크기는 그대로라 메모리도 속도도 변하지 않습니다.

문제는 좁은 판에 계속 적으면 글씨가 뒤엉킨다는 점입니다. 그래서 오랫동안 빠르지만 성능이 떨어지는 방법으로 여겨졌습니다. 같은 항목은 지우고 고쳐 쓰는 방법(delta rule)과 주제가 바뀌면 판을 닦는 방법(gate)이 들어오면서 사정이 달라졌습니다. Qwen4는 layer의 75%, Kimi K3는 74%, Mistral 5 Nano는 80%가 linear attention입니다.

## softmax를 떼어 내면

보통 attention은 단어끼리의 점수표를 끝까지 만든 다음 softmax로 비율을 냅니다. 비율을 내려면 한 줄의 점수가 모두 있어야 해서 표를 건너뛸 수 없습니다. softmax를 빼면 이 제약이 사라져 곱하는 순서를 바꿔도 됩니다.

$$\underbrace{(QK^\top)}_{n\times n}V \;=\; Q\underbrace{(K^\top V)}_{d\times d}$$

왼쪽은 단어 수만큼 커지는 n × n 표를 만들지만, 오른쪽은 d × d 행렬 하나로 끝납니다. d는 단어 하나를 나타내는 숫자의 개수라서 글이 길어져도 바뀌지 않습니다. 단어가 1,000개이고 d가 128이라면 왼쪽 표는 100만 칸, 오른쪽 행렬은 16,384칸입니다. 단어가 100만 개로 늘면 왼쪽은 1조 칸이 되지만 오른쪽은 그대로 16,384칸입니다.

이 행렬을 단어마다 고쳐 쓰는 식으로 적으면 이렇게 됩니다.

{{< eq tex="\mathbf{S}_t = \mathbf{S}_{t-1} + \boldsymbol{k}_t\boldsymbol{v}_t^\top, \qquad \boldsymbol{o}_t = \mathbf{S}_t^\top \boldsymbol{q}_t" caption="Linear attention (Kimi Linear 논문의 notation)" >}}
\mathbf{S}_t \in \mathbb{R}^{d_k\times d_v} | state. 지금까지의 모든 (key, value) 쌍을 더해 놓은 화이트보드.
\boldsymbol{k}_t\boldsymbol{v}_t^\top | "k를 찾으면 v가 나오게" 하는 기록 한 건. rank-1 행렬입니다.
\boldsymbol{o}_t | 읽기. query와 비슷한 key로 저장한 value가 나옵니다.
{{< /eq >}}

왼쪽 식은 "어제까지의 화이트보드에 오늘 단어의 기록을 한 건 더한다"는 뜻입니다. 오른쪽 식은 "화이트보드에 질문을 던져 답을 읽는다"는 뜻입니다. 아래첨자 t는 몇 번째 단어인지를 나타냅니다.

## 덮어쓰지 못해서 생기는 문제

값이 숫자 하나인 아주 작은 예로 보겠습니다. 수도가 3이라고 적었다가 5로 고치는 상황입니다. key는 [1, 0]입니다.

| 순서 | 그냥 더하기 | delta rule |
|---|---|---|
| "수도 = 3" 저장 | S = [3, 0] | S = [3, 0] |
| "수도 = 5"로 정정 | S = [8, 0] | S = [5, 0] |
| "수도?" 하고 읽기 | 8 (틀림) | 5 (맞음) |

더하기만 하면 옛 값과 새 값이 합쳐집니다. delta rule은 적기 전에 먼저 읽어 보고 모자란 만큼만 고칩니다.

{{< eq tex="\mathbf{S}_t = \mathbf{S}_{t-1} + \beta_t\, \boldsymbol{k}_t\big(\boldsymbol{v}_t - \mathbf{S}_{t-1}^\top\boldsymbol{k}_t\big)^\top = (\mathbf{I} - \beta_t\boldsymbol{k}_t\boldsymbol{k}_t^\top)\mathbf{S}_{t-1} + \beta_t\boldsymbol{k}_t\boldsymbol{v}_t^\top" caption="DeltaNet" >}}
\mathbf{S}_{t-1}^\top\boldsymbol{k}_t | 이 key로 지금 읽으면 나오는 옛 값.
\boldsymbol{v}_t - \mathbf{S}_{t-1}^\top\boldsymbol{k}_t | 오차(delta). 이미 맞으면 0이라서 아무것도 바꾸지 않습니다.
\beta_t \in [0,1] | 얼마나 세게 고칠지. token마다 모델이 정합니다.
{{< /eq >}}

gradient descent는 모델이 학습할 때 쓰는 방법으로, 틀린 만큼 숫자를 조금씩 고칩니다. delta rule의 식은 "이 key로 읽었을 때 v가 나오게 하라"는 문제를 gradient descent로 한 걸음 푸는 것과 같습니다. 글을 읽는 동안에도 작은 학습이 계속 일어나고 있습니다.

그래도 비슷한 key끼리는 서로 간섭합니다. 위 예에서 [0.6, 0.8]이라는 비슷한 key에 1을 적으면, 새 key는 정확히 1이 되지만 수도를 다시 읽을 때 5가 아니라 3.8이 나옵니다. 두 key가 첫 번째 칸을 같이 쓰기 때문에, 새 값을 맞추려고 그 칸을 고치면 수도의 값도 딸려 움직입니다. 크기가 정해진 메모리를 쓰는 한 피하기 어려운 문제입니다.

### 잊는 기능도 필요하다

{{< eq tex="\mathbf{S}_t = \alpha_t(\mathbf{I} - \beta_t\boldsymbol{k}_t\boldsymbol{k}_t^\top)\mathbf{S}_{t-1} + \beta_t\boldsymbol{k}_t\boldsymbol{v}_t^\top" caption="Gated DeltaNet (GDN). KDA는 α를 차원별 값 Diag(α)로 바꿨습니다." >}}
\alpha_t \in [0,1] | forget gate. 1이면 그대로, 0에 가까우면 보드를 닦습니다. 역시 token마다 모델이 정합니다.
{{< /eq >}}

delta rule은 같은 key를 다시 적을 때만 지웁니다. 주제가 바뀌어 다시는 쓰지 않을 항목은 영원히 자리를 차지합니다. gate는 판 전체를 한꺼번에 흐리게 만들어 자리를 비웁니다.

{{< widget name="linear-attention" >}}

## 이름은 많지만 한 가족이다

| 이름 | α (잊기) | delta rule (고쳐 쓰기) | 쓰는 곳 |
|---|---|---|---|
| Linear attention (2020) | 없음 | 없음 | – |
| Mamba / Mamba2 | 있음 | 없음 | 여러 hybrid 모델 |
| DeltaNet | 없음 | 있음 | – |
| Gated DeltaNet | 있음 (head마다 숫자 하나) | 있음 | Qwen3-Next, Qwen4 |
| KDA | 있음 (차원마다 다름) | 있음 | Kimi K3 |

Mamba는 state space model(SSM)이라는 다른 출발점에서 나왔습니다. SSM은 시간이 지나며 변하는 상태를 수식 하나로 이어 가는 방법으로, 원래 제어 공학에서 쓰던 도구입니다. 뒤에 나온 [Transformers are SSMs](https://arxiv.org/abs/2405.21060) 논문이 SSM과 linear attention을 같은 틀로 설명했습니다. 둘 다 읽은 내용을 정해진 크기의 상태에 담아 들고 갑니다.

Mistral 5가 쓴 Gated DeltaProduct는 단어마다 고쳐 쓰기를 여러 번 합니다. 한 번에 여러 항목을 손보는 만큼 더 복잡한 변화를 따라갑니다. [Mistral 5 해부](/papers/mistral-5/)에서 이어집니다.

## 전부 바꾸지 않고 섞는 이유

화이트보드는 정확히 베끼는 일에 약합니다. 3만 token 앞에 나온 비밀번호를 그대로 말해 보라고 하면 회의록이 훨씬 잘합니다. 줄거리는 화이트보드로 충분하지만 전화번호는 회의록을 찾아봐야 합니다. 그래서 요즘 모델은 둘을 섞습니다. 이런 모델을 hybrid 모델이라고 부릅니다.

{{< diagram caption="Qwen4의 layer 배치. 3개의 Gated DeltaNet 뒤에 1개의 sparse attention이 오는 묶음을 10번 반복합니다." >}}<svg viewBox="0 0 720 150" role="img" aria-label="3대1 hybrid 배치">
<g style="fill:var(--c-attn);opacity:.3;stroke:var(--c-attn)"><rect x="20" y="30" width="120" height="50" rx="8"/><rect x="150" y="30" width="120" height="50" rx="8"/><rect x="280" y="30" width="120" height="50" rx="8"/></g><rect x="410" y="30" width="150" height="50" rx="8" style="fill:var(--c-mem);opacity:.4;stroke:var(--c-mem)"/>
<g style="fill:var(--primary);font-size:13px;font-weight:700;text-anchor:middle"><text x="80" y="60">GDN</text><text x="210" y="60">GDN</text><text x="340" y="60">GDN</text><text x="485" y="60">Sparse attention</text><text x="630" y="62" style="font-size:22px">× 10</text></g>
<g style="fill:var(--secondary);font-size:12px;text-anchor:middle"><text x="210" y="106">state 약 1 MB로 고정 · 전체 흐름을 요약</text><text x="485" y="106">KV cache · 정확한 내용 찾기</text><text x="290" y="136">각 layer 뒤에는 MoE FFN이 붙는다 (그림에서는 생략)</text></g></svg>{{< /diagram >}}

Qwen4의 설정으로 계산하면 섞은 효과가 보입니다.

- Gated DeltaNet layer 하나의 state는 32 head × 128 × 128 = 524,288개입니다. BF16이면 1 MB쯤이고 글이 길어져도 그대로입니다.
- sparse attention layer 하나의 KV는 token마다 2 × 2 head × 256 = 1,024개입니다. 1M token이면 2.1 GB입니다.
- 40 layer가 모두 KV cache를 쓰면 86 GB가 들지만, 10 layer만 쓰므로 21 GB로 끝납니다.

Kimi Linear 논문도 3대 1로 섞어서 KV cache를 최대 75% 줄이고, 1M token에서 글 쓰는 속도를 최대 6배로 높였다고 보고합니다.

## 코드로 보기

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

앞에서 손으로 계산한 숫자를 다시 만들어 보는 코드입니다.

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

## 섞인 것은 다시 빼기 어렵다

prompt injection은 문서에 숨긴 명령으로 모델을 움직이는 공격입니다. 이를 막는 방법 가운데 믿을 수 없는 문서의 단어를 attention에서 가리는 방법이 있습니다. 단어마다 칸이 나뉜 KV cache에서는 그 칸만 가리면 됩니다. linear attention에서는 모든 단어가 판 하나에 섞여 들어가서, 나중에 특정 문서만 골라 빼기가 어렵습니다. linear attention을 섞은 모델이 늘수록 이 문제도 커집니다.

짝을 이루는 sparse attention은 [앞 글](/foundations/efficient-attention/)에 있고, 논문은 [Gated Delta Networks 노트](/papers/gated-deltanet/)에서 자세히 읽습니다. 섞인 기억에서 원하는 것을 또렷하게 꺼내는 방법은 [curvature query 노트](/papers/curvature-query/)에 있습니다.
