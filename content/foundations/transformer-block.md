---
title: "Transformer Block과 FFN — 모델 parameter의 70%가 있는 곳"
linkTitle: "Transformer Block · FFN"
description: "attention 다음에 오는 FFN은 무엇을 할까요. key-value memory 해석, SwiGLU, 그리고 Llama 3.1 8B의 parameter 80억 개를 직접 세어 봅니다."
weight: 34
stage: 3
icon: "🧱"
components: [ffn, residual, attention]
widgets: [block-params]
models: [llama-3.1-8b, llama-3.1-70b, gemma-4-31b]
refs:
  papers:
    - { t: "Attention Is All You Need", who: "Vaswani et al.", y: 2017, arxiv: "1706.03762", notepage: "/papers/attention-is-all-you-need/", note: "Section 3.3 Position-wise Feed-Forward Networks." }
    - { t: "Transformer Feed-Forward Layers Are Key-Value Memories", who: "Geva et al.", y: 2020, arxiv: "2012.14913", note: "FFN을 '패턴 → 내용' 메모리로 해석한 논문. 해석 가능성 연구의 출발점." }
    - { t: "GLU Variants Improve Transformer", who: "Shazeer", y: 2020, arxiv: "2002.05202", note: "SwiGLU를 제안한 5쪽짜리 논문." }
  code:
    - { repo: "huggingface/transformers", ref: "d21dedb0b9e270a24da1f0df4cc169510b54dd8d", path: "src/transformers/models/llama/modeling_llama.py", line: 274, fn: "LlamaDecoderLayer", what: "Pre-Norm block의 표준형. attention과 MLP가 residual에 더해지는 순서를 보세요." }
    - { repo: "karpathy/nanoGPT", ref: "3adf61e154c3fe3fca428ad6bc3818b27a3b8291", path: "model.py", line: 94, fn: "Block", what: "같은 구조를 가장 짧게 쓴 버전." }
---

**Transformer block은 "token끼리 정보를 섞는 attention"과 "token 하나를 혼자 가공하는 FFN"을 한 쌍으로 묶은 단위입니다.** 이름은 attention이 유명하지만 parameter의 대부분은 FFN에 있습니다. Llama 3.1 8B는 **70%** 가 FFN입니다. 모델이 "아는 것"의 상당 부분이 여기에 저장된다고 보는 이유입니다.

## 1. 쉬운 비유: 회의와 개인 작업

{{< analogy title="모여서 듣고, 혼자 정리한다" >}}
- **Attention = 회의.** 다른 token들이 가진 정보를 듣고 필요한 것을 가져옵니다.
- **FFN = 자리로 돌아가 혼자 정리.** 들은 내용을 내가 원래 알던 지식과 연결합니다. 이때 다른 token은 전혀 보지 않습니다.

Block 하나가 "회의 → 정리" 한 번입니다. Llama 3.1 8B는 이것을 32번 반복합니다.
{{< /analogy >}}

```python
# Pre-Norm block. 거의 모든 LLM이 이 두 줄이다
x = x + attention(norm1(x))     # 회의: token 사이의 정보 교환
x = x + ffn(norm2(x))           # 정리: token마다 독립적으로
```

## 2. FFN은 어떻게 생겼나

{{< eq tex="\mathrm{FFN}(x) = \max(0,\; xW_1 + b_1)\,W_2 + b_2" caption="원 논문 식 (2)" >}}
W_1 | 차원을 **넓힙니다**. 원 논문은 512 → 2048로 4배입니다.
\max(0, \cdot) | ReLU. 음수를 0으로 만드는 non-linearity. 이것이 없으면 두 행렬은 하나로 합쳐집니다.
W_2 | 다시 원래 차원으로 **좁힙니다**.
{{< /eq >}}

왜 넓혔다가 좁힐까요? Geva et al.의 해석이 직관적입니다. FFN을 **key-value memory**로 보는 것입니다.

{{< eq tex="\mathrm{FF}(x) = f(x\cdot K^\top)\cdot V" >}}
K | 행 하나가 "찾는 패턴" 하나. 논문은 각 key가 특정 입력 패턴과 상관이 있음을 보였습니다.
f(x\cdot K^\top) | 지금 입력이 각 패턴과 얼마나 맞는지 (memory coefficient).
V | 패턴이 맞았을 때 residual stream에 **더할 내용**.
{{< /eq >}}

작은 숫자로 따라가 보겠습니다. 입력 `x = [1, 0, 2]`, 패턴 세 개입니다.

| 패턴 key | x와의 내적 | ReLU | 내용 value |
|---|---|---|---|
| [1, 0, 1] | 3 | **3** | [1, 0] |
| [0, 1, 0] | 0 | 0 | [0, 1] |
| [−1, 0, 1] | 1 | **1** | [0.5, 0.5] |

출력은 3 × [1, 0] + 1 × [0.5, 0.5] = **[3.5, 0.5]** 입니다. 맞는 패턴의 내용만 꺼내서 더한 것입니다. 넓은 중간 차원은 곧 **기억할 수 있는 패턴의 개수**입니다. attention도 key-value 검색이지만, attention의 key는 **지금 문장**에서 오고 FFN의 key는 **학습된 weight**에서 온다는 점이 다릅니다.

## 3. SwiGLU: 패턴마다 문을 하나 더

지금 LLM의 FFN은 대부분 SwiGLU입니다.

{{< eq tex="\mathrm{FFN}_{\mathrm{SwiGLU}}(x) = \big(\mathrm{Swish}(xW)\otimes xV\big)W_2" >}}
\mathrm{Swish}(z) = z\cdot\sigma(z) | SiLU라고도 합니다. ReLU와 비슷하지만 0 근처가 부드럽습니다. −1 → −0.27, 1 → 0.73.
\otimes | 원소별 곱. $xW$ 쪽이 **gate**, $xV$ 쪽이 **내용**입니다.
W, V, W_2 | 행렬이 두 개에서 세 개로 늘었습니다. 그래서 parameter를 맞추려고 중간 차원을 줄여 씁니다.
{{< /eq >}}

"얼마나 통과시킬까"와 "무엇을 통과시킬까"를 분리한 것입니다. 왜 더 좋은지는 제안자도 설명하지 않았습니다. 논문의 결론은 이렇습니다. "we attribute their success, as all else, to divine benevolence" (Shazeer, 2020). 구조 연구가 얼마나 실험에 기대고 있는지 보여주는 유명한 문장입니다.

{{< codenote repo="huggingface/transformers" path="src/transformers/models/llama/modeling_llama.py" fn="LlamaMLP.forward" line="152" branch="d21dedb0b9e270a24da1f0df4cc169510b54dd8d" >}}
SwiGLU 전체가 한 줄입니다. `gate_proj`가 W, `up_proj`가 V, `down_proj`가 W₂입니다.
{{< /codenote >}}

```python
down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))   # act_fn = SiLU
```

## 4. Parameter 80억 개 직접 세기

Llama 3.1 8B: d_model 4096, layer 32, head 32, KV head 8, FFN 중간 차원 14336, vocabulary 128256.

| 부분 | 계산 | parameter |
|---|---|---|
| Embedding | 128256 × 4096 | 525,336,576 |
| Attention (layer당) | Q·O: 2 × 4096² , K·V: 2 × 4096 × 1024 | 41,943,040 |
| FFN (layer당) | 3 × 4096 × 14336 | **176,160,768** |
| RMSNorm (layer당) | 2 × 4096 | 8,192 |
| LM head | 4096 × 128256 | 525,336,576 |
| **합계** | 32 layer + 마지막 norm | **8,030,261,248** |

이름의 "8B"가 정확히 나왔습니다. FFN이 70.2%, attention이 16.7%, embedding과 LM head가 13.1%입니다.

{{< widget name="block-params" >}}

**해 볼 것.** hidden size를 두 배로 늘리면 parameter는 약 네 배가 됩니다. 행렬의 가로와 세로가 같이 커지기 때문입니다. layer를 두 배로 늘리면 두 배만 늘어납니다.

## 5. FFN을 키우고 싶다면: MoE

FFN이 지식 저장소라면 크게 만들수록 좋을 것입니다. 하지만 token 하나가 지나갈 때마다 전부 계산해야 하는 것이 문제입니다. 그래서 FFN을 여러 개의 작은 **expert**로 쪼개고 token마다 몇 개만 골라 쓰는 것이 [MoE](/foundations/moe/)입니다. Qwen4, DeepSeek-V4, Kimi K3의 FFN 자리에는 모두 MoE가 들어 있습니다.

Gemma 4 26B-A4B는 조금 독특합니다. 한 layer 안에 보통 FFN과 MoE를 **함께** 두어, 모든 token이 거치는 공통 경로를 남겨 둡니다.

{{< callout type="attack" title="저장된 지식은 고칠 수도 있다" >}}
FFN이 key-value memory라면, 특정 key와 value만 바꿔서 모델이 아는 사실 하나를 고칠 수 있지 않을까요? 이것이 **model editing** 연구이고, 악용하면 다른 능력은 멀쩡한데 특정 질문에만 틀리게 답하는 변조 모델이 됩니다. weight를 내려받아 쓸 때 출처와 hash를 확인해야 하는 이유입니다.
{{< /callout >}}

## 정리: 다음에 볼 것

- FFN을 쪼개서 키우기: [Mixture of Experts](/foundations/moe/)
- 두 연산이 읽고 쓰는 공간: [Residual · Normalization](/foundations/residual-norm/)
- 이 구조를 처음 제안한 논문: [Attention Is All You Need 노트](/papers/attention-is-all-you-need/)
