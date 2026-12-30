---
title: "Transformer block과 FFN, 모델이 아는 것은 어디에 저장될까"
linkTitle: "Transformer block과 FFN"
description: "attention 뒤에 붙는 FFN이 하는 일을 작은 숫자로 따라가고, Llama 3.1 8B의 parameter 80억 개를 직접 세어 봅니다."
terms: [attention, parameter, residual, vector, dot-product]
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

Transformer라고 하면 다들 attention을 떠올리지만, parameter의 대부분은 다른 곳에 있습니다. Llama 3.1 8B는 80억 개 가운데 70%가 FFN(feed-forward network)에 들어 있습니다. FFN은 단어 하나의 숫자 묶음을 받아 행렬을 두세 번 곱하고 다시 내놓는 부품입니다. 모델이 외운 지식이 주로 여기 있다고 보는 이유가 이 크기에 있습니다.

attention이 회의라면 FFN은 자리로 돌아와 혼자 정리하는 시간입니다. 회의에서는 다른 단어들의 정보를 듣고, 자리에서는 들은 내용을 원래 알던 지식과 연결합니다. 이때 다른 단어는 보지 않습니다. 회의 한 번과 정리 한 번을 묶어 block 하나라고 부르고, Llama 3.1 8B는 이것을 32번 되풀이합니다.

```python
# Pre-Norm block. 거의 모든 LLM이 이 두 줄이다
x = x + attention(norm1(x))     # 회의: token 사이의 정보 교환
x = x + ffn(norm2(x))           # 정리: token마다 독립적으로
```

## 넓혔다가 다시 좁히기

{{< eq tex="\mathrm{FFN}(x) = \max(0,\; xW_1 + b_1)\,W_2 + b_2" caption="원 논문 식 (2)" >}}
W_1 | 차원을 넓힙니다. 원 논문은 512 → 2048로 4배입니다.
\max(0, \cdot) | ReLU. 음수를 0으로 만드는 non-linearity. 이것이 없으면 두 행렬은 하나로 합쳐집니다.
W_2 | 다시 원래 차원으로 좁힙니다.
{{< /eq >}}

식을 읽는 순서는 안쪽부터입니다. 들어온 숫자 x에 행렬 $W_1$을 곱해 개수를 네 배로 늘리고, 음수는 모두 0으로 바꾼 다음, $W_2$를 곱해 원래 개수로 되돌립니다. 음수를 0으로 바꾸는 단계가 별것 아닌 듯 보여도 꼭 필요합니다. 곱하기만 두 번 하면 한 번 곱한 것과 같아서 층을 쌓은 보람이 없습니다. 중간에 "이 조건에 맞지 않으면 버린다"가 끼어야 복잡한 규칙을 배웁니다.

왜 굳이 넓혔다가 좁힐까요? Geva et al.은 FFN을 거대한 메모장으로 해석했습니다. "수도를 묻는 문장이면 도시 이름 쪽으로 밀어라"처럼, 찾는 패턴과 적어 둔 내용이 짝을 이루고 있다고 보았습니다.

{{< eq tex="\mathrm{FF}(x) = f(x\cdot K^\top)\cdot V" >}}
K | 행 하나가 "찾는 패턴" 하나. 논문은 각 key가 특정 입력 패턴과 상관이 있음을 보였습니다.
f(x\cdot K^\top) | 지금 입력이 각 패턴과 얼마나 맞는지 (memory coefficient).
V | 패턴이 맞았을 때 residual stream에 더할 내용.
{{< /eq >}}

작은 숫자로 따라가 보겠습니다. 입력이 `x = [1, 0, 2]`이고 메모가 세 장 있습니다.

| 패턴 key | x와의 내적 | ReLU | 내용 value |
|---|---|---|---|
| [1, 0, 1] | 3 | 3 | [1, 0] |
| [0, 1, 0] | 0 | 0 | [0, 1] |
| [−1, 0, 1] | 1 | 1 | [0.5, 0.5] |

출력은 3 × [1, 0] + 1 × [0.5, 0.5] = [3.5, 0.5]입니다. 두 번째 메모는 패턴이 맞지 않아 점수가 0이고, 내용도 섞이지 않았습니다. 패턴이 맞은 메모의 내용만 꺼내 더했습니다. 가운데를 넓히면 적어 둘 메모의 수가 늘어납니다. Llama 3.1 8B는 층마다 이런 메모를 14,336장씩 가지고 있습니다.

attention도 Key와 Value로 찾는다는 점은 같습니다. 다만 attention은 지금 읽는 글에서 찾고, FFN은 학습하면서 외워 둔 weight에서 찾습니다.

## 메모마다 문을 단 SwiGLU

지금 LLM은 대부분 SwiGLU를 씁니다. 메모가 맞으면 켜고 틀리면 끄는 대신, 메모마다 볼륨 손잡이를 달았다고 보면 됩니다. 무엇을 꺼낼지와 얼마나 통과시킬지를 나눠 계산합니다.

{{< eq tex="\mathrm{FFN}_{\mathrm{SwiGLU}}(x) = \big(\mathrm{Swish}(xW)\otimes xV\big)W_2" >}}
\mathrm{Swish}(z) = z\cdot\sigma(z) | SiLU라고도 합니다. ReLU와 비슷하지만 0 근처가 부드럽습니다. −1 → −0.27, 1 → 0.73.
\otimes | 원소별 곱. $xW$ 쪽이 gate, $xV$ 쪽이 내용입니다.
W, V, W_2 | 행렬이 두 개에서 세 개로 늘었습니다. 그래서 parameter를 맞추려고 중간 차원을 줄여 씁니다.
{{< /eq >}}

이 방식이 왜 더 좋은지는 제안한 사람도 설명하지 못했습니다. 논문 끝에 성공의 이유를 "divine benevolence" 덕으로 돌린다고 적은 것이 유명합니다(Shazeer, 2020). 모델 구조 연구가 얼마나 실험에 기대는지 보여 주는 대목입니다.

{{< codenote repo="huggingface/transformers" path="src/transformers/models/llama/modeling_llama.py" fn="LlamaMLP.forward" line="152" branch="d21dedb0b9e270a24da1f0df4cc169510b54dd8d" >}}
SwiGLU 전체가 한 줄입니다. `gate_proj`가 W, `up_proj`가 V, `down_proj`가 W₂입니다.
{{< /codenote >}}

```python
down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))   # act_fn = SiLU
```

## parameter 80억 개를 세어 보자

Llama 3.1 8B의 설정은 d_model 4096, layer 32, head 32, KV head 8, FFN 중간 차원 14336, 단어장 128256입니다.

표의 계산은 행렬의 가로 × 세로입니다. 단어장에 단어가 128,256개이고 단어마다 숫자가 4,096개이니 둘을 곱하면 5억 2,500만 개가 됩니다. attention에서 K와 V가 4096이 아니라 1024인 것은 head를 32개에서 8개로 줄였기 때문입니다(8 × 128 = 1024).

| 부분 | 계산 | parameter |
|---|---|---|
| Embedding | 128256 × 4096 | 525,336,576 |
| Attention (layer당) | Q·O: 2 × 4096² , K·V: 2 × 4096 × 1024 | 41,943,040 |
| FFN (layer당) | 3 × 4096 × 14336 | 176,160,768 |
| RMSNorm (layer당) | 2 × 4096 | 8,192 |
| LM head | 4096 × 128256 | 525,336,576 |
| 합계 | 32 layer + 마지막 norm | 8,030,261,248 |

이름에 붙은 8B가 그대로 나왔습니다. FFN이 70.2%, attention이 16.7%, embedding과 LM head가 13.1%입니다.

{{< widget name="block-params" >}}

hidden size를 두 배로 늘려 보세요. 행렬의 가로와 세로가 같이 커져서 parameter가 네 배쯤 됩니다. layer를 두 배로 늘리면 두 배만 늘어납니다.

## FFN을 더 키우고 싶다면

메모장이 클수록 많이 외우지만, 단어 하나가 지나갈 때마다 메모장 전체를 계산해야 합니다. 그래서 메모장을 여러 권으로 쪼개고 단어마다 몇 권만 펼치는 방법이 나왔습니다. [MoE](/foundations/moe/)입니다. Qwen4, DeepSeek-V4, Kimi K3, Mistral 5가 모두 씁니다. Gemma 4 26B-A4B는 한 layer에 보통 FFN과 MoE를 같이 두어 모든 단어가 지나는 길을 남겨 뒀습니다.

## 외운 것은 고쳐 쓸 수도 있다

지식이 특정한 weight에 적혀 있다면, 그 부분만 바꿔서 모델이 아는 사실 하나를 고칠 수도 있습니다. model editing이라는 연구 분야입니다. 나쁘게 쓰면 다른 일은 멀쩡히 하면서 특정 질문에만 틀린 답을 하는 모델이 만들어집니다. 몇 번 써 봐서는 알아채기 어렵습니다. 모델 파일을 내려받을 때 출처와 hash를 확인해야 하는 이유입니다. 여기서 hash는 파일 내용으로 계산한 지문 같은 값이라, 파일이 한 글자라도 바뀌면 달라집니다.
