---
title: "GPU 구조 — LLM의 속도는 계산이 아니라 메모리가 정한다"
linkTitle: "GPU 구조"
description: "SM, Tensor Core, SRAM과 HBM. Roofline으로 prefill과 decode의 병목을 직접 계산하고 FlashAttention의 아이디어를 이해합니다."
weight: 60
stage: 6
icon: "🖥️"
components: [gpu]
widgets: [gpu-hierarchy]
models: [llama-3.1-8b, llama-3.1-70b]
refs:
  papers:
    - { t: "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness", who: "Dao et al.", y: 2022, arxiv: "2205.14135", note: "수식은 그대로, 메모리 접근만 바꿔서 빨라진 attention." }
    - { t: "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning", who: "Dao", y: 2023, arxiv: "2307.08691", note: "GPU 안에서 일을 나누는 방식을 개선한 후속작." }
    - { t: "LeftoverLocals: Listening to LLM Responses Through Leaked GPU Local Memory", who: "Sorensen, Khlaaf", y: 2024, arxiv: "2401.16603", note: "GPU local memory에 남은 데이터로 남의 LLM 응답을 복원한 공격." }
    - { t: "GPUHammer: Rowhammer Attacks on GPU Memories are Practical", who: "Lin et al.", y: 2025, arxiv: "2507.08166", note: "GPU 메모리의 bit를 뒤집어 모델을 망가뜨리는 공격." }
  code:
    - { repo: "Dao-AILab/flash-attention", ref: "0d0376354223f4be5ce48fb373f44753164431f9", path: "README.md", line: 1, fn: "README", what: "FlashAttention 공식 저장소. 사용법과 버전별 차이가 정리되어 있습니다." }
---

**GPU는 단순한 계산기 수천 개를 한꺼번에 돌리는 장치입니다. 그런데 LLM이 글자를 하나씩 만들어 낼 때, 그 계산기 대부분은 놀고 있습니다.** 메모리에서 weight를 읽어 오기를 기다리기 때문입니다. 이 사실 하나를 이해하면 GQA, MLA, quantization, speculative decoding이 왜 나왔는지가 한 줄로 꿰어집니다.

## 1. 쉬운 비유: 요리사 수천 명과 좁은 창고 문

{{< analogy title="주방은 넓은데 창고 문이 좁다" >}}
- **CPU** = 뭐든지 할 줄 아는 셰프 몇 명
- **GPU** = 양파만 써는 요리사 수천 명. 똑같은 일을 동시에 할 때 압도적으로 빠릅니다.
- **SRAM (도마 위)** = 아주 가깝고 빠르지만 조금밖에 못 올립니다.
- **HBM (창고)** = 넓지만 멀고, **문의 폭이 정해져 있습니다**.

양파를 한 번 가져와서 백 번 썰면 요리사들이 바쁩니다. 가져와서 **한 번만** 썰고 돌려보내면, 요리사들은 창고 앞에서 줄만 서게 됩니다. LLM의 decode가 바로 두 번째 상황입니다.
{{< /analogy >}}

## 2. GPU 안쪽 지도

{{< widget name="gpu-hierarchy" >}}

NVIDIA H100 SXM을 기준으로 정리하면 이렇습니다.

| 부품 | 역할 | 크기 / 속도 |
|---|---|---|
| **Tensor Core** | 작은 행렬 곱을 통째로 처리하는 전용 회로 | BF16 기준 989 TFLOPS |
| **SM** (Streaming Multiprocessor) | 요리사 한 팀. Tensor Core와 자기만의 SRAM을 가짐 | 132개 |
| **SRAM** (register, L1, L2) | 도마. 가장 빠름 | 수십 MB |
| **HBM3** | 창고. weight와 KV cache가 있는 곳 | 80 GB, 3.35 TB/s |
| **NVLink** | GPU끼리의 통로 | 900 GB/s |

숫자 두 개만 기억하세요. **초당 989조 번 계산할 수 있고, 초당 3.35조 byte를 읽을 수 있습니다.** 나누면 295입니다. 1 byte를 읽을 때마다 **295번은 계산해야** GPU가 놀지 않는다는 뜻입니다.

## 3. Roofline: 병목이 어디인지 계산하기

{{< eq tex="\text{속도} = \min\big(\text{최대 계산 속도},\;\; \text{메모리 대역폭}\times I\big), \qquad I = \frac{\text{FLOPs}}{\text{bytes}}" >}}
I | **arithmetic intensity**. byte 하나를 읽어서 몇 번 계산하는가.
\text{대역폭}\times I | I가 작으면 이 값이 천장이 됩니다 (memory-bound).
\text{최대 계산 속도} | I가 크면 계산기가 천장이 됩니다 (compute-bound).
{{< /eq >}}

Llama 3.1 8B(BF16, 약 16 GB)를 H100에서 돌려 보겠습니다.

**Decode (사용자 1명).** token 하나를 만들려면 weight 16 GB를 **전부 한 번** 읽어야 합니다. weight 하나(2 byte)로 곱셈과 덧셈, 2번 계산하므로 I = 1입니다. 필요한 값은 295인데 1입니다.

- 읽는 시간: 16 GB ÷ 3.35 TB/s = **4.8 ms** → 아무리 빨라도 초당 약 **209 token**
- 이때 계산기 사용률은 1/295, 즉 **0.3%** 입니다.

**Prefill (prompt 1,000 token).** weight를 한 번 읽어서 1,000개 token에 모두 씁니다. I = 1000 > 295이므로 이번에는 계산이 병목이고, GPU가 제 실력을 냅니다.

{{< diagram caption="H100의 roofline. 공식 사양(989 TFLOPS, 3.35 TB/s)으로 계산했습니다. 두 축 모두 log입니다." >}}<svg viewBox="0 0 720 260" role="img" aria-label="roofline 그래프">
<path d="M60 20V215H700" style="fill:none;stroke:var(--border);stroke-width:2"/>
<path d="M60 205L453 52H690" style="fill:none;stroke:var(--c-attn);stroke-width:4;stroke-linejoin:round"/>
<path d="M453 52V215" style="stroke:var(--border);stroke-width:1.5;stroke-dasharray:5 5"/>
<circle cx="60" cy="205" r="8" style="fill:var(--c-attack)"/><circle cx="300" cy="112" r="8" style="fill:var(--c-model)"/><circle cx="537" cy="52" r="8" style="fill:var(--c-defense)"/>
<g style="fill:var(--primary);font-size:13px;font-weight:700"><text x="76" y="203">Decode, 사용자 1명 (I = 1)</text><text x="314" y="128">Decode, batch 32~64</text><text x="537" y="38" text-anchor="middle">Prefill 1,000 token</text></g>
<g style="fill:var(--secondary);font-size:12px"><text x="70" y="30">처리 속도</text><text x="453" y="233" text-anchor="middle">I = 295</text><text x="700" y="233" text-anchor="end">arithmetic intensity →</text><text x="210" y="175">메모리가 병목</text><text x="580" y="84">계산이 병목</text></g></svg>{{< /diagram >}}

### 이 그림 하나로 설명되는 것들

| 기술 | roofline에서 하는 일 |
|---|---|
| Batching | 한 번 읽은 weight를 여러 사용자에게 → 오른쪽으로 이동 |
| [Quantization](/foundations/quantization/) | weight의 byte를 줄임 → 읽을 양 자체가 감소 |
| [GQA · MLA](/foundations/mla/) | 읽어야 할 KV cache를 줄임 |
| [Speculative decoding](/foundations/speculative-decoding/) | 한 번 읽어서 token 여러 개를 검증 → 오른쪽으로 이동 |
| [MoE](/foundations/moe/) | 활성 weight만 읽음 |

## 4. FlashAttention: 표를 저장하지 않는다

[Attention](/foundations/attention/)은 n × n 점수표를 만듭니다. n = 32K, BF16이면 head 하나에 2 GB입니다. 이것을 HBM에 썼다가 softmax를 하려고 다시 읽고, 결과를 또 쓰면 대부분의 시간이 창고를 오가는 데 들어갑니다.

FlashAttention의 아이디어는 **표 전체를 한 번도 만들지 않는 것**입니다. 표를 SRAM에 들어가는 작은 타일로 나누고, 타일 안에서 점수 → softmax → value weighted sum까지 끝낸 뒤 **결과만** 누적합니다. softmax의 분모는 타일마다 갱신해 가며 맞춥니다. 근사가 아니라 **결과가 똑같습니다**. 논문이 "exact attention"이라고 강조하는 이유입니다.

## 5. GPU도 공격받는다

{{< callout type="attack" title="도마를 닦지 않고 다음 사람에게 넘기면" >}}
- **LeftoverLocals (2024)**: 일부 GPU는 local memory를 지우지 않고 다음 프로그램에 넘겼습니다. 연구진은 같은 GPU를 쓰는 **다른 사용자의 LLM 응답**을 복원해 냈습니다. Apple, AMD, Qualcomm 등의 GPU가 영향을 받았습니다.
- **GPUHammer (2025)**: GPU 메모리의 특정 줄을 반복해서 읽어 옆줄의 bit를 뒤집는 Rowhammer 공격입니다. weight의 exponent bit 하나만 뒤집혀도 모델의 정확도가 무너질 수 있습니다.

모델이 아무리 안전하게 학습되어도, 그 아래의 하드웨어를 나눠 쓴다면 격리가 필요합니다.
{{< /callout >}}

```python
bw, flops = 3.35e12, 989e12              # H100 SXM: byte/s, FLOP/s (BF16)
weights = 8.03e9 * 2                     # Llama 3.1 8B
print(weights / bw * 1e3, bw / weights)  # 4.79 ms, 초당 208.6 token (상한)
print(flops / bw)                        # 295.2 FLOP/byte
```

## 정리: 다음에 볼 것

- 읽을 byte를 줄이기: [Quantization](/foundations/quantization/)
- 여러 사용자를 한꺼번에: [Inference Serving](/foundations/inference-serving/)
