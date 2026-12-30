---
title: "GPU 구조, LLM이 느린 이유는 계산이 아니라 메모리"
linkTitle: "GPU 구조"
description: "GPU 안에 무엇이 들어 있는지 보고, 글을 쓸 때 계산기의 99%가 노는 이유를 숫자로 확인합니다. GPU 메모리를 노린 공격도 다룹니다."
terms: [tensor, parameter, kv-cache, inference, batching]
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

GPU에는 단순한 계산기가 수천 개 들어 있습니다. 그런데 LLM이 단어를 하나씩 쓸 때 이 계산기들은 대부분 놀고 있습니다. 메모리에서 weight가 도착하기를 기다리기 때문입니다.

주방에 빗대면 이해가 쉽습니다. CPU는 무엇이든 하는 셰프 몇 명이고, GPU는 양파만 써는 요리사 수천 명입니다. 도마 위(SRAM)는 가깝고 빠르지만 조금밖에 못 올리고, 창고(HBM)는 넓지만 문이 좁습니다. 양파를 한 번 가져와 백 번 썰면 모두가 바쁩니다. 한 번만 썰고 다음 양파를 가지러 가면 창고 앞에 줄만 길어집니다. LLM이 글을 쓸 때가 딱 이런 상황입니다.

## GPU 안을 들여다보기

{{< widget name="gpu-hierarchy" >}}

NVIDIA H100 SXM의 숫자를 정리했습니다. TFLOPS는 1초에 덧셈과 곱셈을 몇 조 번 하는지, TB/s는 1초에 데이터를 몇 조 byte 옮기는지 나타냅니다.

| 부품 | 역할 | 크기 / 속도 |
|---|---|---|
| Tensor Core | 작은 행렬 곱을 통째로 처리하는 전용 회로 | BF16 기준 989 TFLOPS |
| SM (Streaming Multiprocessor) | 요리사 한 팀. Tensor Core와 자기만의 SRAM을 가짐 | 132개 |
| SRAM (register, L1, L2) | 도마. 가장 빠름 | 수십 MB |
| HBM3 | 창고. weight와 KV cache가 있는 곳 | 80 GB, 3.35 TB/s |
| NVLink | GPU끼리의 통로 | 900 GB/s |

여기서 두 숫자만 기억하면 됩니다. 1초에 989조 번 계산하고, 1초에 3.35조 byte를 읽습니다. 나누면 295입니다. 1 byte를 읽을 때마다 295번은 계산해야 GPU가 놀지 않습니다.

## 어디가 막히는지 계산하기

{{< eq tex="\text{속도} = \min\big(\text{최대 계산 속도},\;\; \text{메모리 대역폭}\times I\big), \qquad I = \frac{\text{FLOPs}}{\text{bytes}}" >}}
I | arithmetic intensity. byte 하나를 읽어서 계산하는 횟수.
\text{대역폭}\times I | I가 작으면 이 값이 천장이 됩니다 (memory-bound).
\text{최대 계산 속도} | I가 크면 계산기가 천장이 됩니다 (compute-bound).
{{< /eq >}}

$\min$은 둘 중 작은 쪽을 고르라는 뜻입니다. 요리사가 아무리 많아도 재료가 늦게 오면 재료가 오는 속도만큼만 음식이 나가고, 재료가 넘쳐도 요리사 손보다 빠를 수는 없습니다. I는 재료를 한 번 가져와 몇 번 써먹는지입니다. I가 크면 창고에 덜 가도 됩니다.

이 식을 그래프로 그리면 비스듬히 올라가다가 평평해지는 지붕 모양이 됩니다. 그래서 roofline이라고 부릅니다. 비탈에 있으면 메모리가 느려서, 평평한 곳에 있으면 계산기가 느려서 막힌 상태입니다. Llama 3.1 8B(BF16, 약 16 GB)를 H100에서 돌린다고 하고 두 단계를 비교해 보겠습니다.

사용자 한 명에게 단어를 하나씩 써 줄 때는 단어마다 weight 16 GB를 전부 한 번 읽습니다. 단어 하나를 고르려고 두꺼운 사전을 처음부터 끝까지 넘깁니다. weight 하나는 2 byte이고 곱셈과 덧셈에 한 번씩 쓰이니 1 byte에 한 번 계산하는 꼴입니다. 295번이 필요한데 한 번뿐입니다.

16 GB를 읽는 데만 4.8 ms가 걸려서 아무리 빨라도 1초에 209 token이고, 계산기는 0.3%만 일합니다.

prompt 1,000 token을 읽을 때는 사정이 다릅니다. weight를 한 번 읽어서 1,000개 단어에 모두 씁니다. 1 byte에 1,000번 계산하니 이번에는 GPU가 제 실력을 냅니다.

{{< diagram caption="H100의 roofline. 공식 사양(989 TFLOPS, 3.35 TB/s)으로 계산했습니다. 두 축 모두 log입니다." >}}<svg viewBox="0 0 720 260" role="img" aria-label="roofline 그래프">
<path d="M60 20V215H700" style="fill:none;stroke:var(--border);stroke-width:2"/>
<path d="M60 205L453 52H690" style="fill:none;stroke:var(--c-attn);stroke-width:4;stroke-linejoin:round"/>
<path d="M453 52V215" style="stroke:var(--border);stroke-width:1.5;stroke-dasharray:5 5"/>
<circle cx="60" cy="205" r="8" style="fill:var(--c-attack)"/><circle cx="300" cy="112" r="8" style="fill:var(--c-model)"/><circle cx="537" cy="52" r="8" style="fill:var(--c-defense)"/>
<g style="fill:var(--primary);font-size:13px;font-weight:700"><text x="76" y="203">Decode, 사용자 1명 (I = 1)</text><text x="314" y="128">Decode, batch 32~64</text><text x="537" y="38" text-anchor="middle">Prefill 1,000 token</text></g>
<g style="fill:var(--secondary);font-size:12px"><text x="70" y="30">처리 속도</text><text x="453" y="233" text-anchor="middle">I = 295</text><text x="700" y="233" text-anchor="end">arithmetic intensity →</text><text x="210" y="175">메모리가 병목</text><text x="580" y="84">계산이 병목</text></g></svg>{{< /diagram >}}

요즘 나온 기술 여럿이 이 그림으로 설명됩니다.

| 기술 | roofline에서 하는 일 |
|---|---|
| Batching | 한 번 읽은 weight를 여러 사용자에게 → 오른쪽으로 이동 |
| [Quantization](/foundations/quantization/) | weight의 byte를 줄임 → 읽을 양 자체가 감소 |
| [GQA · MLA](/foundations/mla/) | 읽어야 할 KV cache를 줄임 |
| [Speculative decoding](/foundations/speculative-decoding/) | 한 번 읽어서 token 여러 개를 검증 → 오른쪽으로 이동 |
| [MoE](/foundations/moe/) | 활성 weight만 읽음 |

## 표를 저장하지 않는 FlashAttention

[Attention](/foundations/attention/)은 단어끼리 서로 얼마나 참고할지 적은 점수표를 만듭니다. 글이 32K token이면 가로 32,768칸, 세로 32,768칸이라 head 하나의 표가 2 GB입니다. 이 표를 창고에 적었다가 다시 읽으면 시간 대부분이 왔다 갔다 하는 데 들어갑니다.

FlashAttention은 표 전체를 한 번도 만들지 않습니다. 도마에 올라가는 작은 조각으로 나눠서, 조각 안에서 점수를 내고 섞는 일까지 끝낸 뒤 결과만 더합니다. 어림한 값이 아니라 원래 계산과 결과가 똑같습니다.

## 도마를 닦지 않고 넘기면

하드웨어도 공격받습니다. 2024년에 공개된 LeftoverLocals는 일부 GPU가 쓰던 메모리를 지우지 않고 다음 프로그램에 넘긴다는 점을 이용했습니다. 연구진은 같은 GPU를 쓰는 다른 사용자의 LLM 답변을 되살려 냈습니다. Apple, AMD, Qualcomm 등의 GPU가 영향을 받았습니다.

2025년의 GPUHammer는 GPU 메모리의 한 줄을 반복해서 읽어 옆줄의 bit를 뒤집었습니다. 메모리 칸은 아주 촘촘해서 한 줄을 계속 두드리면 옆줄의 전기가 새어 0이 1로 바뀌기도 합니다. weight에서 숫자의 크기를 정하는 자리(exponent)가 뒤집히면 0.01이던 값이 655가 되는 식으로 수만 배 튀기도 합니다. 이런 bit 하나로 모델의 정확도가 무너집니다. 모델을 아무리 안전하게 학습시켜도 GPU를 남과 나눠 쓴다면 서로 격리해야 합니다.

본문의 숫자는 이 코드로 확인됩니다.

```python
bw, flops = 3.35e12, 989e12              # H100 SXM: byte/s, FLOP/s (BF16)
weights = 8.03e9 * 2                     # Llama 3.1 8B
print(weights / bw * 1e3, bw / weights)  # 4.79 ms, 초당 208.6 token (상한)
print(flops / bw)                        # 295.2 FLOP/byte
```

숫자를 짧게 적으면 읽을 양이 그만큼 줄어듭니다. [Quantization](/foundations/quantization/)으로 이어집니다.
