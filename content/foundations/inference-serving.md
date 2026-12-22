---
title: "Inference Serving — vLLM은 왜 빠를까"
linkTitle: "Inference Serving"
description: "Continuous batching, PagedAttention, prefix caching, prefill/decode 분리. 한 대의 GPU로 수백 명을 동시에 상대하는 기술들."
weight: 62
stage: 6
icon: "🚦"
components: [kv-cache, gpu]
widgets: [cache-timing]
models: [llama-3.1-70b, deepseek-v3, qwen4-35b-a3b]
refs:
  papers:
    - { t: "Efficient Memory Management for Large Language Model Serving with PagedAttention", who: "Kwon et al.", y: 2023, arxiv: "2309.06180", note: "vLLM 논문. 이 분야의 필독서입니다." }
    - { t: "SGLang: Efficient Execution of Structured Language Model Programs", who: "Zheng et al.", y: 2023, arxiv: "2312.07104", note: "RadixAttention. prefix 재사용을 tree로 관리." }
    - { t: "DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving", who: "Zhong et al.", y: 2024, arxiv: "2401.09670", note: "prefill과 decode를 다른 GPU로 분리." }
    - { t: "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve", who: "Agrawal et al.", y: 2024, arxiv: "2403.02310", note: "긴 prefill을 잘게 나눠 끼워 넣는 chunked prefill." }
  code:
    - { repo: "huggingface/transformers", ref: "d21dedb0b9e270a24da1f0df4cc169510b54dd8d", path: "src/transformers/cache_utils.py", line: 482, fn: "StaticLayer", what: "미리 최대 길이만큼 자리를 잡아 두는 cache. PagedAttention이 해결하려는 낭비가 무엇인지 비교해 보세요." }
---

**Inference serving은 학습이 끝난 모델 하나로 수많은 사용자의 요청을 동시에, 빠르고 싸게 처리하는 기술입니다.** 모델 구조가 같아도 serving을 어떻게 하느냐에 따라 비용이 몇 배씩 달라집니다. 핵심은 두 가지입니다. **GPU를 놀리지 않기**, 그리고 **KV cache 메모리를 낭비하지 않기**.

## 1. 쉬운 비유: 놀이공원 셔틀버스

{{< analogy title="모두 내릴 때까지 기다리는 버스, 빈자리가 나면 바로 태우는 버스" >}}
- **Static batching**: 버스가 꽉 차면 출발하고, **마지막 사람이 내릴 때까지** 새 손님을 태우지 않습니다. 한 명만 종점까지 가도 나머지 자리는 텅 빈 채로 달립니다.
- **Continuous batching**: 정류장(= token 하나)마다 내린 자리에 새 손님을 **바로** 태웁니다.

LLM의 답변 길이는 제각각입니다. "네"로 끝나는 사람과 에세이를 쓰는 사람이 같은 버스에 타고 있습니다.
{{< /analogy >}}

## 2. Continuous batching

Orca(OSDI 2022)가 제안한 **iteration-level scheduling**입니다. 요청 단위가 아니라 **token 하나를 만드는 step 단위**로 batch를 다시 짭니다.

{{< diagram caption="같은 요청 5개를 처리하는 두 방식. 색 한 칸이 token 하나입니다." >}}<svg viewBox="0 0 720 200" role="img" aria-label="static batching과 continuous batching 비교">
<g style="fill:var(--primary);font-size:13.5px;font-weight:700"><text x="20" y="24">Static batching</text><text x="380" y="24">Continuous batching</text></g>
<g style="fill:var(--c-attn)"><rect x="20" y="40" width="80" height="26" rx="4"/><rect x="380" y="40" width="80" height="26" rx="4"/></g><g style="fill:var(--c-model)"><rect x="20" y="72" width="200" height="26" rx="4"/><rect x="380" y="72" width="200" height="26" rx="4"/></g><g style="fill:var(--c-defense)"><rect x="20" y="104" width="40" height="26" rx="4"/><rect x="380" y="104" width="40" height="26" rx="4"/></g>
<g style="fill:none;stroke:var(--c-attack);stroke-dasharray:4 4"><rect x="102" y="40" width="118" height="26" rx="4"/><rect x="62" y="104" width="158" height="26" rx="4"/></g><g style="fill:var(--c-attack);font-size:12px"><text x="136" y="57">놀고 있음</text><text x="112" y="121">놀고 있음</text></g>
<g style="fill:var(--c-paper)"><rect x="224" y="40" width="100" height="26" rx="4"/><rect x="462" y="40" width="100" height="26" rx="4"/></g><g style="fill:var(--c-mem)"><rect x="224" y="72" width="120" height="26" rx="4"/><rect x="422" y="104" width="120" height="26" rx="4"/></g>
<path d="M20 150H344M380 150H700" style="stroke:var(--border);stroke-width:2"/><path d="M344 142v16M582 142v16" style="stroke:var(--primary);stroke-width:2"/><g style="fill:var(--secondary);font-size:12.5px"><text x="344" y="176" text-anchor="end">여기서 모두 끝남</text><text x="582" y="176" text-anchor="middle">훨씬 일찍 끝남</text></g></svg>{{< /diagram >}}

batch가 항상 차 있으면 [roofline](/foundations/gpu-architecture/)에서 오른쪽으로 이동합니다. 한 번 읽은 weight를 더 많은 사용자가 나눠 쓰기 때문입니다.

## 3. PagedAttention: KV cache를 page로

batch를 키우려면 KV cache 자리가 필요합니다. 예전 방식은 요청마다 **최대 길이만큼** 연속된 공간을 미리 잡았습니다. 답이 200 token에서 끝나도 2,048 token 자리를 차지합니다. vLLM 논문은 기존 시스템에서 KV cache 메모리의 **20.4~38.2%만** 실제로 쓰이고 있었다고 보고합니다.

해결책은 운영체제에서 가져왔습니다. 메모리를 작은 **block(page)** 으로 나누고, 필요할 때마다 하나씩 나눠 줍니다. 흩어져 있어도 **block table**이 순서를 기억합니다.

| 운영체제 | vLLM |
|---|---|
| page | KV block (token 여러 개 묶음) |
| process | 요청(sequence) |
| page table | block table |
| 공유 메모리, copy-on-write | 같은 prefix의 block을 여러 요청이 공유 |

이렇게 낭비를 없앤 만큼 batch를 키워서, 논문은 같은 지연시간에서 처리량이 **2~4배** 늘었다고 보고합니다.

## 4. Prefix caching: 같은 앞부분은 한 번만

block 단위로 관리하면 **공유**도 쉬워집니다. 모든 요청이 같은 system prompt로 시작한다면 그 block들을 하나만 두고 함께 가리키면 됩니다. SGLang의 **RadixAttention**은 이것을 radix tree로 관리해서, 대화의 갈림길마다 가장 긴 공통 앞부분을 자동으로 찾습니다.

{{< widget name="cache-timing" >}}

{{< callout type="defense" title="공유 범위가 곧 보안 경계다" >}}
위젯에서 cache 정책을 "전역 공유"로 두면 공격자가 응답 시간만으로 다른 사용자의 prompt를 맞힐 수 있습니다. 조직 단위나 사용자 단위로 격리하면 분포의 차이가 사라집니다. 성능을 조금 포기하고 경계를 세우는 것입니다. 실제 API를 조사한 결과는 [Prompt Cache Audit 노트](/papers/prompt-cache-audit/)에 있습니다.
{{< /callout >}}

## 5. Prefill과 decode를 떼어 놓기

[Prefill은 계산이, decode는 메모리가 병목](/foundations/kv-cache/)입니다. 한 GPU에서 섞으면 서로를 방해합니다. 누군가 100페이지짜리 문서를 넣으면, 그 prefill이 끝날 때까지 다른 사람들의 글자가 멈춥니다.

- **Chunked prefill** (Sarathi-Serve): 긴 prefill을 비슷한 크기로 잘라 decode 사이에 조금씩 끼워 넣습니다.
- **Disaggregation** (DistServe): prefill 전용 GPU와 decode 전용 GPU를 **따로** 두고 KV cache를 전송합니다. 두 단계에 맞는 하드웨어와 병렬화를 각각 고를 수 있습니다.

그래서 serving에서는 두 지표를 따로 봅니다.

| 지표 | 뜻 | 좌우하는 단계 |
|---|---|---|
| **TTFT** (time to first token) | 첫 글자가 나올 때까지 | prefill |
| **TPOT** (time per output token) | 그다음 글자들의 간격 | decode |

## 6. 최신 모델이 serving에 던진 숙제

- **Hybrid 모델** (Qwen4, Kimi K3): linear attention의 state는 token별로 나눌 수 없어서 block 단위 공유가 안 됩니다. 특정 지점의 state를 snapshot으로 저장해야 합니다.
- **MoE**: 어떤 expert가 바쁠지 미리 알 수 없어서 GPU 사이의 부하가 흔들립니다.
- **1M context**: prefill 하나가 전체 시스템을 막을 수 있어서 분리 구조가 거의 필수가 됩니다.

{{< callout type="attack" title="비싼 요청도 공격이다" >}}
아주 긴 context나 끝없이 이어지는 추론을 유도하는 prompt는 GPU 자원을 독점합니다. OWASP LLM Top 10에서 **Unbounded Consumption**으로 분류하는 문제입니다. 요청별 token 한도, 사용자별 사용량 제한, 시간 제한이 기본 방어입니다.
{{< /callout >}}

## 정리: 다음에 볼 것

- 한 번에 여러 token을 만드는 기술: [Speculative Decoding](/foundations/speculative-decoding/)
- KV cache 자체를 줄이는 구조: [Efficient Attention](/foundations/efficient-attention/)
