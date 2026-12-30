---
title: "Inference serving, GPU 한 대로 수백 명에게 답하기"
linkTitle: "Inference serving"
description: "여러 사람의 질문을 한꺼번에 처리하는 vLLM의 방법을 봅니다. 자리를 나눠 쓰는 만큼 생기는 보안 경계 문제도 다룹니다."
terms: [inference, kv-cache, batching, system-prompt, side-channel]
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

다 만든 모델을 서버에 올려 두고 사람들의 질문에 답하게 하는 일을 serving이라고 합니다. 모델이 같아도 서비스를 어떻게 돌리느냐에 따라 비용이 몇 배씩 달라집니다. GPU를 놀리지 않는 것, 그리고 읽은 글을 기억하는 메모리인 KV cache를 낭비하지 않는 것이 이 분야의 숙제입니다. 이 글에서는 공개 프로그램인 vLLM을 예로 듭니다.

## 빈자리에 바로 태우는 버스

셔틀버스가 꽉 차면 출발해서 마지막 사람이 내릴 때까지 새 손님을 태우지 않는다고 해 봅시다. 한 명만 종점까지 가도 나머지 자리는 빈 채로 달립니다. 정류장마다 내린 자리에 새 손님을 태우면 버스가 늘 차 있습니다.

LLM의 답도 길이가 제각각입니다. 한 단어로 끝나는 사람과 에세이를 받는 사람이 같은 버스에 타고 있습니다. Orca(OSDI 2022)는 요청 단위가 아니라 단어 하나를 쓸 때마다 묶음을 다시 짜는 방법을 내놓았습니다. 지금은 continuous batching이라고 부릅니다.

{{< diagram caption="같은 요청 5개를 처리하는 두 방식. 색 한 칸이 token 하나입니다." >}}<svg viewBox="0 0 720 200" role="img" aria-label="static batching과 continuous batching 비교">
<g style="fill:var(--primary);font-size:13.5px;font-weight:700"><text x="20" y="24">Static batching</text><text x="380" y="24">Continuous batching</text></g>
<g style="fill:var(--c-attn)"><rect x="20" y="40" width="80" height="26" rx="4"/><rect x="380" y="40" width="80" height="26" rx="4"/></g><g style="fill:var(--c-model)"><rect x="20" y="72" width="200" height="26" rx="4"/><rect x="380" y="72" width="200" height="26" rx="4"/></g><g style="fill:var(--c-defense)"><rect x="20" y="104" width="40" height="26" rx="4"/><rect x="380" y="104" width="40" height="26" rx="4"/></g>
<g style="fill:none;stroke:var(--c-attack);stroke-dasharray:4 4"><rect x="102" y="40" width="118" height="26" rx="4"/><rect x="62" y="104" width="158" height="26" rx="4"/></g><g style="fill:var(--c-attack);font-size:12px"><text x="136" y="57">놀고 있음</text><text x="112" y="121">놀고 있음</text></g>
<g style="fill:var(--c-paper)"><rect x="224" y="40" width="100" height="26" rx="4"/><rect x="462" y="40" width="100" height="26" rx="4"/></g><g style="fill:var(--c-mem)"><rect x="224" y="72" width="120" height="26" rx="4"/><rect x="422" y="104" width="120" height="26" rx="4"/></g>
<path d="M20 150H344M380 150H700" style="stroke:var(--border);stroke-width:2"/><path d="M344 142v16M582 142v16" style="stroke:var(--primary);stroke-width:2"/><g style="fill:var(--secondary);font-size:12.5px"><text x="344" y="176" text-anchor="end">여기서 모두 끝남</text><text x="582" y="176" text-anchor="middle">훨씬 일찍 끝남</text></g></svg>{{< /diagram >}}

묶음이 늘 차 있으면 한 번 읽은 weight를 더 많은 사람이 나눠 씁니다. [GPU 구조](/foundations/gpu-architecture/)에서 본 메모리 문제가 줄어듭니다.

## 메모리를 조각내서 나눠 주기

사람을 더 태우려면 KV cache 자리가 필요합니다. 예전에는 요청마다 가장 긴 답에 맞춰 자리를 미리 잡았습니다. 200 token에서 끝나도 2,048 token 자리를 차지합니다. vLLM 논문에 따르면 기존 시스템에서 실제로 쓰이는 메모리는 20.4~38.2%뿐이었습니다.

vLLM은 운영체제에서 답을 빌려 왔습니다. 메모리를 작은 조각으로 나누고 필요할 때마다 하나씩 줍니다. 식당으로 치면 단체 손님이 온다고 연회장을 통째로 내주지 않고, 사람이 도착할 때마다 빈 테이블을 하나씩 내줍니다. 테이블이 떨어져 있어도 누가 어느 일행인지 적어 둔 표가 있으면 됩니다. 이름은 PagedAttention입니다. 운영체제를 배운 적이 있다면 아래 표로 짝을 맞춰 보세요.

| 운영체제 | vLLM |
|---|---|
| page | KV block (token 여러 개 묶음) |
| process | 요청(sequence) |
| page table | block table |
| 공유 메모리, copy-on-write | 같은 prefix의 block을 여러 요청이 공유 |

낭비를 줄인 만큼 묶음을 키워서 같은 시간에 2~4배 많은 요청을 처리했다고 합니다.

## 같은 앞부분은 같이 쓰기

조각으로 관리하면 나눠 쓰기도 쉬워집니다. 회사가 챗봇에 미리 넣어 두는 지시문을 system prompt라고 하는데, 모든 요청이 같은 지시문으로 시작합니다. 그 조각을 하나만 두고 함께 가리키면 사람 수만큼 복사하지 않아도 됩니다. SGLang은 대화의 갈림길을 나무 모양으로 기억해서 가장 긴 공통 앞부분을 저절로 찾습니다.

{{< widget name="cache-timing" >}}

그림에서 cache 정책을 전역 공유로 두어 보세요. 공격자가 응답 시간만으로 다른 사용자의 prompt를 맞힙니다. 조직이나 사용자 단위로 나누면 시간 차이가 사라집니다. 어디까지 같이 쓰느냐가 곧 보안의 경계가 됩니다. 실제 API를 조사한 결과는 [Prompt Cache Audit 노트](/papers/prompt-cache-audit/)에 있습니다.

## 읽는 GPU와 쓰는 GPU를 나누기

prompt를 읽는 일(prefill)은 계산이, 답을 쓰는 일(decode)은 메모리가 발목을 잡습니다. 한 GPU에서 섞으면 서로 방해합니다. 누가 100쪽짜리 문서를 넣으면 그것을 다 읽을 때까지 다른 사람의 글이 멈춥니다. 마트 계산대에서 카트를 가득 채운 손님 뒤에 서 본 적이 있다면 어떤 느낌인지 알 겁니다.

Sarathi-Serve는 긴 문서를 잘라서 다른 사람의 글 사이에 조금씩 끼워 넣습니다. DistServe는 읽는 GPU와 쓰는 GPU를 따로 두고 KV cache를 넘겨줍니다. 그래서 서비스의 속도도 두 가지로 나눠 잽니다.

| 지표 | 뜻 | 좌우하는 단계 |
|---|---|---|
| TTFT (time to first token) | 첫 글자가 나올 때까지 | prefill |
| TPOT (time per output token) | 그다음 글자들의 간격 | decode |

TTFT가 길면 "왜 답이 안 나오지" 하고 느끼고, TPOT가 길면 글자가 뚝뚝 끊겨 나온다고 느낍니다. 사람이 느끼는 답답함이 서로 다르니 따로 재고 따로 고칩니다.

## 최신 구조가 던진 숙제

linear attention을 섞은 모델은 읽은 내용을 단어별로 두지 않고 요약 하나에 섞어 둡니다. 단어별 칸이 없으니 조각으로 나눠 쓰지 못하고, 특정 지점의 상태를 통째로 저장해 둬야 합니다. MoE는 단어마다 다른 expert를 부르는 구조라서, 어느 expert가 바빠질지 미리 알 수 없어 GPU마다 일의 양이 흔들립니다. 1M token짜리 요청 하나는 서버 전체를 막을 수도 있습니다.

일부러 이런 요청을 보내는 공격도 있습니다. 아주 긴 글이나 끝없이 생각하게 만드는 질문으로 GPU를 독차지합니다. OWASP LLM Top 10은 Unbounded Consumption이라는 항목으로 따로 다룹니다. 요청마다 token 수를 제한하고, 사용자마다 사용량과 시간에 한도를 두는 것이 기본 방어입니다.
