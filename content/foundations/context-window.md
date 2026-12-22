---
title: "Context Window — 1M token을 넣는 것과 쓰는 것은 다르다"
linkTitle: "Context Window"
description: "Context window가 무엇이고 왜 비싼지, lost in the middle과 RULER가 보여준 한계, 그리고 긴 context가 여는 공격 표면까지."
weight: 40
stage: 4
icon: "🪟"
components: [context]
widgets: [context-window]
models: [llama-3.1-8b, qwen4-35b-a3b, deepseek-v4-pro, kimi-k3, gemma-4-31b]
refs:
  papers:
    - { t: "Lost in the Middle: How Language Models Use Long Contexts", who: "Liu et al.", y: 2023, arxiv: "2307.03172", note: "정답의 위치에 따라 성능이 U자로 변한다는 관찰." }
    - { t: "RULER: What's the Real Context Size of Your Long-Context Language Models?", who: "Hsieh et al.", y: 2024, arxiv: "2404.06654", note: "'지원하는 길이'와 '실제로 쓸 수 있는 길이'를 구분하는 benchmark." }
    - { t: "DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence", who: "DeepSeek-AI", y: 2026, arxiv: "2606.19348", notepage: "/papers/deepseek-v4/", note: "1M context를 실용적인 비용으로 만들기 위한 구조 전체." }
---

**Context window는 모델이 한 번의 계산에서 볼 수 있는 token의 최대 개수입니다.** 모델에게는 이것이 "지금 눈앞에 펼쳐진 전부"입니다. 대화 기록, system prompt, 첨부한 문서, tool의 결과가 모두 이 안에 들어와야 합니다. 2026년에는 1M token이 흔해졌지만, 넣을 수 있다고 해서 잘 쓰는 것은 아닙니다.

## 1. 쉬운 비유: 책상과 도서관

{{< analogy title="책상 위에 있는 것만 볼 수 있다" >}}
- **Weight** = 오래전에 공부해서 머릿속에 남은 지식. 넓지만 흐릿하고, 바뀌지 않습니다.
- **Context window** = 지금 **책상 위**에 펼쳐 둔 자료. 또렷하게 볼 수 있지만 책상 크기만큼만 놓을 수 있습니다.

대화가 끝나면 책상은 치워집니다. "지난번에 말했잖아"가 통하지 않는 이유입니다. 기억하는 것처럼 보이는 서비스는 필요한 메모를 다시 책상에 올려 주는 것뿐입니다.
{{< /analogy >}}

영어는 대략 token 하나가 단어 0.75개 정도라서 1M token이면 약 75만 단어, 두꺼운 책 여러 권 분량입니다. 한국어는 tokenizer에 따라 차이가 큽니다.

{{< widget name="context-window" >}}

## 2. 왜 늘리기 어려웠나: 세 가지 비용

| 비용 | 커지는 속도 | 1M token에서 | 해결하려는 기술 |
|---|---|---|---|
| Attention 계산 | n² | 점수 약 1.1조 개 (head당) | [sparse](/foundations/efficient-attention/), [linear](/foundations/linear-attention/) attention |
| KV cache | n | Llama 3.1 8B 구조라면 137 GB | [GQA, MLA](/foundations/mla/), 압축 |
| 위치 정보 | – | 학습 때 못 본 각도 | [RoPE 확장](/foundations/positional-encoding/) |

n이 8배가 되면 KV cache는 8배, attention 점수는 **64배**가 됩니다. 긴 context 경쟁이 곧 attention 구조 경쟁이 된 이유입니다.

## 3. 넣을 수 있다 ≠ 쓸 수 있다

### Lost in the middle

Liu et al.은 문서 여러 개를 넣고 그중 **하나에만** 정답을 둔 다음, 그 위치를 바꿔 가며 성능을 쟀습니다. 결과는 "U-shaped performance curve"였습니다. 정답이 **맨 앞이나 맨 뒤**에 있으면 잘 찾지만, **가운데**에 있으면 놓칩니다.

{{< diagram caption="Lost in the middle의 모양을 보여주는 개념도(실제 측정값 아님). Liu et al. (2023)의 관찰을 바탕으로 새로 그렸습니다." >}}<svg viewBox="0 0 720 210" role="img" aria-label="U자 성능 곡선 개념도">
<path d="M60 20V165H690" style="fill:none;stroke:var(--border);stroke-width:2"/>
<path d="M80 45C170 60 230 135 375 138S590 100 670 55" style="fill:none;stroke:var(--c-attn);stroke-width:4;stroke-linecap:round"/>
<path d="M60 126H690" style="stroke:var(--c-attack);stroke-width:1.5;stroke-dasharray:6 5"/>
<g style="fill:var(--secondary);font-size:12.5px"><text x="66" y="185">맨 앞</text><text x="375" y="185" text-anchor="middle">정답 문서의 위치</text><text x="690" y="185" text-anchor="end">맨 뒤</text><text x="72" y="32">정확도</text></g>
<text x="684" y="120" text-anchor="end" style="fill:var(--c-attack);font-size:12.5px">문서를 아예 안 줬을 때 (closed-book)</text>
<text x="375" y="160" text-anchor="middle" style="fill:var(--primary);font-size:13px;font-weight:700">가운데가 가장 약하다</text></svg>{{< /diagram >}}

당시 GPT-3.5-Turbo는 정답이 가운데 있을 때 **문서를 아예 주지 않은 경우(56.1%)보다도** 나쁜 점수를 내기도 했습니다. 자료를 줬는데 오히려 방해가 된 것입니다.

### RULER: 진짜 context 크기 재기

긴 글 속에 문장 하나를 숨기고 찾게 하는 시험을 *needle in a haystack*이라고 합니다. 이 시험은 이제 거의 모든 모델이 통과합니다. RULER는 더 어렵게 만들었습니다. 바늘을 여러 개 숨기고, 변수를 따라가며 추적하게 하고, 단어를 세게 합니다. 이렇게 재면 많은 모델이 광고한 길이보다 훨씬 일찍 무너집니다. 논문은 평가한 모델 중 **절반만이 32K에서 만족스러운 성능을 유지**했다고 보고합니다.

{{< callout type="insight" title="실전 요령" >}}
- 가장 중요한 지시는 **맨 앞과 맨 뒤**에 둡니다.
- 관련 없는 문서를 "혹시 몰라서" 넣지 않습니다. 방해물도 비용입니다.
- 길이가 아니라 **필요한 정보의 밀도**를 늘립니다. [RAG](/foundations/rag-agents/)가 하는 일이 이것입니다.
{{< /callout >}}

## 4. 2026년 모델에서는

| 모델 | Context | 어떻게 가능한가 |
|---|---|---|
| Llama 3.1 8B | 128K | GQA + RoPE scaling |
| Gemma 4 31B | 256K | layer 6개 중 5개는 최근 1024 token만 봄 |
| Qwen4-35B-A3B | 1M | layer 4개 중 3개는 linear attention, 나머지는 sparse |
| Kimi K3 | 1M | 93 layer 중 69개가 linear attention |
| DeepSeek-V4-Pro | 1M | token을 4배·128배 압축한 sparse attention |

DeepSeek-V4 보고서는 1M context에서 V3.2와 비교해 token 하나를 만드는 계산이 27%, KV cache가 **10%** 로 줄었다고 밝힙니다. 1M이 숫자 자랑이 아니라 실제로 쓸 수 있는 비용이 되었다는 뜻입니다.

긴 작업을 하는 agent는 그래도 부족합니다. 그래서 오래된 대화를 요약해 다시 넣는 **compaction**이나, 파일에 메모해 두고 필요할 때 읽는 방식을 함께 씁니다.

## 5. 보안에서 context window란

{{< callout type="attack" title="책상 위의 종이에는 출처가 적혀 있지 않다" >}}
모델에게 context는 그냥 긴 token 열입니다. system prompt도, 사용자의 말도, 웹에서 가져온 문서도 **같은 통로**로 들어옵니다. 여기서 두 가지 문제가 생깁니다.

1. **Indirect prompt injection**: 문서 안에 숨긴 명령을 지시로 착각합니다.
2. **[Many-shot jailbreaking](/papers/many-shot-jailbreaking/)**: 긴 context를 가짜 대화 수백 개로 채워 거절 습관을 덮어씁니다. context가 길어지면서 **새로 생긴** 공격입니다.
{{< /callout >}}

## 정리: 다음에 볼 것

- 긴 context의 메모리 비용: [KV Cache](/foundations/kv-cache/)
- n²를 줄이는 두 갈래: [Efficient Attention](/foundations/efficient-attention/), [Linear Attention](/foundations/linear-attention/)
