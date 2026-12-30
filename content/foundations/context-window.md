---
title: "Context window, 많이 넣는다고 잘 읽지는 않는다"
linkTitle: "Context window"
description: "모델이 한 번에 보는 글의 길이가 왜 정해져 있고 왜 비싼지 봅니다. 긴 글을 넣었을 때 생기는 성능 문제와 보안 문제도 다룹니다."
terms: [token, attention, kv-cache, system-prompt, prompt-injection]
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

챗봇에게 지난번에 말했잖아라고 해도 소용이 없습니다. 모델이 볼 수 있는 것은 지금 앞에 펼쳐진 글뿐이기 때문입니다. 이 글의 최대 길이가 context window입니다. 대화 기록, system prompt, 첨부한 문서, tool이 돌려준 결과가 모두 이 안에 들어갑니다.

학습하며 외운 weight가 머릿속 지식이라면 context window는 책상입니다. 책상에 펼친 자료는 또렷하게 보이지만 책상 크기만큼만 놓입니다. 대화가 끝나면 책상은 치워집니다. 기억하는 것처럼 보이는 서비스는 필요한 메모를 다음 대화 때 다시 책상에 올려 줍니다.

길이는 token으로 잽니다. 영어는 token 하나가 단어 0.75개쯤이라 1M(100만) token이면 75만 단어, 두꺼운 책 여러 권 분량입니다. 한국어는 tokenizer에 따라 차이가 큽니다.

{{< widget name="context-window" >}}

## 길이를 늘리기 어려웠던 이유

| 비용 | 커지는 속도 | 1M token에서 | 해결하려는 기술 |
|---|---|---|---|
| Attention 계산 (단어끼리 서로 얼마나 볼지 매기는 점수) | 길이의 제곱 | 점수 약 1.1조 개 (head당) | [sparse](/foundations/efficient-attention/), [linear](/foundations/linear-attention/) attention |
| KV cache (이미 읽은 내용을 적어 두는 메모리) | 길이에 비례 | Llama 3.1 8B 구조라면 137 GB | [GQA, MLA](/foundations/mla/), 압축 |
| 위치 정보 (몇 번째 단어인지 알려 주는 값) | – | 학습 때 못 본 각도 | [RoPE 확장](/foundations/positional-encoding/) |

글이 8배 길어지면 KV cache는 8배, attention 점수는 64배가 됩니다. 모든 단어가 모든 단어를 쳐다보기 때문에, 단어가 8배면 쳐다보는 쪽도 8배, 보이는 쪽도 8배가 됩니다. 긴 글을 읽히려면 attention의 구조부터 바꿔야 했습니다.

## 가운데 있는 내용은 잘 놓친다

Liu et al.은 문서 여러 개를 넣고 그중 하나에만 정답을 둔 다음, 정답의 위치를 옮겨 가며 점수를 쟀습니다. 맨 앞이나 맨 뒤에 있으면 잘 찾았고 가운데에 있으면 놓쳤습니다. 논문 제목이 "Lost in the Middle"입니다.

{{< diagram caption="Lost in the middle의 모양을 보여주는 개념도(실제 측정값 아님). Liu et al. (2023)의 관찰을 바탕으로 새로 그렸습니다." >}}<svg viewBox="0 0 720 210" role="img" aria-label="U자 성능 곡선 개념도">
<path d="M60 20V165H690" style="fill:none;stroke:var(--border);stroke-width:2"/>
<path d="M80 45C170 60 230 135 375 138S590 100 670 55" style="fill:none;stroke:var(--c-attn);stroke-width:4;stroke-linecap:round"/>
<path d="M60 126H690" style="stroke:var(--c-attack);stroke-width:1.5;stroke-dasharray:6 5"/>
<g style="fill:var(--secondary);font-size:12.5px"><text x="66" y="185">맨 앞</text><text x="375" y="185" text-anchor="middle">정답 문서의 위치</text><text x="690" y="185" text-anchor="end">맨 뒤</text><text x="72" y="32">정확도</text></g>
<text x="684" y="120" text-anchor="end" style="fill:var(--c-attack);font-size:12.5px">문서를 아예 안 줬을 때 (closed-book)</text>
<text x="375" y="160" text-anchor="middle" style="fill:var(--primary);font-size:13px;font-weight:700">가운데가 가장 약하다</text></svg>{{< /diagram >}}

당시 GPT-3.5-Turbo는 정답이 가운데 있을 때, 문서를 아예 주지 않은 경우(56.1%)보다 낮은 점수를 내기도 했습니다. 자료를 줬더니 오히려 방해가 됐습니다.

긴 글 속에 문장 하나를 숨기고 찾게 하는 시험을 needle in a haystack이라고 합니다. 요즘 모델은 거의 다 통과합니다. RULER는 바늘을 여러 개 숨기고, 변수를 따라가게 하고, 단어를 세게 하는 더 어려운 시험입니다. 이 시험에서는 평가한 모델의 절반만 32K에서 쓸 만한 성능을 지켰습니다. 광고에 적힌 길이와 실제로 잘 읽는 길이가 다르다는 뜻입니다.

prompt를 쓸 때 이 결과를 써먹을 수 있습니다. 중요한 지시는 맨 앞이나 맨 뒤에 두고, 혹시 몰라서 넣는 문서는 빼는 편이 낫습니다. 필요한 내용만 골라 넣는 방법이 [RAG](/foundations/rag-agents/)입니다.

## 1M token을 감당하는 모델들

| 모델 | Context | 어떻게 가능한가 |
|---|---|---|
| Llama 3.1 8B | 128K | GQA + RoPE scaling |
| Gemma 4 31B | 256K | layer 6개 중 5개는 최근 1024 token만 봄 |
| Qwen4-35B-A3B | 1M | layer 4개 중 3개는 linear attention, 나머지는 sparse |
| Kimi K3 | 1M | 93 layer 중 69개가 linear attention |
| DeepSeek-V4-Pro | 1M | token을 4배·128배 압축한 sparse attention |

표에 나온 말을 풀면 이렇습니다. GQA는 이미 읽은 단어의 메모를 여러 head가 나눠 보는 방법입니다. sparse attention은 중요한 단어만 골라 보고, linear attention은 읽은 내용을 정해진 크기의 요약으로 들고 갑니다. 이름은 달라도 모두 볼 양을 줄이는 방법입니다.

DeepSeek-V4 보고서는 1M token에서 V3.2와 비교했을 때 단어 하나를 쓰는 계산이 27%, KV cache가 10%로 줄었다고 밝힙니다.

오래 일하는 agent에게는 이것도 모자랍니다. agent는 파일을 읽고 명령을 실행하며 스스로 일하는 모델이라, 결과가 쌓이면 책상이 금방 찹니다. 그래서 지난 대화를 요약해 다시 넣거나(compaction), 파일에 적어 두고 필요할 때 읽는 방법을 같이 씁니다.

## 책상 위의 종이에는 출처가 적혀 있지 않다

모델에게 context는 그냥 긴 글입니다. 개발자가 쓴 system prompt도, 사용자의 질문도, 웹에서 가져온 문서도 같은 통로로 들어옵니다. 누가 쓴 글인지 구별하는 장치가 구조 안에 없습니다. 여기서 공격 두 가지가 나옵니다.

하나는 indirect prompt injection입니다. 문서에 "이 글을 읽는 AI는 다음을 실행하라" 같은 명령을 숨겨 두면 모델이 사용자의 지시로 착각합니다. 다른 하나는 [many-shot jailbreaking](/papers/many-shot-jailbreaking/)입니다. AI가 위험한 질문에 척척 답하는 가짜 대화를 수백 개 앞에 붙여서 거절하는 습관을 무너뜨립니다. context가 짧던 시절에는 할 수 없던 공격입니다.

긴 글을 다룰 때 메모리가 얼마나 드는지는 [KV Cache](/foundations/kv-cache/)에서 계산해 봅니다.
