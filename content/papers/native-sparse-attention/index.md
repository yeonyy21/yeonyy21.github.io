---
title: "Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention"
title_ko: "Native Sparse Attention, 긴 글을 훑고 고르고 가까이 읽기"
nav: "Native Sparse Attention"
date: 2026-12-31T10:17:00+09:00
kind: theory
field: "Attention · Architecture"
arxiv: "2502.11089"
authors: "Jingyang Yuan 외 (DeepSeek-AI)"
venue: "ACL 2025 Best Paper"
year: 2025
status: done
difficulty: 4
targets: [attention, kv-cache]
keywords: ["sparse attention", "long context", "block selection", "hardware-aligned"]
contribution: "요약본, 골라낸 원문, 최근 원문 세 갈래로 나눠 읽는 sparse attention을 처음부터 학습에 넣고, GPU가 빠르게 읽을 수 있는 묶음 단위로 설계했습니다."
foundations: [efficient-attention, kv-cache, gpu-architecture]
concepts: [attention, kv-cache]
description: "6만 5천 단어를 전부 보지 않고 5,632개만 읽습니다. 무엇을 읽을지 정하는 세 갈래와 그 계산을 따라가고, 왜 처음부터 이렇게 학습해야 하는지 봅니다."
terms: [sparse-attention, sliding-window, attention, kv-cache, gqa]
tldr: "긴 글을 묶음으로 요약해 훑고, 중요한 묶음만 원문으로 읽고, 최근 단어는 그대로 읽습니다. 64K 길이에서 읽는 양이 11.6분의 1로 줄어듭니다."
links:
  - { name: "ACL 2025 수상 목록", url: "https://2025.aclweb.org/program/awards/" }
  - { name: "비공식 구현 (lucidrains)", url: "https://github.com/lucidrains/native-sparse-attention-pytorch" }
code:
  repo: "lucidrains/native-sparse-attention-pytorch"
  license: "MIT"
  branch: "83fa271c21a0db35ef10d38d1d50aba8a09d3c69"
  files:
    - { path: "native_sparse_attention_pytorch/native_sparse_attention.py", fn: "SparseAttention", line: 188, what: "세 갈래와 gate를 한 class에 모은 비공식 구현. DeepSeek이 공개한 코드는 아닙니다." }
  reimpl: true
tags: [attention, long-context, architecture]
---

두꺼운 책으로 시험을 준비할 때 모든 쪽을 똑같이 읽지는 않습니다. 목차와 요약으로 전체를 훑고, 관련 있는 장만 펼쳐 자세히 읽습니다. 방금 읽던 쪽은 아직 눈앞에 있습니다.

보통 attention은 단어 하나를 쓸 때마다 앞의 모든 단어를 봅니다. 앞에 6만 5천 단어가 있으면 6만 5천 개를 전부 메모리에서 꺼냅니다. 논문은 글이 64K 길이일 때 걸리는 시간의 70~80%가 attention 계산이라고 추정합니다. NSA는 이 일을 책 읽는 방식으로 바꿨습니다.

## 세 갈래로 읽기

{{< diagram caption="앞 글을 세 가지 방식으로 읽고, gate로 비중을 정해 더합니다." >}}
<svg viewBox="0 0 680 212" role="img" aria-label="요약, 선택, 최근 글 세 갈래 읽기">
<g font-size="13" fill="var(--primary)">
<text x="8" y="34">훑기</text><text x="8" y="90">고르기</text><text x="8" y="146">최근 글</text>
<g fill="var(--c-mem)" opacity=".75"><rect x="80" y="18" width="24" height="22" rx="3"/><rect x="134" y="18" width="24" height="22" rx="3"/><rect x="188" y="18" width="24" height="22" rx="3"/><rect x="242" y="18" width="24" height="22" rx="3"/><rect x="296" y="18" width="24" height="22" rx="3"/><rect x="350" y="18" width="24" height="22" rx="3"/><rect x="404" y="18" width="24" height="22" rx="3"/><rect x="458" y="18" width="24" height="22" rx="3"/></g>
<g fill="none" stroke="var(--border)"><rect x="70" y="74" width="432" height="22" rx="3"/><rect x="70" y="130" width="432" height="22" rx="3"/></g>
<g fill="var(--c-attn)" opacity=".8"><rect x="70" y="74" width="52" height="22" rx="3"/><rect x="232" y="74" width="52" height="22" rx="3"/><rect x="394" y="74" width="108" height="22" rx="3"/></g>
<rect x="420" y="130" width="82" height="22" rx="3" fill="var(--c-defense)" opacity=".8"/>
<text x="516" y="34">묶음마다 요약 하나</text><text x="516" y="90">중요한 묶음의 원문</text><text x="516" y="146">바로 앞 512개</text>
<text x="70" y="190" fill="var(--secondary)">글의 처음</text><text x="456" y="190" fill="var(--secondary)">지금</text></g>
<path d="M136 185 L446 185" stroke="var(--secondary)" stroke-width="1.2"/>
</svg>
{{< /diagram >}}

훑기는 단어 32개를 vector 하나로 줄입니다. 16개씩 옮겨 가며 줄이니 앞뒤 묶음이 절반씩 겹칩니다. 고르기는 훑기에서 나온 점수를 그대로 이용해 점수가 높은 묶음의 원문을 읽습니다. 묶음 하나가 단어 64개이고 모두 16개 묶음을 봅니다. 맨 처음 묶음과 바로 앞 두 묶음은 항상 들어갑니다. 최근 글은 바로 앞 512개를 빠짐없이 봅니다.

글이 65,536 단어일 때 읽는 양을 더해 보겠습니다.

| 갈래 | 계산 | 읽는 개수 |
|---|---|---|
| 훑기 | 65,536 ÷ 16 | 4,096 |
| 고르기 | 16 × 64 | 1,024 |
| 최근 글 | 512 | 512 |
| 합계 | | 5,632 |

65,536을 5,632로 나누면 11.6입니다. 글이 8,192 단어면 2,048개를 읽어 4배 줄어듭니다. 고르기와 최근 글은 길이와 상관없이 1,536개로 고정되니 글이 길수록 이득이 커집니다.

## 왜 단어가 아니라 묶음으로 고를까

중요한 단어만 하나씩 골라내면 더 정확할 것 같습니다. GPU에서는 그렇게 하면 느립니다. GPU는 메모리에서 이웃한 자료를 한꺼번에 가져올 때 빠르고, 여기저기 흩어진 숫자를 하나씩 모을 때는 계산할 시간보다 기다리는 시간이 길어집니다. 창고에서 상자째 꺼내는 일과 상자마다 물건 하나씩 꺼내는 일의 차이입니다.

연구팀은 묶음 단위로 움직이는 GPU 코드를 직접 짰고, 64K 길이에서 앞으로 계산은 최대 9.0배, 학습에 필요한 거꾸로 계산은 6.0배 빨라졌습니다. 앞에서 본 11.6배는 글을 한 단어씩 써 나갈 때 메모리에서 읽는 양으로 계산한 기대 값입니다.

## 처음부터 이렇게 배운 모델

전에도 덜 읽는 방법은 많았습니다. 대부분 보통 attention으로 다 배운 모델에 나중에 끼워 넣었습니다. 모든 쪽을 읽으며 공부한 사람에게 시험 날 갑자기 요약본만 주는 상황이라 점수가 떨어집니다. NSA의 이름에 native가 붙은 이유가 여기 있습니다. Pretraining부터 세 갈래로 읽으며 배웁니다.

27B 모델로 긴 글 시험(LongBench)을 본 평균입니다.

| 방법 | 언제 끼워 넣었나 | 평균 |
|---|---|---|
| H2O | 학습이 끝난 뒤 | 0.303 |
| InfLLM | 학습이 끝난 뒤 | 0.383 |
| Quest | 학습이 끝난 뒤 | 0.392 |
| Exact-Top (점수를 다 계산하고 상위만 사용) | 학습이 끝난 뒤 | 0.423 |
| 보통 attention | | 0.437 |
| NSA | 처음부터 | 0.469 |

덜 읽었는데 다 읽은 모델보다 점수가 높습니다. 일반 시험 아홉 개의 평균도 0.456으로 보통 attention의 0.443보다 조금 앞섭니다. 다만 과목마다 엇갈려서 MMLU와 MBPP에서는 NSA가 약간 낮습니다. 필요 없는 단어에 시선을 나누지 않은 덕분일 텐데, 논문이 그 이유를 따로 떼어 증명하지는 않았습니다.

## 코드로 읽기

DeepSeek은 이 논문의 코드를 공개하지 않았습니다. 아래는 널리 쓰이는 비공식 구현입니다.

{{< codenote repo="lucidrains/native-sparse-attention-pytorch" path="native_sparse_attention_pytorch/native_sparse_attention.py" fn="SparseAttention" line="188" branch="83fa271c21a0db35ef10d38d1d50aba8a09d3c69" >}}
`compress_block_size`, `sliding_window_size` 같은 이름이 위의 세 갈래와 하나씩 대응합니다. 444번째 줄의 `importance_scores`를 보면 훑기에서 이미 계산한 점수를 고르기에 다시 쓰는 것을 확인할 수 있습니다.
{{< /codenote >}}

## 그 뒤의 모델

묶음을 고르는 생각은 DeepSeek의 다음 모델로 이어집니다. [DeepSeek-V4 해부](/papers/deepseek-v4/)에서 그 뒤의 sparse attention이 어떻게 달라졌는지 볼 수 있습니다. 고르는 단계를 없애고 모든 내용을 정해진 크기에 눌러 담는 길을 택한 쪽이 [linear attention](/foundations/linear-attention/)입니다.

## 보안을 공부하는 사람에게

읽을 곳을 고르는 모델에서는 뽑히지 않은 묶음의 원문이 그 순간 사용되지 않습니다. 긴 문서 한가운데에 있는 규칙이 요약본에만 남고 원문은 빠졌다면 모델은 규칙을 흐릿하게만 압니다. 공격자가 점수를 높게 받는 문장을 잔뜩 넣어 16자리를 차지하는 상황도 생각해 볼 만합니다. 안전 시험을 짧은 prompt로만 치르면 이런 문제는 드러나지 않습니다. 규칙의 위치와 글의 길이를 바꿔 가며 재야 합니다.
