---
title: "Doc-REFRAG: Rethinking Multimodal Document Retrieval-Augmented Generation"
title_ko: "Doc-REFRAG, 문서 사진 20장에서 필요한 곳만 자세히 보기"
nav: "Doc-REFRAG (문서 이미지)"
date: 2026-12-30
kind: theory
group: rag
field: "RAG · VLM"
arxiv: "2608.30163"
authors: "Ruofan Hu, Shengyang Xu, Minjie Hong, Xiaoda Yang, Sashuai Zhou, Ke Lei, Tao Jin, Zhou Zhao"
venue: "EMNLP 2026"
year: 2026
status: done
difficulty: 3
targets: [rag, context]
keywords: ["multimodal RAG", "visual token compression", "GRPO"]
contribution: "문서 이미지를 거칠게 압축해 두고, 질문과 관련된 부분만 원래 token으로 되돌립니다."
foundations: [vlm, rag-deep-dive, reasoning-rl, rag-2026]
concepts: [rag, vlm, context-window]
description: "표와 차트가 든 문서를 사진으로 찾아 읽는 RAG입니다. 모든 쪽을 흐리게 훑고 질문에 필요한 부분만 또렷하게 펼쳐, 이미지 token을 절반 아래로 줄였습니다."
terms: [rag, vlm, token, grpo, context-window]
tldr: "이미지 token 세 개를 하나로 줄여 두고, 작은 선택기가 고른 20%만 원래대로 펼칩니다. 한 장에 약 150 token으로 기존 모델보다 정확하게 답했습니다."
links:
  - { name: "학회 본문 PDF", url: "https://aclanthology.org/2026.emnlp-main.377.pdf" }
code:
  repo: "Collab-Gen/Doc-REFRAG"
  license: "MIT"
  branch: "b6a722baf1a7413e1edcd9cb3ac86ffdf1bfc707"
  files:
    - { path: "docrefrag/selector.py", fn: "ChunkSelector", line: 22, what: "질문을 보고 어느 부분을 펼칠지 점수를 매기는 작은 Transformer입니다." }
    - { path: "docrefrag/chunker.py", fn: "assemble_expanded_sequence", line: 50, what: "펼친 부분과 압축한 부분을 원래 순서대로 이어 붙입니다." }
    - { path: "docrefrag/chunker.py", fn: "ChunkCompressor", line: 18, what: "이미지 token 여러 개를 하나로 줄입니다." }
  reimpl: true
  note: "아래 예제는 논문의 설정으로 이미지 한 장의 token 수를 계산합니다."
tags: [rag, vlm, multimodal]
---

보고서에서 답이 표나 그래프에 있으면 글자만 뽑아서는 놓치기 쉽습니다. 그래서 문서를 쪽 단위 사진으로 두고 [VLM](/foundations/vlm/)에게 바로 보여 주는 RAG가 늘었습니다.

문제는 양입니다. VLM은 그림도 token이라는 조각으로 바꿔 읽는데, 그림 한 장이 수백 조각이 됩니다. 이 논문의 실험처럼 질문마다 20쪽을 찾아 넣고 한 쪽에 324 token을 쓰면 사진만 6,480 token입니다. 한 쪽에 2,000 token 안팎을 쓰는 모델이라면 4만을 넘습니다. 그런데 답은 보통 어느 한 쪽의 한 귀퉁이에 있습니다.

사람은 이럴 때 전부 훑어본 다음 필요한 표만 가까이 들여다봅니다. Doc-REFRAG도 같은 방법을 씁니다.

## 흐리게 훑고, 고른 곳만 펼치기

{{< diagram caption="흐린 칸은 token 하나로 줄인 부분입니다. 질문과 관련된 칸만 원래의 token 세 개로 돌아옵니다." >}}<svg viewBox="0 0 720 170" role="img" aria-label="압축한 조각 가운데 일부만 원래 token으로 펼친다">
<g style="fill:var(--c-attn);opacity:.65"><rect x="20" y="24" width="14" height="40"/><rect x="37" y="24" width="14" height="40"/><rect x="54" y="24" width="14" height="40"/><rect x="78" y="24" width="14" height="40"/><rect x="95" y="24" width="14" height="40"/><rect x="112" y="24" width="14" height="40"/><rect x="136" y="24" width="14" height="40"/><rect x="153" y="24" width="14" height="40"/><rect x="170" y="24" width="14" height="40"/><rect x="194" y="24" width="14" height="40"/><rect x="211" y="24" width="14" height="40"/><rect x="228" y="24" width="14" height="40"/><rect x="252" y="24" width="14" height="40"/><rect x="269" y="24" width="14" height="40"/><rect x="286" y="24" width="14" height="40"/></g>
<path d="M312 44H392M384 38L392 44L384 50" style="stroke:var(--secondary);stroke-width:1.8;fill:none"/>
<g style="fill:var(--c-attn);opacity:.25"><rect x="412" y="24" width="24" height="40"/><rect x="444" y="24" width="24" height="40"/><rect x="540" y="24" width="24" height="40"/><rect x="572" y="24" width="24" height="40"/></g>
<g style="fill:var(--c-model)"><rect x="476" y="24" width="16" height="40"/><rect x="496" y="24" width="16" height="40"/><rect x="516" y="24" width="16" height="40"/></g>
<g style="fill:var(--primary);font-size:13px;font-weight:600;text-anchor:middle"><text x="160" y="92">원래 token 15개</text><text x="504" y="92">압축 4개 + 펼친 3개</text></g>
<g style="fill:var(--secondary);font-size:12.5px;text-anchor:middle"><text x="504" y="118">질문이 "3분기 매출"이면 매출 표가 있는 칸을 펼친다</text></g></svg>{{< /diagram >}}

이미지 encoder가 한 쪽을 324 token으로 바꾸면, 이웃한 token 세 개씩 묶어 하나로 줄입니다. 작은 선택기가 질문과 묶음을 함께 보고 20%를 고릅니다. 고른 묶음은 원래 token 세 개로 되돌리고 나머지는 줄인 채로 LLM에 넣습니다.

이미지 token을 줄이는 방법은 전에도 많았습니다. 다만 대부분 질문을 보지 않고, 글자가 빽빽한 곳을 중요하다고 여겼습니다. 질문이 여백 옆의 작은 각주를 묻는다면 엉뚱한 곳을 남기게 됩니다.

{{< eq tex="N = \frac{m}{k}\,(1 - p + p\,k)" caption="이미지 한 장이 차지하는 token 수. 논문의 설명을 식으로 옮겼습니다." >}}
m | 원래 token 수. 324입니다.
k | 하나로 묶는 token의 수. 기본값은 3입니다.
p | 원래대로 펼치는 비율. 답할 때는 0.2를 씁니다.
{{< /eq >}}

기본값을 넣으면 324 ÷ 3 = 108묶음이 나옵니다. 그중 80%는 token 하나로 남고 20%는 세 개로 펼쳐지니 108 × (0.8 + 0.2 × 3) = 151입니다. 원래의 절반이 안 됩니다. 코드로 다른 비율도 계산해 보겠습니다.

```python
def tokens(m=324, k=3, p=0.2):
    return m / k * (1 - p + p * k)

for k in (2, 3, 6):
    print(k, round(tokens(k=k), 1), round(tokens(k=k) * 20))
# 2 194.4 3888
# 3 151.2 3024
# 6 108.0 2160
```

논문이 적은 194, 약 150, 108 token과 맞습니다. 20쪽을 넣으면 6,480 token이 3,024 token으로 줄어듭니다.

## 어디를 펼칠지 배우는 법

정답 위치가 표시된 데이터는 거의 없습니다. 어느 칸을 펼쳐야 하는지 사람이 일일이 표시해 두지 않았기 때문입니다. 그래서 선택기는 강화학습으로 배웁니다. 여러 가지로 골라 보고, 고른 결과를 받은 LLM이 답을 맞히면 상을 줍니다. [GRPO](/foundations/reasoning-rl/)와 같은 방식입니다. LLM은 그대로 두고 선택기만 고칩니다.

{{< codenote repo="Collab-Gen/Doc-REFRAG" path="docrefrag/selector.py" fn="ChunkSelector" line="22" branch="b6a722baf1a7413e1edcd9cb3ac86ffdf1bfc707" >}}
질문 token을 평균 내어 하나로 만들고, 모든 쪽의 묶음 앞에 붙여 작은 Transformer에 넣습니다. 묶음마다 점수가 하나씩 나옵니다. 답할 때는 `select_top_t`가 점수 높은 순서로 자르고, 학습할 때는 `sample_top_t`가 무작위를 조금 섞어 여러 선택을 시험합니다.
{{< /codenote >}}

LLM도 미리 연습이 필요합니다. 압축한 token과 원래 token이 섞인 입력은 처음 보기 때문입니다. 연구진은 압축한 이미지에서 글자를 읽어 내는 훈련부터 시키고, 한 장에서 여러 장으로 난도를 올렸습니다. 글자 읽기 훈련을 빼면 정확도가 55.1%에서 19.7%로 무너졌습니다.

연습 문제도 새로 만들었습니다. DocLongRAG는 질문 34만 개에 평균 37.4장의 이미지를 붙인 데이터입니다. 대부분은 비슷해 보이지만 답이 없는 이미지입니다. 실제 검색 결과가 그렇기 때문입니다.

## 결과

여섯 가지 시험에서 질문마다 20장을 찾아 넣고 비교했습니다.

| 모델 | 한 장의 token | 평균 정확도 | 첫 token까지 |
|---|---|---|---|
| Qwen3-VL 8B | 약 512 | 51.3% | 5.91초 |
| Docopilot 8B | 약 2,304 | 50.9% | 1.81초 |
| DocOwl2 7B | 약 324 | 48.9% | 3.94초 |
| Doc-REFRAG 7B | 약 150 | 57.5% | 2.57초 |

펼칠 곳을 고르는 방법만 바꾼 실험도 재미있습니다. 아무 데나 펼치면 38.8%, 질문과 비슷한 곳을 고르는 ColQwen을 쓰면 53.6%, 강화학습한 선택기는 57.5%였습니다. 비슷해 보이는 곳과 답에 도움이 되는 곳은 조금 다릅니다.

정확도 57.5%는 아직 열 문제에 네 문제를 틀리는 수준입니다. 데이터는 영어 문서가 대부분이라 한국어 스캔 문서에서도 통하는지는 따로 재 봐야 합니다.

## 보안에서 보면

선택기는 새로운 관문입니다. 펼치지 않은 부분은 흐린 채로 지나가니, 숫자 하나를 바꾼 위조 문서가 있어도 그 칸이 뽑히지 않으면 모델이 알아채기 어렵습니다. 반대로 공격자는 선택기의 눈에 띄도록 문서를 꾸며 자기 문장을 펼치게 하려 들 수 있습니다. 논문은 이런 공격을 다루지 않았습니다.

사진으로 읽는 RAG에서는 글자만 검사하는 필터가 소용없다는 점도 기억해 둘 만합니다. 이미지 속 지시문은 [VLM](/foundations/vlm/)이 직접 읽습니다.
