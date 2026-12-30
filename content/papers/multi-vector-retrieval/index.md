---
title: "Retrieval Needs Multivectors: An Exponential Separation"
title_ko: "문서 하나를 vector 하나로 줄이면 잃는 것"
nav: "Multi-vector 검색"
date: 2026-12-30
kind: theory
group: rag
field: "Retrieval · Embedding"
arxiv: "2608.21494"
authors: "Mihir Agarwal, Viraj Agrawal, Sabyasachi Basu, Ankit Garg, Kirankumar Shiragur"
venue: "arXiv 2026"
year: 2026
status: done
difficulty: 3
targets: [embedding, rag]
keywords: ["ColBERT", "MaxSim", "late interaction", "multi-vector"]
contribution: "조건이 여러 개인 질문에서는 vector 하나로 순위를 맞추기 어렵다는 것을 증명하고 시험 문제로 확인했습니다."
foundations: [tokenizer-embedding, rag-deep-dive, rag-2026]
concepts: [embedding, dot-product, reranker]
description: "보통의 embedding 검색은 문서 전체를 vector 하나로 요약합니다. 단어마다 vector를 남기는 ColBERT 방식이 왜 더 정확한지, 얼마나 더 무거운지 두 논문과 짧은 코드로 봅니다."
terms: [embedding, vector, retriever, reranker, bm25]
tldr: "조건이 여러 개 붙은 질문은 vector 하나에 담기 어렵습니다. 단어마다 vector를 남기고 가장 잘 맞는 짝을 찾으면 정확해지지만, 저장 공간이 수십 배로 늘어납니다."
links:
  - { name: "논문 HTML", url: "https://arxiv.org/html/2608.21494" }
  - { name: "SmallReason-ColBERT 논문", url: "https://arxiv.org/abs/2609.29652" }
  - { name: "ColBERT 원 논문", url: "https://arxiv.org/abs/2004.12832" }
code:
  repo: "DataScienceUIBK/SmallReason-ColBERT"
  license: "Apache-2.0"
  branch: "3490a2723ed2aa7c3ea3dcc524e93406cdcac6f5"
  files:
    - { path: "src/weighted_colbert.py", fn: "weighted_maxsim", line: 267, what: "질문의 단어마다 가장 비슷한 문서 단어를 찾고 중요도를 곱해 더합니다." }
    - { path: "src/weighted_colbert.py", fn: "ImportanceHead", line: 41, what: "질문의 단어마다 중요도를 매기는 아주 작은 층입니다." }
  reimpl: true
  note: "아래 예제는 단어마다 서로 다른 방향의 vector를 준 장난감입니다. 실제 모델은 비슷한 단어끼리 가까운 방향을 갖습니다."
tags: [rag, embedding, retrieval, colbert]
---

쇼핑몰에서 "빨간색이면서 방수되는 신발"을 찾는다고 해 보겠습니다. 상품 설명은 깁니다. 색, 소재, 무게, 용도가 모두 적혀 있습니다.

보통의 [embedding](/foundations/tokenizer-embedding/) 검색은 이 설명 전체를 숫자 한 줄, vector 하나로 요약합니다. 질문도 같은 방법으로 숫자 한 줄로 바꾸고, 두 줄이 얼마나 비슷한지로 순위를 매깁니다. 책 한 권을 한 문장으로 줄이는 일과 비슷해서 자세한 조건이 희미해집니다.

## 평균을 내면 무슨 일이 생기나

```python
import numpy as np

words = ["빨강", "방수", "신발", "가벼움", "통기성", "남성", "여름", "등산", "할인"]
V = {w: np.eye(len(words))[i] for i, w in enumerate(words)}

docs = {
    "조건에 맞는 등산화": ["빨강", "방수", "신발", "가벼움", "통기성", "남성", "여름", "등산"],
    "빨강만 강조한 신발": ["빨강", "빨강", "신발"],
}
query = ["빨강", "방수"]

def one_vector(ws):
    v = np.mean([V[w] for w in ws], axis=0)
    return v / np.linalg.norm(v)

def maxsim(q, d):                              # 질문 단어마다 가장 잘 맞는 짝을 찾는다
    return np.mean([max(V[a] @ V[b] for b in d) for a in q])

for name, d in docs.items():
    print(name, round(float(one_vector(query) @ one_vector(d)), 2), round(float(maxsim(query, d)), 2))
```

```text
조건에 맞는 등산화 0.5 1.0
빨강만 강조한 신발 0.63 0.5
```

가운데 숫자가 vector 하나로 비교한 점수입니다. 방수라는 말이 아예 없는 상품이 이겼습니다. 설명이 자세한 상품은 평균을 내면서 빨강과 방수가 옅어졌습니다.

마지막 숫자는 단어마다 vector를 남겨 비교한 점수입니다. 질문의 빨강은 문서의 빨강과, 방수는 방수와 짝을 지었습니다. 조건을 모두 만족한 상품이 1.0을 받습니다.

이 계산을 MaxSim이라고 부르고, 2020년의 [ColBERT](https://arxiv.org/abs/2004.12832)가 널리 알렸습니다. 문서의 vector를 미리 만들어 두고 비교만 나중에 하기 때문에 late interaction이라는 이름도 붙었습니다. 질문과 문서를 함께 읽는 reranker보다 빠르고, vector 하나짜리 검색보다 세밀합니다.

## 학습을 더 시키면 따라잡을까

"vector 하나짜리도 잘 가르치면 되지 않나"라는 반론이 있습니다. 이 논문은 두 가지로 답합니다.

먼저 수학입니다. 조건이 여러 개이고 조건마다 선택지가 여러 개인 질문을 만들면, vector 하나로 모든 순위를 맞추는 데 필요한 숫자의 개수가 지수로 늘어납니다. 조건마다 선택지가 둘이라면 조건 10개의 조합은 1,024가지이고, 20개면 100만 가지가 넘습니다. 지수로 늘어난다는 말은 이렇게 조건을 조금만 더해도 몇 배씩 불어난다는 뜻입니다.

여러 vector를 쓰면 훨씬 완만하게(다항식 정도로) 늘어납니다. 가르치는 방법의 문제가 아니라 담을 그릇의 크기 문제라는 뜻입니다. 물론 가장 어려운 경우를 두고 한 증명이라 일상적인 질문이 모두 그렇다는 말은 아닙니다.

다음은 시험입니다. "빨강이나 파랑이면서, 방수나 발수이면서"처럼 조건을 겹친 쇼핑 질문을 모아 ANDOR라는 문제를 만들었습니다.

| 상황 | 여러 vector가 앞선 정도 |
|---|---|
| 따로 가르치지 않았을 때 | 2~10배 |
| 양쪽 모두 이 문제로 fine-tuning한 뒤 | 상위 2개 Recall 기준 약 2배 |

Recall은 찾아야 할 문서 가운데 실제로 찾아낸 비율입니다. 상위 2개 기준이라면 결과를 두 개만 보여 줬을 때 그 안에 정답이 얼마나 들어 있었는지를 잽니다.

몸통 하나에 두 가지 출력을 달고 똑같이 가르친 모델에서도 차이가 남았습니다.

## 단어마다 무게가 다르다

질문이 길어지면 새 문제가 생깁니다. 코드와 오류 설명이 섞인 긴 질문에는 "안녕하세요"나 "그런데" 같은 단어도 많습니다. MaxSim은 모든 단어를 똑같이 셉니다.

EMNLP 2026의 [SmallReason-ColBERT](https://arxiv.org/abs/2609.29652)는 단어마다 중요도를 매기는 작은 층을 붙였습니다. parameter가 129개뿐입니다. 추론이 필요한 검색 시험 BRIGHT에서 3,200만 parameter 모델이 21.41점을 받아, 다섯 배 큰 모델의 22.62점에 다가갔습니다.

{{< codenote repo="DataScienceUIBK/SmallReason-ColBERT" path="src/weighted_colbert.py" fn="weighted_maxsim" line="267" branch="3490a2723ed2aa7c3ea3dcc524e93406cdcac6f5" >}}
위 예제의 `maxsim`에 단어별 중요도를 곱한 것입니다. 학습할 때는 중요도의 합으로 나누지 않고, 평가할 때만 나눕니다. 처음부터 나눠서 가르치면 학습이 멈춰 3.59점을 잃었다고 합니다.
{{< /codenote >}}

## 공짜는 아니다

300 token짜리 조각 하나를 저장한다고 해 보겠습니다. vector 하나로 줄이면 숫자 1,024개면 됩니다. 단어마다 128개짜리 vector를 남기면 38,400개로 37.5배입니다. 압축 기술로 많이 줄일 수 있지만 여전히 무겁습니다.

그래서 보통은 단계를 나눕니다. BM25와 가벼운 embedding으로 수백 개를 고르고, multi-vector로 수십 개를 추리고, 마지막에 reranker를 씁니다. 문서가 수만 개 이하라면 처음부터 multi-vector로 찾아도 부담이 크지 않습니다.

조건이 많은 질문이 자주 들어오는지부터 확인하세요. "휴가 규정 알려 줘" 같은 질문이 대부분이면 차이가 거의 보이지 않습니다. "2025년 이후, 본사 소속, 계약직의 병가"처럼 조건이 겹치면 효과가 납니다. 다만 연도나 소속처럼 딱 떨어지는 조건은 검색 모델에 기대지 말고 메타데이터로 먼저 거르는 편이 정확합니다.

## 보안에서 보면

vector를 많이 남기면 새는 정보도 많아집니다. [embedding에서 원문을 되살리는 공격](/atlas/)은 vector 하나로도 꽤 통했습니다. 단어마다 vector가 있으면 단서가 훨씬 많습니다. 벡터 DB를 원문과 같은 등급의 비밀로 다뤄야 하는 이유가 하나 더 늘었습니다.

검색의 다른 갈래가 궁금하다면 [2026년의 RAG](/foundations/rag-2026/)에서 지도를 볼 수 있습니다.
