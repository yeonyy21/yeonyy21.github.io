---
title: "Don't Read Everything: A Curvature-Conditioned Query for Linear Attention"
title_ko: "Linear attention에서 덜 섞인 답 꺼내기"
nav: "CCQ"
date: 2026-12-31T10:14:00+09:00
kind: theory
field: "Attention · Architecture"
arxiv: "2606.01294"
authors: "Dong Le 외"
venue: "EMNLP 2026 Best Paper"
year: 2026
status: done
difficulty: 5
targets: [attention, kv-cache]
keywords: ["linear attention", "query", "key covariance", "Gated DeltaNet"]
contribution: "Linear attention의 기억에 쓰는 방법이 아니라 읽는 방법을 고쳤습니다. 저장된 key들이 몰려 있는 방향을 질문에서 덜어 내어 찾고 싶은 항목이 덜 묻히게 했습니다."
foundations: [linear-attention, attention, efficient-attention]
concepts: [attention, qkv]
description: "Linear attention은 기억을 읽을 때 저장한 모든 것이 조금씩 딸려 나옵니다. 질문을 먼저 다듬어 이 문제를 줄인 EMNLP 2026 최우수 논문을 작은 예로 풀어 봅니다."
terms: [linear-attention, gated-deltanet, qkv, softmax, vector]
tldr: "크기가 정해진 기억에서 하나를 꺼내면 나머지도 섞여 나옵니다. 흔한 방향을 질문에서 빼고 읽었더니 숨긴 정보를 찾는 시험에서 최대 49점이 올랐습니다."
links:
  - { name: "공식 코드", url: "https://github.com/ledong0110/ccq" }
  - { name: "EMNLP 2026 수상 목록", url: "https://2026.emnlp.org/program/awards_papers/" }
code:
  repo: "ledong0110/ccq"
  license: "MIT"
  branch: "1bc821759de242e25679a0780100bdce597ca5d0"
  files:
    - { path: "ccq/ops/common/clean.py", fn: "_ccq_clean_q_fwd_kernel", line: 232, what: "질문을 다듬는 GPU 코드. GLA와 Gated DeltaNet이 함께 씁니다." }
  reimpl: true
tags: [linear-attention, architecture, long-context]
---

동창회 명단에서 친구를 찾는데 "안경 쓰고 키 큰 사람"이라고만 기억한다면 후보가 너무 많습니다. 모두에게 해당하는 특징을 빼고 "왼손잡이에 첼로를 하던 사람"을 떠올리면 금방 찾습니다. CCQ는 linear attention의 질문에 이 일을 해 줍니다.

[Linear attention](/foundations/linear-attention/)은 읽은 내용을 행렬 하나에 겹쳐 적습니다. 꺼낼 때는 질문 q를 곱합니다. 그러면 찾는 항목만 나오지 않고 q와 조금이라도 닮은 항목이 전부 딸려 나옵니다. 보통 attention에는 softmax가 있어서 가장 닮은 항목이 다른 것들을 눌러 줍니다. Linear attention은 빠르게 만드느라 이 경쟁을 없앴습니다.

[Gated DeltaNet](/papers/gated-deltanet/) 같은 앞선 연구는 기억에 적는 방법을 고쳤습니다. 무엇을 지우고 무엇을 바꿔 적을지 조절했습니다. 이 논문은 읽는 쪽을 고칩니다.

## 흔한 방향을 덜어 내기

{{< eq tex="\mathbf{q}^{\text{clean}} = \mathbf{q} - \lambda\,\boldsymbol{\Sigma}\,\mathbf{q}" >}}
\mathbf{q} | 원래 질문.
\boldsymbol{\Sigma} | 지금까지 저장한 key들이 어느 방향으로 많이 퍼져 있는지 적은 표(covariance). 글을 읽으면서 계속 고칩니다.
\lambda | 얼마나 덜어 낼지. 0과 1 사이이고 질문마다 모델이 정합니다.
{{< /eq >}}

Σq는 "질문 중에서 다른 key들도 많이 가진 성분"입니다. 이것을 빼면 질문에는 남다른 성분이 더 많이 남습니다.

이 모양은 softmax에서 왔습니다. Softmax의 경쟁을 맡은 부분을 간단한 곡선으로 어림하면 휘어진 정도가 정확히 key들의 covariance가 됩니다. 논문 제목의 curvature(곡률)가 그 뜻입니다. 잃어버린 경쟁을 싼값에 조금 되찾는 방법입니다.

## 숫자로 해 보기

Key 40개를 만들되 한 방향으로 길게 퍼지게 했습니다. 그중 하나를 질문으로 써서 읽고, 찾는 항목의 점수를 1로 맞춘 뒤 나머지 39개가 얼마나 딸려 나오는지 봤습니다.

| | 찾는 항목 | 나머지의 평균 크기 | 가장 큰 방해 |
|---|---|---|---|
| 그냥 읽기 | 1.00 | 0.32 | 0.61 |
| λ=1로 다듬고 읽기 | 1.00 | 0.25 | 0.53 |

```python
mu = K.mean(0)
Sigma = (K - mu).T @ (K - mu) / len(K)
q_clean = q - lam * Sigma @ q
score = K @ q_clean
```

방해가 줄었지만 사라지지는 않았습니다. Softmax를 흉내 낸 것이지 똑같이 만든 것은 아닙니다. Key마다 겹치는 양이 조금만 줄어도 key가 수천 개 쌓인 긴 글에서는 합이 크게 달라집니다.

## 논문의 결과

긴 글에 비밀번호나 숫자를 숨기고 찾는 시험에서 차이가 가장 큽니다. 1.3B 모델에서 오른 점수입니다.

| 시험 | 원래 모델 | CCQ를 붙여 오른 점수 |
|---|---|---|
| 비밀번호, 4K | GLA | +49.0 |
| 숫자, 8K | GLA | +29.4 |
| 긴 무작위 문자열, 4K | GLA | +35.6 |
| 긴 무작위 문자열, 4K | Gated DeltaNet | +40.6 |

학습은 4K 길이까지만 했으니 8K는 배운 적 없는 길이입니다. 보통 글에서의 효과는 작습니다. 문제 풀이 시험 일곱 개의 평균은 Gated DeltaNet에서 0.60점 올랐습니다. 긴 문서를 다루는 LongBench에서는 GLA에 붙였을 때 15.77점으로 1.70점 올랐는데, 점수 자체가 아직 낮습니다. 1.3B 모델이라는 점을 감안해서 읽어야 합니다.

공짜도 아닙니다. 기억해 둘 양이 50% 늘고, 학습 속도는 16%쯤, 글을 쓰는 속도는 35%쯤 느려집니다. 연구팀이 직접 밝힌 숫자입니다. 논문의 가장 큰 모델이 1.3B라서 수백억 parameter 모델에서도 이득이 비용보다 큰지는 더 지켜봐야 합니다.

{{< codenote repo="ledong0110/ccq" path="ccq/ops/common/clean.py" fn="_ccq_clean_q_fwd_kernel" line="232" branch="1bc821759de242e25679a0780100bdce597ca5d0" >}}
글을 조각으로 나눠 조각마다 동시에 질문을 다듬습니다. 조각 사이에 넘겨줘야 하는 값은 그때까지의 key 합뿐이라고 파일 앞쪽 주석이 설명합니다. 속도를 위한 코드라서 처음 읽을 때는 위의 네 줄짜리 파이썬으로 뜻을 먼저 익히는 편이 낫습니다.
{{< /codenote >}}

## 보안을 공부하는 사람에게

CCQ는 저장된 내용의 분포를 보고 질문을 바꿉니다. 그러면 저장된 내용이 질문에 영향을 줍니다. 누군가 긴 글에 비슷한 문장을 잔뜩 넣으면 Σ가 그쪽으로 기울고, 그 방향과 닮은 다른 질문까지 약해집니다. 되풀이된 문장이 기억을 흐리는 현상은 linear attention 계열에서 원래 있던 약점인데, 읽는 쪽에도 같은 종류의 입구가 생겼습니다. 논문은 이런 공격을 시험하지 않았습니다.
