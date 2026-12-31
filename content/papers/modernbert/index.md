---
title: "Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder (ModernBERT)"
title_ko: "BERT에서 ModernBERT까지, 읽기만 하는 모델의 6년"
nav: "BERT와 ModernBERT"
date: 2026-12-31T10:07:00+09:00
kind: theory
group: bert
field: "Encoder · Architecture"
arxiv: "2412.13663"
authors: "Benjamin Warner, Antoine Chaffin, Benjamin Clavié 외"
venue: "ACL 2025"
year: 2024
status: done
difficulty: 2
targets: [attention, pretraining, embedding]
keywords: ["BERT", "ModernBERT", "masked language modeling", "encoder", "RoPE"]
contribution: "2018년의 BERT를 RoPE, GeGLU, 번갈아 쓰는 local/global attention 같은 요즘 부품으로 다시 만들어 더 긴 글을 더 빠르고 정확하게 읽게 했습니다."
foundations: [transformer-block, attention, positional-encoding, rag-agents]
concepts: [attention, embedding, pretraining]
description: "글을 쓰지 않고 읽기만 하는 BERT는 지금도 검색과 분류에서 가장 많이 돌아갑니다. 빈칸 채우기로 배우는 방법부터 ModernBERT가 바꾼 부품까지 차례로 봅니다."
terms: [encoder-only, masked-lm, embedding, rope, sliding-window]
tldr: "BERT는 앞뒤를 모두 보며 빈칸을 맞히는 모델입니다. ModernBERT는 같은 생각에 요즘 LLM의 부품을 넣어 8,192 token까지 읽고, 긴 글을 다른 새 encoder보다 두 배쯤 빨리 처리합니다."
links:
  - { name: "BERT 원논문", url: "https://arxiv.org/abs/1810.04805" }
  - { name: "ModernBERT 코드", url: "https://github.com/AnswerDotAI/ModernBERT" }
  - { name: "BERT 코드", url: "https://github.com/google-research/bert" }
code:
  repo: "huggingface/transformers"
  license: "Apache-2.0"
  branch: "ecff27cf19b4fbbd7a75167eb40c8a35e12bfff6"
  files:
    - { path: "src/transformers/models/modernbert/configuration_modernbert.py", fn: "ModernBertConfig", line: 114, what: "세 층마다 한 번 전체를 보도록 정하는 곳." }
    - { path: "src/transformers/models/modernbert/modeling_modernbert.py", fn: "ModernBertAttention", line: 211, what: "층의 종류에 따라 보는 범위가 달라지는 attention." }
  reimpl: false
tags: [bert, encoder, architecture]
---

"나는 어제 ___에서 책을 빌렸다." 빈칸에 들어갈 말은 도서관입니다. 앞만 보면 어디든 될 수 있는데, 뒤의 "책을 빌렸다"를 보고 알았습니다.

ChatGPT 같은 모델은 앞만 봅니다. 다음 단어를 쓰는 것이 일이라 뒤를 보면 정답을 훔쳐보는 꼴입니다. 글을 쓰지 않고 읽기만 할 모델이라면 뒤를 가릴 이유가 없습니다. 이렇게 앞뒤를 모두 보는 모델을 encoder라고 부르고, 가장 유명한 것이 2018년 구글이 만든 BERT입니다.

| | Encoder (BERT) | Decoder (GPT) |
|---|---|---|
| 보는 방향 | 앞뒤 모두 | 앞만 |
| 배우는 방법 | 빈칸 채우기 | 다음 단어 맞히기 |
| 내놓는 것 | 단어와 문장의 뜻을 담은 vector | 글 |
| 잘하는 일 | 분류, 검색, 개체명 찾기 | 대화, 글쓰기, 추론 |

이름은 덜 들리지만 쓰이는 곳은 많습니다. 스팸을 거르고, 검색 결과를 고르고, [RAG](/foundations/rag-agents/)에서 문서를 찾는 모델이 대부분 이쪽입니다. 작아서 문서 수백만 개를 값싸게 처리합니다.

## 빈칸 채우기로 배우기

BERT의 학습을 masked language modeling(MLM)이라고 합니다. 단어의 15%를 골라 맞히게 합니다. 고른 단어를 처리하는 방법이 재미있습니다.

| 비율 | 처리 | 예 |
|---|---|---|
| 80% | 빈칸으로 바꿈 | 어제 [MASK]에서 |
| 10% | 엉뚱한 단어로 바꿈 | 어제 냉장고에서 |
| 10% | 그대로 둠 | 어제 도서관에서 |

실제로 쓸 때는 [MASK]가 들어간 글을 읽을 일이 없습니다. 전부 빈칸으로만 바꾸면 모델이 [MASK]가 있는 글에만 익숙해집니다. 그래서 멀쩡해 보이는 단어도 맞는지 의심하게 만듭니다. 원논문은 100% 빈칸, 80대 20 같은 다른 비율도 시험했는데 차이는 크지 않았고, 엉뚱한 단어로만 바꾸면 나빠졌습니다.

{{< codenote repo="google-research/bert" path="create_pretraining_data.py" fn="create_masked_lm_predictions" line="392" branch="eedf5716ce1268e56f0a50264a88cafad334ac61" >}}
난수를 두 번 뽑습니다. 첫 난수가 0.8보다 작으면 빈칸이고, 아니면 다시 절반의 확률로 그대로 두거나 바꿉니다. 0.2의 절반이라 10%씩입니다.
{{< /codenote >}}

```python
if rng.random() < 0.8:
    masked_token = "[MASK]"
else:
    if rng.random() < 0.5:
        masked_token = tokens[index]
    else:
        masked_token = vocab_words[rng.randint(0, len(vocab_words) - 1)]
```

배운 다음에는 용도에 맞는 작은 층 하나를 얹고 조금 더 학습시킵니다. 문장 맨 앞에 붙인 [CLS] 자리의 vector를 꺼내 분류에 씁니다. 같은 모델로 감정 분류도 하고 질문의 답이 있는 위치도 찾습니다.

## 오래 버틴 모델의 낡은 곳

BERT는 512 token까지만 읽습니다. A4로 한 장 남짓입니다. 2018년의 부품이라 요즘 GPU를 제대로 쓰지 못하고, 코드는 배운 적이 없습니다. LLM이 해마다 새로워지는 동안에도 많은 검색 서비스가 이 모델을 그대로 썼습니다. ModernBERT는 그 사이에 검증된 부품으로 갈아 끼웠습니다.

| 부품 | BERT | ModernBERT |
|---|---|---|
| 위치 | 자리마다 외운 vector | [RoPE](/foundations/positional-encoding/) |
| FFN | GELU | GeGLU |
| 정규화 | 계산 뒤 | 계산 앞 |
| 보는 범위 | 항상 전체 | 두 층은 가까이, 한 층은 전체 |
| 읽는 길이 | 512 | 8,192 |
| 학습 자료 | 책과 위키백과 | 웹, 논문, 코드 등 2조 token |

속도를 끌어올린 요령 가운데 두 가지만 자세히 봅니다.

먼저 보는 범위를 번갈아 바꿉니다. 세 층 가운데 두 층은 앞뒤 합쳐 128 token만 보고, 한 층만 전체를 봅니다. 가까운 문맥은 자주, 먼 문맥은 가끔 읽습니다.

또 하나는 unpadding입니다. 길이가 다른 문장을 한꺼번에 계산하려면 짧은 문장 뒤를 빈 글자로 채워 길이를 맞춥니다. 문장 길이가 100, 20, 30이면 300칸을 계산하는데 진짜 글자는 150칸입니다. ModernBERT는 빈 글자를 빼고 문장을 한 줄로 이어 붙인 뒤, 서로 넘보지 못하게 경계만 표시합니다. 처음에 한 번만 붙이고 끝까지 가기 때문에 전의 방식보다 10~20% 더 빠릅니다.

{{< codenote repo="huggingface/transformers" path="src/transformers/models/modernbert/configuration_modernbert.py" fn="ModernBertConfig" line="114" branch="ecff27cf19b4fbbd7a75167eb40c8a35e12bfff6" >}}
층 번호를 3으로 나눈 나머지가 0이면 전체를 보는 층이고, 나머지는 가까이만 보는 층입니다. 0번 층부터 전체를 봅니다.
{{< /codenote >}}

```python
"sliding_attention" if bool(i % global_attn_every_n_layers) else "full_attention"
```

## 결과

Base 크기(1억 1천만~1억 8천만 parameter)끼리 비교했습니다. GLUE는 문장 이해 시험 모음, BEIR은 검색 시험 모음입니다. 속도는 RTX 4090에서 길이가 제각각인 긴 글을 읽을 때 1초에 처리한 token 수입니다.

| 모델 | GLUE | BEIR | 코드 검색 | 긴 글 속도 |
|---|---|---|---|---|
| BERT | 84.7 | 38.9 | 41.2 | 못 읽음 |
| RoBERTa | 86.4 | 37.7 | 44.3 | 못 읽음 |
| DeBERTaV3 | 88.1 | 20.2 | 17.5 | 못 읽음 |
| NomicBERT | 84.0 | 41.0 | 41.6 | 2만 3천 |
| GTE-en-MLM | 85.6 | 41.4 | 44.9 | 6만 7천 |
| ModernBERT | 88.4 | 41.6 | 56.4 | 13만 4천 |

DeBERTaV3 줄을 보세요. 문장 이해는 상위권인데 검색은 BERT의 절반입니다. 한 모델이 두 가지를 다 잘하기는 어렵습니다. 이 문제를 정면으로 다룬 2026년 논문이 [UltraBERT](/papers/ultrabert/)입니다.

읽는 속도만 보면 짧고 길이가 같은 글에서는 옛 BERT가 더 빠릅니다. 모든 상황에서 이기는 것은 아닙니다. 영어 중심으로 학습했다는 점도 한국어 사용자에게는 중요한 한계입니다.

## 보안을 공부하는 사람에게

LLM 앞에서 위험한 입력을 걸러 내는 검사기는 대부분 작은 encoder입니다. 빠르고 싸기 때문입니다. 검사기와 LLM은 읽는 길이가 다를 때가 많습니다. 검사기가 앞의 512 token만 보고 통과시켰는데 LLM은 8,000 token을 다 읽는다면, 공격 문장을 뒤에 두기만 해도 빠져나갑니다. 검사기를 쓸 때는 최대 길이를 넘는 글을 어떻게 처리하는지부터 확인하세요. 잘라 버리는지, 나눠서 모두 검사하는지에 따라 결과가 전혀 달라집니다.
