---
title: "Tokenizer와 Embedding — 글자가 vector가 되기까지"
linkTitle: "Tokenizer · Embedding"
description: "BPE를 손으로 직접 병합해 보고, embedding lookup, glitch token, 그리고 Qwen4의 n-gram embedding과 Gemma 4의 Per-Layer Embeddings까지 봅니다."
weight: 20
stage: 2
icon: "🔤"
components: [tokenizer, embedding]
widgets: [tokenizer-embed]
models: [qwen4-35b-a3b, gemma-4-31b, llama-3.1-8b]
refs:
  papers:
    - { t: "Neural Machine Translation of Rare Words with Subword Units", who: "Sennrich et al.", y: 2015, arxiv: "1508.07909", note: "압축 알고리즘이던 BPE를 NLP에 가져온 논문." }
  code:
    - { repo: "karpathy/minbpe", ref: "1acefe89412b20245db5a22d2a02001e547dc602", path: "minbpe/basic.py", line: 20, fn: "BasicTokenizer.train", what: "BPE 학습 전체가 25줄. GPT-2 방식의 byte-level BPE입니다." }
    - { repo: "huggingface/transformers", ref: "d21dedb0b9e270a24da1f0df4cc169510b54dd8d", path: "src/transformers/models/qwen4_moe/modeling_qwen4_moe.py", line: 789, fn: "Qwen4MoeTextNGramEmbedding", what: "bigram·trigram을 hash해서 찾는 1천만 칸짜리 embedding table." }
---

**Tokenizer는 문자열을 정수 id로 자르는 규칙이고, embedding은 그 정수를 vector로 바꾸는 표입니다.** 모델은 글자를 한 번도 보지 않습니다. id로 바뀐 뒤의 vector만 봅니다. 그래서 "strawberry에 r이 몇 개인지" 같은 질문이 의외로 어렵습니다.

## 1. 쉬운 비유: 자주 쓰는 말은 줄임말로

{{< analogy title="채팅방의 줄임말" >}}
친구들끼리 "저녁 메뉴 추천"을 하도 많이 써서 "저메추"가 되었습니다. 자주 붙어 다니는 말은 하나로 묶고, 드문 말은 그대로 풀어 씁니다.

<strong>BPE (Byte-Pair Encoding)</strong>가 하는 일이 정확히 이것입니다. 가장 자주 붙어 나오는 **쌍**을 찾아 새 기호 하나로 만들기를 반복합니다.
{{< /analogy >}}

`aaabdaaabac`를 직접 병합해 보겠습니다.

| 단계 | 가장 흔한 쌍 | 규칙 | 결과 | 길이 |
|---|---|---|---|---|
| 0 | – | – | a a a b d a a a b a c | 11 |
| 1 | (a, a) | Z = aa | Z a b d Z a b a c | 9 |
| 2 | (Z, a) | Y = Za | Y b d Y b a c | 7 |
| 3 | (Y, b) | X = Yb | X d X a c | 5 |

세 번 병합해서 11칸이 5칸이 되었습니다. 실제 tokenizer는 이것을 수십만 번 합니다. 병합을 몇 번 하느냐가 **vocabulary size**입니다.

| 모델 | vocabulary size |
|---|---|
| Llama 3.1 | 128,256 |
| Kimi K3 | 약 160K |
| Qwen4 | 248,320 |
| Gemma 4 | 262,144 |

vocabulary가 크면 같은 문장이 더 적은 token이 되어 context를 아끼지만, embedding과 LM head 행렬이 그만큼 커집니다.

### Byte-level: 모르는 글자가 없다

요즘 BPE는 글자가 아니라 **UTF-8 byte**에서 시작합니다. 256개 byte만 있으면 어떤 문자든 표현할 수 있어서 `<UNK>`(모르는 글자)가 없습니다. 대신 한글은 한 글자가 3 byte라서, 병합 규칙이 충분히 학습되지 않으면 token을 많이 쓰게 됩니다.

{{< codenote repo="karpathy/minbpe" path="minbpe/basic.py" fn="BasicTokenizer.train" line="20" branch="1acefe89412b20245db5a22d2a02001e547dc602" >}}
GPT 계열 tokenizer의 최소 구현입니다. `get_stats`가 쌍의 빈도를 세고 `merge`가 가장 흔한 쌍을 새 id로 바꿉니다. 아래 코드는 같은 algorithm을 짧게 다시 쓴 것입니다.
{{< /codenote >}}

```python
def get_stats(ids):                       # 이웃한 쌍의 빈도
    c = {}
    for p in zip(ids, ids[1:]): c[p] = c.get(p, 0) + 1
    return c
def merge(ids, pair, idx):                # pair를 새 id로 교체
    out, i = [], 0
    while i < len(ids):
        if i < len(ids)-1 and (ids[i], ids[i+1]) == pair: out.append(idx); i += 2
        else: out.append(ids[i]); i += 1
    return out
ids = list("aaabdaaabac".encode("utf-8"))
for k in range(3):
    s = get_stats(ids); top = max(s, key=s.get)
    ids = merge(ids, top, 256 + k)
print(len(ids), ids)                      # 5 [258, 100, 258, 97, 99]
```

## 2. Embedding: 표에서 한 줄 꺼내기

{{< eq tex="x = E[\text{id}] = \mathrm{onehot}(\text{id})^\top E" >}}
E \in \mathbb{R}^{V \times d_{\text{model}}} | embedding 행렬. 행 하나가 token 하나의 vector입니다.
\text{id} | tokenizer가 준 정수. id번째 행을 그대로 꺼냅니다.
{{< /eq >}}

수학적으로는 행렬 곱이지만 실제로는 **표에서 한 줄을 꺼내는 lookup**입니다. 계산량이 거의 0이라는 점을 기억해 두세요. 아래에서 다시 나옵니다. 학습이 끝나면 비슷하게 쓰이는 token들의 vector가 서로 가까워집니다.

{{< widget name="tokenizer-embed" >}}

모델 끝에서는 반대로 vector를 vocabulary 점수로 바꾸는 **LM head**가 있습니다. E를 그대로 뒤집어 쓰면 **tied embedding**, 따로 두면 untied입니다. 작은 모델일수록 parameter를 아끼려고 tie하는 경우가 많습니다.

{{< callout type="attack" title="Glitch token: 배우지 못한 자리" >}}
tokenizer와 모델은 **서로 다른 데이터**로 학습되기도 합니다. 그러면 vocabulary에는 있지만 모델 학습에서는 거의 나오지 않은 token이 생깁니다. 그 행의 embedding은 초기값에 가까워서, 넣으면 모델이 엉뚱하게 반응합니다. [공격 지도](/atlas/)의 glitch token 항목에서 이어집니다.
{{< /callout >}}

## 3. 2026년의 변화: embedding을 더 크게, 더 자주

embedding lookup은 거의 공짜입니다. 그렇다면 **계산 대신 표를 키우면 어떨까요?** 최신 모델 두 계열이 이 질문에 답했습니다.

### Qwen4: N-gram Embedding

보통 embedding은 token **하나**만 봅니다. Qwen4는 <strong>연속된 두 개(bigram)와 세 개(trigram)</strong>에도 vector를 줍니다.

{{< analogy title="단어장에 숙어를 추가하기" >}}
"가다"의 뜻만 아는 사람과 "물 건너가다"를 통째로 외운 사람은 읽는 속도가 다릅니다. n-gram embedding은 자주 쓰는 **숙어를 통째로 외운 단어장**입니다. 계산해서 뜻을 조합할 필요가 줄어듭니다.
{{< /analogy >}}

문제는 가능한 trigram이 248,320³개라 표를 만들 수 없다는 것입니다. 그래서 **hash**로 약 1천만 칸짜리 표에 넣습니다. 서로 다른 숙어가 같은 칸에 들어가는 충돌이 생기는데, 크기가 조금씩 다른(소수 크기의) 표를 **8개 head**로 동시에 써서 해결합니다. 한 표에서 겹쳐도 여덟 표에서 모두 겹치기는 어렵습니다.

{{< codenote repo="huggingface/transformers" path="src/transformers/models/qwen4_moe/modeling_qwen4_moe.py" fn="Qwen4MoeTextNGramEmbedding.forward" line="789" branch="d21dedb0b9e270a24da1f0df4cc169510b54dd8d" >}}
token id에 큰 수를 곱해 XOR로 섞고, head마다 다른 소수로 나눈 나머지가 칸 번호가 됩니다.
{{< /codenote >}}

```python
for ngram in range(2, self.ngram_size + 1):          # ngram_size = 3 → bigram, trigram
    mixed_ids = shifted_tokens[0] * self.layer_multipliers[0]
    for position in range(1, ngram):                 # 앞 token들을 XOR로 섞는다
        mixed_ids = torch.bitwise_xor(mixed_ids,
                                      shifted_tokens[position] * self.layer_multipliers[position])
    ngram_ids = torch.remainder(mixed_ids.unsqueeze(-1), head_vocab_sizes.view(1, 1, -1))
    blocks.append(ngram_ids + head_offsets.view(1, 1, -1))   # head마다 다른 표 구간
```

(핵심 줄만 옮겼습니다.) 이 vector는 layer 2에서 `PLELayer`를 통해 residual stream에 주입됩니다. 크기를 계산해 보면 (bigram 8 head + trigram 8 head) × 약 1천만 칸 × 128차원 ≈ **20B parameter**로, model card의 숫자와 맞습니다. 활성 parameter 3B인 모델에 20B짜리 단어장이 붙은 셈입니다. lookup이라서 계산량은 거의 늘지 않습니다.

### Gemma 4: Per-Layer Embeddings (PLE)

Gemma 4의 작은 모델(E2B, E4B)은 **layer마다** 작은 embedding을 따로 둡니다. 보통은 token 정보를 입구에서 한 번만 주는데, PLE는 매 layer에서 "이 token이 원래 무엇이었는지"를 다시 알려줍니다. 이름의 E는 "effective"로, 표는 크지만 lookup에만 쓰이므로 실제 계산에 참여하는 parameter는 훨씬 적다는 뜻입니다.

## 정리: 다음에 볼 것

- vector들이 서로를 참고하기 시작하는 곳: [Attention](/foundations/attention/)
- 이미지도 token이 된다: [ViT](/foundations/vit/)
- 마지막에 vector가 다시 단어가 되는 과정: [Decoding · Sampling](/foundations/decoding-sampling/)
