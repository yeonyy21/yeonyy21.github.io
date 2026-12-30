---
title: "Tokenizer와 embedding, 글자가 숫자로 바뀌는 과정"
linkTitle: "Tokenizer와 embedding"
description: "모델은 글자를 보지 못하고 숫자만 봅니다. 글을 조각내고 숫자로 바꾸는 방법을 직접 해 보고, Qwen4가 단어장을 키운 이유까지 봅니다."
terms: [token, parameter, vector, d-model, residual]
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

챗봇에게 strawberry에 r이 몇 개냐고 물으면 가끔 틀립니다. 모델이 글자를 한 번도 본 적이 없기 때문입니다. 우리가 쓴 글은 먼저 조각으로 잘리고, 조각마다 번호가 붙고, 번호가 다시 숫자 묶음으로 바뀝니다. 모델은 이 마지막 숫자만 봅니다.

글을 조각내 번호를 붙이는 일을 tokenizer가, 번호를 숫자 묶음으로 바꾸는 일을 embedding이 맡습니다.

"안녕하세요"를 넣었다고 해 봅시다. 먼저 "안녕"과 "하세요" 두 조각으로 잘립니다. 조각마다 5821번, 903번 같은 번호가 붙습니다. 마지막으로 5821번은 `[0.12, −0.85, …]`처럼 숫자 수천 개로 바뀝니다. 조각과 번호는 설명하려고 지어냈고, 실제 값은 모델마다 다릅니다.

## 자주 붙어 다니는 글자를 묶는다

친구들끼리 저녁 메뉴 추천이라는 말을 하도 많이 해서 저메추가 됐습니다. 자주 쓰는 말은 줄이고 드문 말은 그대로 풀어 씁니다. 대부분의 LLM이 쓰는 BPE(Byte-Pair Encoding)도 같은 일을 합니다. 가장 자주 붙어 나오는 쌍을 찾아 새 기호 하나로 바꾸고, 이 일을 되풀이합니다.

`aaabdaaabac`를 손으로 묶어 보면 이렇게 됩니다.

| 단계 | 가장 흔한 쌍 | 규칙 | 결과 | 길이 |
|---|---|---|---|---|
| 0 | – | – | a a a b d a a a b a c | 11 |
| 1 | (a, a) | Z = aa | Z a b d Z a b a c | 9 |
| 2 | (Z, a) | Y = Za | Y b d Y b a c | 7 |
| 3 | (Y, b) | X = Yb | X d X a c | 5 |

세 번 만에 11칸이 5칸으로 줄었습니다. 실제 tokenizer는 이 일을 십만 번 넘게 합니다. 처음 있던 기호의 수에 묶은 횟수를 더하면 단어장의 크기, 곧 vocabulary size가 됩니다.

이렇게 만든 규칙은 한 번 정하면 바꾸지 않습니다. 새 문장이 들어오면 배운 순서대로 규칙을 적용해 조각냅니다. 그래서 같은 문장이라도 모델마다 token 수가 다릅니다.

| 모델 | vocabulary size |
|---|---|
| Llama 3.1 | 128,256 |
| Kimi K3 | 약 160K |
| Qwen4 | 248,320 |
| Gemma 4 | 262,144 |

단어장이 크면 같은 문장을 더 적은 token으로 쓰니 context를 아낍니다. context는 모델이 한 번에 볼 수 있는 글의 길이입니다. 대신 embedding 행렬이 그만큼 커집니다. 단어장에 한 줄을 더할 때마다 숫자를 수천 개씩 더 저장해야 하기 때문입니다.

### 한글이 token을 많이 먹는 이유

요즘 BPE는 글자가 아니라 UTF-8 byte에서 출발합니다. UTF-8은 컴퓨터가 글자를 저장하는 약속이고, byte는 그 약속에서 쓰는 가장 작은 칸입니다. byte는 256가지뿐이라 이것만 있으면 어떤 글자든 적습니다. 처음 보는 글자를 만나 막히는 일이 없습니다.

다만 영어 알파벳은 한 글자가 1 byte인데 한글은 3 byte입니다. "한"이라는 글자는 컴퓨터 안에서 `ED 95 9C` 세 칸으로 저장됩니다. 한글을 충분히 보지 못한 tokenizer는 이 세 칸을 하나로 묶는 규칙을 배우지 못해서 token을 많이 씁니다. 같은 뜻을 적어도 한국어 요금이 영어보다 더 나오는 일이 많은데, 이유가 여기에 있습니다.

{{< codenote repo="karpathy/minbpe" path="minbpe/basic.py" fn="BasicTokenizer.train" line="20" branch="1acefe89412b20245db5a22d2a02001e547dc602" >}}
GPT 계열 tokenizer의 최소 구현입니다. `get_stats`가 쌍의 빈도를 세고 `merge`가 가장 흔한 쌍을 새 id로 바꿉니다. 아래 코드는 같은 algorithm을 짧게 다시 썼습니다.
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

## 번호로 숫자 묶음을 꺼낸다

{{< eq tex="x = E[\text{id}] = \mathrm{onehot}(\text{id})^\top E" >}}
E \in \mathbb{R}^{V \times d_{\text{model}}} | embedding 행렬. 행 하나가 token 하나의 vector입니다.
\text{id} | tokenizer가 준 정수. id번째 행을 그대로 꺼냅니다.
{{< /eq >}}

식에 있는 onehot(id)는 id번째 자리만 1이고 나머지는 모두 0인 줄입니다. 이 줄을 표에 곱하면 0을 곱한 줄은 사라지고 id번째 줄만 남습니다. 식은 행렬 곱이지만 실제로는 표에서 한 줄을 꺼내 오는 일입니다. 계산이 거의 들지 않는다는 점을 기억해 두세요. 뒤에서 다시 나옵니다.

표에 적힌 숫자를 사람이 정해 주지는 않습니다. 처음에는 아무 숫자나 넣어 두고, 글을 읽으며 조금씩 고칩니다. 학습이 끝나면 비슷하게 쓰이는 단어들의 숫자가 서로 가까워집니다. 고양이와 강아지는 가깝고, 고양이와 냉장고는 멉니다. 아래에서 문장을 넣어 보세요.

{{< widget name="tokenizer-embed" >}}

모델 맨 끝에는 반대로 숫자 묶음을 단어 점수로 바꾸는 LM head가 있습니다. 단어장의 모든 단어와 비교해 지금 숫자 묶음과 가까운 단어에 높은 점수를 줍니다. embedding 표를 뒤집어 그대로 쓰기도 하고(tied embedding) 따로 두기도 합니다. 작은 모델은 용량을 아끼려고 같이 쓰는 경우가 많습니다.

## 아무도 가르치지 않은 단어

tokenizer와 모델은 서로 다른 데이터로 학습되기도 합니다. 그러면 단어장에는 있는데 모델은 거의 본 적 없는 token이 생깁니다. 이런 token의 숫자는 처음 넣은 임의의 값에 머물러 있어서, 입력하면 모델이 같은 말을 되풀이하거나 엉뚱한 답을 합니다. glitch token이라고 부르고, 필터를 피하는 데 쓰인 적도 있습니다. [공격 지도](/atlas/#a-glitch-tokens)에서 이어집니다.

## 단어장을 키우는 최신 모델

표에서 꺼내는 일은 거의 공짜라고 했습니다. 그렇다면 계산을 늘리지 않고 표를 키워서 모델을 똑똑하게 만들 수 있지 않을까요? 최근 두 모델이 이 방향을 택했습니다.

### Qwen4의 n-gram embedding

보통은 token 하나에만 숫자 묶음을 줍니다. Qwen4는 연속된 두 개(bigram)와 세 개(trigram)에도 줍니다. "물 건너가다"를 단어별로 풀어 읽지 않고 숙어로 외워 두는 것과 같습니다.

세 단어를 이어 붙인 조합은 248,320³개라서 표를 그대로 만들지는 못합니다. 그래서 hash로 약 1천만 칸짜리 표에 나눠 넣습니다. hash는 무엇을 넣든 정해진 범위의 번호로 바꿔 주는 계산입니다. 같은 것을 넣으면 언제나 같은 번호가 나옵니다. 신발장 칸을 전화번호 뒷자리로 정하는 식당을 떠올리면 됩니다.

뒷자리가 같은 손님이 있듯이 서로 다른 숙어가 한 칸에 겹치기도 합니다. Qwen4는 크기가 조금씩 다른 표를 8개 두어 해결합니다. 한 표에서 겹쳐도 여덟 표에서 모두 겹치는 일은 드뭅니다.

{{< codenote repo="huggingface/transformers" path="src/transformers/models/qwen4_moe/modeling_qwen4_moe.py" fn="Qwen4MoeTextNGramEmbedding.forward" line="789" branch="d21dedb0b9e270a24da1f0df4cc169510b54dd8d" >}}
token id에 큰 수를 곱해 XOR(0과 1을 자리마다 비교해 섞는 계산)로 섞고, head마다 다른 소수로 나눈 나머지가 칸 번호가 됩니다.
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

필요한 줄만 옮겼습니다. 이렇게 얻은 숫자는 layer 2에서 residual stream에 더해집니다. residual stream은 모든 layer가 함께 읽고 쓰는 숫자 묶음입니다.

표의 크기를 계산해 보면 (bigram 8개 + trigram 8개) × 약 1천만 칸 × 128차원으로 200억 개 정도입니다. model card의 숫자와 맞습니다. 한 번에 계산하는 parameter가 30억 개뿐인 모델에 200억 개짜리 단어장이 붙어 있습니다.

### Gemma 4의 Per-Layer Embeddings

Gemma 4의 작은 모델(E2B, E4B)은 layer마다 작은 embedding을 따로 둡니다. 보통 모델은 입구에서 단어를 한 번만 알려 주는데, 이 방식은 층마다 원래 단어가 무엇이었는지 다시 알려 줍니다. 이름의 E는 effective의 머리글자입니다. 표는 크지만 꺼내 쓰기만 하니 실제 계산에 들어가는 parameter는 훨씬 적다는 뜻을 담았습니다.

이제 숫자로 바뀐 단어들이 서로를 참고할 차례입니다. [Attention](/foundations/attention/)으로 이어집니다.
