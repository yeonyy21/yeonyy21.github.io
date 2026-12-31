---
title: "Test-time training, 읽으면서 배우는 모델"
linkTitle: "Test-time training"
description: "긴 글을 통째로 들고 있는 대신 읽은 내용을 weight에 새겨 넣는 방법입니다. 숫자 64개짜리 기억으로 원리를 보고, 2025년 말의 TTT-E2E 논문이 얻은 것과 잃은 것을 살펴봅니다."
terms: [test-time-training, context-window, kv-cache, gradient, sliding-window, linear-attention]
weight: 114
stage: 11
components: [context, weights, ffn, kv-cache]
refs:
  papers:
    - { t: "End-to-End Test-Time Training for Long Context", who: "Tandon et al.", y: 2025, arxiv: "2512.23675", note: "긴 글 읽기를 구조의 문제가 아니라 계속 배우기의 문제로 본 논문." }
  code:
    - { repo: "test-time-training/e2e", ref: "a4fc4788ace38e29b5067916d4f4be33da894085", path: "ttt/model/transformer.py", line: 593, fn: "inner_loop_step", what: "글을 읽는 도중에 gradient를 구해 weight를 고치는 한 걸음." }
---

두꺼운 소설을 읽을 때 우리는 모든 문장을 외우지 않습니다. 읽을수록 인물의 성격과 말투에 익숙해지고, 뒤로 갈수록 다음 장면을 잘 짐작합니다. 문장은 잊어도 배운 것은 남습니다.

언어 모델은 다르게 읽습니다. 학습이 끝나면 weight가 굳습니다. 긴 글을 받으면 [KV cache](/foundations/kv-cache/)에 모든 token의 메모를 쌓아 두고 매번 전부 들춰 봅니다. 글이 길어질수록 메모도, 들춰 보는 시간도 늘어납니다.

Test-time training은 사람처럼 읽자는 생각입니다. 답하는 동안에도 배우게 합니다.

## 숫자 64개짜리 기억

작은 예로 보겠습니다. 숫자 여덟 개를 넣으면 숫자 여덟 개가 나오는 비밀 규칙이 있습니다. 입력과 출력의 짝을 1,000개 차례로 보여 줍니다.

첫째 방법은 1,000쌍을 모두 적어 두는 것입니다. 128,000 byte가 듭니다. KV cache의 방식입니다.

둘째 방법은 8×8 행렬 하나를 들고, 한 쌍을 볼 때마다 조금 고칩니다. 짝은 바로 버립니다.

```python
W = np.zeros((8, 8))              # 기억은 이것뿐. 512 byte
for x, y in pairs:
    e = W @ x - y                 # 지금 아는 것으로 맞혀 보고
    W -= 0.03 * np.outer(e, x)    # 틀린 만큼 고친다
```

| 본 짝의 수 | 맞히는 오차 |
|---|---|
| 처음 10개 | 0.874 |
| 100개쯤 | 0.008 |
| 300개쯤 | 0.000 |

기억의 크기는 한 번도 늘지 않았는데 점점 잘 맞힙니다. 짝을 저장하지 않고 규칙을 배웠기 때문입니다. `np.outer(e, x)`가 낯설다면 [PyTorch 글](/foundations/pytorch/)의 gradient를 떠올리세요. 틀린 정도를 줄이는 방향으로 숫자를 옮기는 같은 일입니다.

이 예는 규칙이 하나뿐이라 잘 됐습니다. 규칙이 없는 것, 이를테면 전화번호 1,000개는 512 byte에 담을 방법이 없습니다. 이 한계가 뒤에 다시 나옵니다.

## 언어 모델은 스스로 문제를 낼 수 있다

글을 읽을 때는 누가 정답을 주지 않습니다. 하지만 글 자체가 문제집입니다. 앞을 보고 다음 단어를 맞혀 본 뒤 한 칸 넘기면 정답이 나옵니다. 모델이 학습할 때 하던 일과 똑같습니다. 읽는 동안 그 일을 계속하게 하면 됩니다.

TTT-E2E 논문은 이렇게 만들었습니다.

1. attention은 최근 8,000 token만 봅니다. 가까운 문맥은 정확히 봐야 하기 때문입니다.
2. 1,000 token을 읽을 때마다 다음 단어를 얼마나 틀렸는지 재고, 위쪽 4분의 1 layer의 [FFN](/foundations/transformer-block/)을 조금 고칩니다.
3. 오래된 글은 버립니다. 필요한 것은 FFN에 새겨졌다고 봅니다.

```mermaid
flowchart LR
  A["1,000 token 읽기"] --> B["다음 단어를<br/>얼마나 틀렸나"]
  B --> C["FFN을 조금 고치기"]
  C --> D["다음 1,000 token"]
  D --> A
```

고친 weight는 그 대화에서만 씁니다. 새 대화는 원래 weight로 다시 시작합니다.

## 배우는 법을 배우기

보통의 모델에게 읽는 동안 배우라고 하면 잘 안 됩니다. 몇 번 고쳤다고 금방 나아지게 만들어진 모델이 아니기 때문입니다.

그래서 학습할 때부터 시험 상황을 흉내 냅니다. 글의 앞부분을 읽으며 스스로 고치게 하고, 고친 뒤에 뒷부분을 얼마나 잘 맞히는지로 채점합니다. 그 점수로 출발점이 되는 weight를 다듬습니다. "조금만 배워도 확 나아지는 출발점"을 찾는 일이고 meta-learning이라고 부릅니다.

배우는 과정을 통째로 미분해야 하니 gradient의 gradient를 구하게 됩니다. 공식 코드는 이런 계산을 하기 편한 [JAX](/foundations/jax/)로 쓰였습니다.

{{< codenote repo="test-time-training/e2e" path="ttt/model/transformer.py" fn="inner_loop_step" line="593" branch="a4fc4788ace38e29b5067916d4f4be33da894085" >}}
`filter_value_and_grad`로 언어 모델의 loss를 구하고, 바로 optimizer로 weight를 고칩니다. 학습 코드가 답하는 코드 안에 들어와 있습니다.
{{< /codenote >}}

## 얻은 것과 잃은 것

3B 크기의 모델로 잰 결과입니다.

글이 길어질수록 다음 단어를 더 잘 맞혔고, 나아지는 모습이 모든 글을 들고 있는 full attention과 비슷했습니다. 읽는 속도는 글의 길이와 상관없이 일정했습니다. 128,000 token에서 full attention보다 2.7배 빨랐습니다. 여기까지만 보면 공짜 점심 같습니다.

긴 글 속에 숫자 하나를 숨기고 찾게 하는 시험에서는 이야기가 다릅니다. 128,000 token에서 full attention은 숨긴 열쇠의 99%를 찾았고 TTT-E2E는 6%를 찾았습니다. 최근 8,000 token만 정확히 보니, 그보다 앞에 숨긴 숫자는 기억에 남지 않습니다. 말투와 줄거리는 배웠지만 전화번호는 외우지 못한 독자입니다.

| | 모두 들고 있기 | 읽으면서 배우기 |
|---|---|---|
| 기억의 크기 | 글의 길이만큼 늘어남 | 늘지 않음 |
| 전체 흐름 짐작하기 | 잘함 | 잘함 |
| 숫자 하나 정확히 찾기 | 잘함 | 못함 |
| 학습에 드는 시간 | 보통 | 짧은 글에서 3.4배 느림 |

계약서의 조항을 찾는 일에는 맞지 않고, 하루 종일 이어지는 대화의 흐름을 따라가는 일에는 맞습니다. 앞으로는 둘을 섞는 모델이 나올 만합니다.

## 비슷한 이름과 헷갈리지 않기

- **In-context learning**은 weight를 고치지 않습니다. 예시를 입력에 넣어 두고 매번 다시 읽습니다.
- **Fine-tuning**은 서비스하기 전에 한 번 가르치고, 모두가 같은 weight를 씁니다.
- **[Linear attention](/foundations/linear-attention/)** 계열도 고정된 크기의 기억을 읽으며 고칩니다. Gated DeltaNet이 기억을 고치는 식은 위의 네 줄짜리 코드와 많이 닮았습니다.
- **Test-time compute**는 답하기 전에 오래 생각하게 하는 [추론 모델](/foundations/reasoning-rl/)의 이야기입니다. 이름만 비슷합니다.

## 읽은 글이 모델을 바꾼다면

지금까지는 나쁜 글을 읽어도 입력에서 지우면 끝이었습니다. 읽는 동안 weight가 바뀌는 모델에서는 지운 글의 영향이 남습니다. 어느 문장 때문에 달라졌는지 되짚기도 어렵습니다.

그래서 고친 weight를 대화마다 따로 두고 끝나면 버리는 일이 중요해집니다. 서버가 실수로 다음 손님에게 넘기면 앞사람이 읽은 내용이 섞여 들어갑니다. [Prompt cache가 새던 문제](/papers/prompt-cache-audit/)의 다음 형태라고 생각하고 지켜볼 만합니다. 아직 널리 쓰이는 서비스는 없지만, 새 구조가 나올 때 무엇이 어디에 남는지 묻는 습관은 지금부터 들여도 좋습니다.
