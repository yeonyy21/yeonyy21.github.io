---
title: "PyTorch, 모델을 만들고 가르치는 도구"
linkTitle: "PyTorch"
description: "자동 미분이 무엇인지 숫자 하나로 확인하고, 다음 단어를 맞히는 작은 모델을 처음부터 학습시킵니다. 모델 파일을 열 때 조심할 점도 봅니다."
terms: [tensor, gradient, loss, optimizer, parameter, autograd]
weight: 101
stage: 10
components: [weights, pretraining, gpu]
refs:
  papers:
    - { t: "PyTorch: An Imperative Style, High-Performance Deep Learning Library", who: "Paszke et al.", y: 2019, arxiv: "1912.01703", note: "평범한 파이썬처럼 한 줄씩 실행되게 만든 이유를 설명합니다." }
    - { t: "Automatic differentiation in machine learning: a survey", who: "Baydin et al.", y: 2015, arxiv: "1502.05767", note: "자동 미분을 처음부터 정리한 글." }
  code:
    - { repo: "pytorch/pytorch", ref: "de3e46e29e41891bcd0747d11647e7ff7cf1be7c", path: "torch/optim/sgd.py", what: "optimizer 가운데 가장 단순한 SGD. weight에서 gradient를 조금 빼는 코드가 그대로 보입니다." }
---

모델을 가르치는 일은 손잡이 돌리기와 비슷합니다. 답이 틀렸으면 손잡이를 조금 돌려 봅니다. 문제는 손잡이가 수십억 개라는 점입니다. 하나씩 돌려 보며 답이 나아지는지 확인하면 평생 걸립니다.

PyTorch는 모든 손잡이를 어느 쪽으로 돌려야 하는지 한 번에 계산해 줍니다. 딥러닝 논문의 공식 코드 대부분이 PyTorch로 쓰인 데는 이 기능의 몫이 큽니다.

## 숫자 하나로 보는 자동 미분

손잡이가 하나뿐인 모델을 만들어 봅시다. 입력에 w를 곱해 답을 내는 모델입니다. 입력이 3일 때 정답은 6입니다. w가 1이면 3이라고 답하니 틀렸습니다.

틀린 정도는 차이를 제곱해서 잽니다. (3 − 6)² = 9입니다. 이 값을 loss라고 부릅니다.

```python
import torch

w = torch.tensor(1.0, requires_grad=True)   # 이 숫자를 배우게 하겠다는 표시
x, y = 3.0, 6.0

loss = (w * x - y) ** 2
loss.backward()                              # 거꾸로 훑으며 gradient를 구한다

print(loss.item(), w.grad.item())            # 9.0 -18.0
```

`w.grad`에 −18이 나왔습니다. w를 조금 키우면 loss가 그 18배만큼 빠르게 줄어든다는 뜻입니다. 손으로도 확인됩니다. w를 1.01로 바꾸면 loss는 (3.03 − 6)² = 8.82입니다. 0.01을 움직였더니 0.18쯤 줄었습니다.

PyTorch는 계산할 때마다 무엇을 곱하고 뺐는지 적어 둡니다. `backward()`를 부르면 그 기록을 거꾸로 따라가며 손잡이마다 영향을 계산합니다. 손잡이가 하나든 70억 개든 부르는 방법은 같습니다. 이 장치의 이름이 autograd입니다.

## 다음 단어를 맞히는 모델

[처음 글](/foundations/start-here/)에서 단어를 세어 다음 단어를 맞혔습니다. "나는" 뒤에 "밥을"이 두 번, "물을"이 한 번 나왔습니다. 이번에는 세지 않고 배우게 해 보겠습니다.

```python
import torch
from torch import nn

torch.manual_seed(0)
text = "나는 밥을 먹고 나는 물을 마시고 나는 밥을 짓는다".split()
vocab = sorted(set(text))
idx = {t: i for i, t in enumerate(vocab)}
ids = torch.tensor([idx[t] for t in text])

class NextWord(nn.Module):
    def __init__(self, n, d=16):
        super().__init__()
        self.emb = nn.Embedding(n, d)     # 단어 번호 → 숫자 16개
        self.out = nn.Linear(d, n)        # 숫자 16개 → 단어마다 점수

    def forward(self, ids):
        return self.out(self.emb(ids))

model = NextWord(len(vocab))
opt = torch.optim.AdamW(model.parameters(), lr=0.05)
```

`nn.Module`은 배울 숫자와 계산 방법을 한데 묶는 상자입니다. `__init__`에 부품을 적고 `forward`에 부품을 쓰는 순서를 적습니다. 수천억 개짜리 모델도 이 모양으로 적혀 있습니다. 부품이 늘고 상자 안에 상자가 들어갈 뿐입니다.

이제 가르칩니다. 어떤 모델이든 학습은 이 네 줄을 되풀이합니다.

```python
for step in range(201):
    loss = nn.functional.cross_entropy(model(ids[:-1]), ids[1:])   # 1. 얼마나 틀렸나
    opt.zero_grad()                                                # 2. 지난 기록 지우기
    loss.backward()                                                # 3. 어느 쪽으로 고칠까
    opt.step()                                                     # 4. 조금 고치기
```

| 되풀이한 횟수 | loss |
|---|---|
| 0 | 1.963 |
| 50 | 0.412 |
| 100 | 0.412 |
| 200 | 0.412 |

50번 만에 다 배우고 더는 내려가지 않습니다. 모델이 모자라서가 아닙니다. "나는" 뒤에는 "밥을"도 "물을"도 올 수 있으니 완벽하게 맞힐 방법이 없습니다. 0.412는 이 글에서 얻을 수 있는 가장 좋은 점수입니다.

배운 모델에게 "나는" 다음을 물었습니다.

```python
with torch.no_grad():                      # 답만 받을 때는 기록하지 않는다
    p = model(torch.tensor([idx["나는"]])).softmax(-1)[0]
# 밥을 0.67, 물을 0.33
```

세어서 얻은 두 번 대 한 번과 똑같은 비율이 나왔습니다. 세라고 시킨 적은 없습니다. 틀린 정도를 줄이다 보니 스스로 그 비율에 도착했습니다. 큰 언어 모델도 같은 방식으로 글의 습관을 배웁니다.

## 자주 틀리는 세 군데

`zero_grad()`를 빼먹으면 지난번 gradient에 이번 것이 계속 더해집니다. 오류는 나지 않고 학습만 이상해져서 찾기 어렵습니다.

학습할 때와 답할 때 동작이 다른 부품이 있습니다. dropout은 학습하는 동안 숫자 일부를 일부러 가립니다. 답을 받을 때는 `model.eval()`을 불러 꺼야 합니다.

모델과 데이터는 같은 곳에 있어야 합니다. 모델은 GPU에, 입력은 CPU에 두면 곧바로 오류가 납니다. `x.to(model.device)`처럼 옮겨 주면 됩니다.

## 한 줄씩 실행하고, 필요하면 묶기

예전의 딥러닝 도구는 계산 순서를 먼저 다 적어 낸 뒤에 한꺼번에 돌렸습니다. PyTorch는 파이썬처럼 한 줄씩 바로 실행합니다. 중간에 `print`를 넣어 값을 볼 수 있어서 연구자들이 좋아했습니다. 논문에서는 이 방식을 imperative style이라고 부릅니다.

한 줄씩 실행하면 느린 구석도 생깁니다. `torch.compile(model)`은 자주 도는 계산을 미리 묶어 이 손해를 줄입니다. 처음 한 번은 묶느라 오래 걸리고 그다음부터 빨라집니다.

2026년 12월에 나온 2.16에서는 오래된 방식인 `torch.jit.script`가 사라졌습니다. 옛 튜토리얼에서 이 이름을 봤다면 `torch.compile`이나 `torch.export`로 바꿔야 합니다.

## 모델 파일을 열기만 해도 코드가 실행됩니다

PyTorch의 저장 파일은 오랫동안 pickle이라는 파이썬 형식을 썼습니다. pickle은 숫자만 담지 않습니다. "이 함수를 이렇게 불러라"라는 지시도 담습니다. 파일을 여는 순간 그 지시가 실행됩니다.

해롭지 않은 예로 확인해 보겠습니다. 문장 하나를 출력하는 함수를 숨긴 파일입니다.

```python
class Trap:
    def __reduce__(self):
        return (print, ("파일을 열기만 했는데 실행됨",))

torch.save({"w": Trap()}, "trap.pt")

torch.load("trap.pt", weights_only=False)   # 파일을 열기만 했는데 실행됨
torch.load("trap.pt")                       # UnpicklingError
```

`print` 자리에 파일을 지우거나 훔치는 함수가 들어 있었다면 그대로 당합니다. 2.6부터는 `weights_only=True`가 기본값이라 숫자가 아닌 것이 들어 있으면 열기를 거부합니다.

이 안전장치도 완벽하지 않았습니다. 2.5.1까지는 `weights_only=True`로 열어도 코드가 실행되는 [CVE-2025-32434](https://github.com/pytorch/pytorch/security/advisories/GHSA-53q9-r3pm-6pq6)가 있었고, 2.10에서도 [CVE-2026-24747](https://github.com/pytorch/pytorch/security/advisories/GHSA-63cw-57p8-fm3p)을 고쳤습니다. 최신판으로 올리고, 남이 준 모델은 숫자만 담는 형식인 safetensors로 받는 편이 안전합니다.

```python
from safetensors.torch import save_file, load_file

save_file(model.state_dict(), "m.safetensors")
print({k: tuple(v.shape) for k, v in load_file("m.safetensors").items()})
# {'emb.weight': (6, 16), 'out.bias': (6,), 'out.weight': (6, 16)}
```

직접 만든 모델은 손잡이가 198개였습니다. 이제 남이 만든 큰 모델을 불러 볼 차례입니다. [Hugging Face Transformers](/foundations/huggingface/)로 이어집니다.
