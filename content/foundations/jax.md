---
title: "JAX, 함수를 받아 새 함수를 돌려주는 도구"
linkTitle: "JAX"
description: "PyTorch와 나란히 쓰이는 JAX는 함수를 미분하고, 묶고, 여러 개로 늘립니다. grad, vmap, jit를 짧은 코드로 익히고 처음 만나는 함정 세 가지를 봅니다."
terms: [tensor, gradient, autograd, jit, loss]
weight: 104
stage: 10
components: [pretraining, gpu]
refs:
  papers:
    - { t: "Compiling machine learning programs via high-level tracing", who: "Frostig, Johnson, Leary", y: 2018, url: "https://cs.stanford.edu/~rfrostig/pubs/jax-mlsys2018.pdf", note: "JAX를 처음 소개한 짧은 논문. 함수를 한 번 지나가 보며 계산을 기록하는 방법을 설명합니다." }
    - { t: "Thinking in JAX", who: "JAX 공식 문서", y: 2026, url: "https://docs.jax.dev/en/latest/notebooks/thinking_in_jax.html", note: "처음 배우는 사람이 부딪히는 규칙을 정리한 안내서." }
  code:
    - { repo: "google/flax", ref: "0cd5f1fae8df4b72833ecb2d3d8ab966ac62a811", path: "README.md", what: "JAX로 신경망을 짤 때 쓰는 Flax NNX의 소개와 예제." }
---

수학 시간에 미분을 배울 때 우리는 함수를 받아 새 함수를 만들었습니다. x²을 넣으면 2x가 나왔습니다. JAX는 이 생각을 그대로 코드로 옮겼습니다.

[PyTorch](/foundations/pytorch/)는 계산을 하고 나서 `backward()`로 기록을 거슬러 올라갑니다. JAX는 함수를 넘기면 그 함수를 미분하는 새 함수를 돌려줍니다.

```python
import jax, jax.numpy as jnp

def loss(w, x, y):
    return (w * x - y) ** 2

print(loss(1., 3., 6.))              # 9.0
print(jax.grad(loss)(1., 3., 6.))    # -18.0
```

앞 글에서 본 9와 −18이 똑같이 나옵니다. `requires_grad` 표시도 `backward()` 호출도 없습니다. `jax.grad(loss)`가 이미 "gradient를 구하는 함수"입니다.

## 함수에 끼우는 세 가지 부품

`grad`와 같은 부품이 둘 더 있습니다. `vmap`은 한 개를 처리하는 함수를 여러 개를 처리하는 함수로 바꿉니다.

```python
xs = jnp.array([1., 2., 3.])
ys = jnp.array([2., 4., 6.])
per_example = jax.vmap(jax.grad(loss), in_axes=(None, 0, 0))
print(per_example(1., xs, ys))       # [ -2.  -8. -18.]
```

`in_axes=(None, 0, 0)`은 w는 함께 쓰고 x와 y는 하나씩 나눠 주라는 말입니다. 데이터 하나하나의 gradient가 따로 나왔습니다. PyTorch의 `backward()`는 보통 이 셋을 합친 값만 줍니다. 데이터마다 따로 보고 싶은 연구, 예를 들어 어느 학습 데이터가 모델을 크게 흔드는지 찾는 일에서 편리합니다.

`jit`는 함수를 묶어서 빠르게 만듭니다. 숫자 100만 개에 사인 계산을 100번 되풀이하는 함수를 노트북 CPU에서 재 봤습니다.

| 부르는 방법 | 걸린 시간 |
|---|---|
| 그냥 부르기 | 347 ms |
| `jax.jit`로 처음 부르기 | 566 ms |
| `jax.jit`로 두 번째부터 | 약 90 ms |

처음에는 오히려 느립니다. 계산 순서를 살펴 기계에 맞는 코드를 만드는 시간이 들어갑니다. 두 번째부터는 만들어 둔 코드를 쓰니 네 배 가까이 빨라졌습니다. 같은 계산을 수십만 번 되풀이하는 학습에서는 처음의 손해가 금방 지워집니다.

세 부품은 겹쳐 끼울 수 있습니다. `jax.jit(jax.vmap(jax.grad(loss)))`는 데이터마다 gradient를 구하는 일을 통째로 묶은 함수입니다. 논문에서 composable이라고 부르는 성질입니다.

## 함정 하나, 출력이 한 번만 나온다

```python
@jax.jit
def double(a):
    print("추적하는 중")
    return a * 2

double(1.); double(2.); double(3.)
# 추적하는 중
```

세 번 불렀는데 글은 한 번만 찍혔습니다. `jit`는 처음 부를 때 가짜 입력을 넣어 함수를 한 번 지나가 보며 계산만 받아 적습니다. 그다음부터는 받아 적은 계산만 돌립니다. `print`는 계산이 아니라서 빠집니다.

같은 까닭으로 `if a > 0:`처럼 입력값에 따라 갈라지는 코드도 오류가 납니다. 받아 적는 동안에는 a가 얼마인지 모르기 때문입니다. 값을 보고 싶으면 `jax.debug.print`를, 갈라지는 계산에는 `jnp.where`를 씁니다.

## 함정 둘, 배열을 고칠 수 없다

```python
a = jnp.zeros(3)
a[0] = 1                    # TypeError: JAX arrays are immutable ...
b = a.at[0].set(1.)         # [1. 0. 0.]  새 배열을 돌려준다
```

원본은 그대로 두고 고친 사본을 돌려줍니다. 함수가 바깥의 무언가를 몰래 바꾸지 않는다는 약속이 있어야 마음 놓고 미분하고 묶을 수 있습니다.

## 함정 셋, 난수가 매번 같다

```python
key = jax.random.key(0)
print(jax.random.normal(key), jax.random.normal(key))   # 1.6226422 1.6226422

k1, k2 = jax.random.split(key)
print(jax.random.normal(k1), jax.random.normal(k2))     # 1.0040143 -2.4424558
```

같은 열쇠를 넣으면 같은 숫자가 나옵니다. 새 난수가 필요하면 열쇠를 나눠야 합니다. 번거로워 보이지만 컴퓨터 수백 대에서 돌린 실험도 똑같이 다시 할 수 있습니다. PyTorch에서 `manual_seed`를 어디서 불렀는지 찾아 헤맨 적이 있다면 고마운 규칙입니다.

## 신경망은 Flax로

JAX에는 layer가 없습니다. 신경망은 그 위에 얹은 Flax로 짜고, optimizer는 Optax에서 가져옵니다. 요즘의 Flax NNX는 PyTorch와 모양이 꽤 닮았습니다.

```python
from flax import nnx
import optax

class Net(nnx.Module):
    def __init__(self, rngs):
        self.a = nnx.Linear(2, 16, rngs=rngs)
        self.b = nnx.Linear(16, 1, rngs=rngs)
    def __call__(self, x):
        return self.b(jnp.tanh(self.a(x)))

model = Net(nnx.Rngs(0))
opt = nnx.Optimizer(model, optax.adam(0.05), wrt=nnx.Param)

@nnx.jit
def step(model, opt, x, y):
    loss, grads = nnx.value_and_grad(lambda m: ((m(x) - y) ** 2).mean())(model)
    opt.update(model, grads)
    return loss
```

둘 중 하나만 1일 때 1을 내는 XOR 문제를 300번 가르치자 `[0. 1. 1. 0.]`을 정확히 맞혔습니다.

JAX와 Flax는 버전을 맞춰 설치하세요. 2026년 12월 31일 기준 Flax 0.12.12는 JAX 0.12.2에서 `import`가 되지 않았고, 0.11.2에서는 문제없었습니다.

## 언제 JAX를 고를까

| | PyTorch | JAX |
|---|---|---|
| 처음 배우기 | 쉽다. 파이썬 그대로 한 줄씩 돈다 | 규칙 몇 가지를 먼저 익혀야 한다 |
| 공개 모델과 예제 | 대부분 여기서 먼저 나온다 | 적다 |
| 잘 맞는 하드웨어 | NVIDIA GPU | Google TPU, 그리고 GPU |
| 미분을 여러 번 겹치는 연구 | 된다 | 특히 편하다 |

[MeanFlow](/foundations/meanflow/)의 공식 코드가 JAX로 쓰인 것도 마지막 줄과 관련이 있습니다. 미분의 특별한 형태인 JVP를 함수 하나로 구할 수 있어서 논문의 식이 코드에 거의 그대로 남습니다.

비슷한 이름을 두 개 더 만나게 됩니다. Keras 3은 같은 코드를 PyTorch, JAX, TensorFlow 위에서 골라 돌리는 껍데기입니다. MLX는 Apple이 자기 칩에 맞춰 만든 도구로, 맥북에서 모델을 돌리는 사람들이 많이 씁니다.

모델 구조를 배우는 중이라면 PyTorch 하나로 충분합니다. 읽고 싶은 논문의 코드가 JAX일 때 이 글로 돌아오세요. 이제 다 배운 모델을 여러 사람에게 내놓는 [서빙 라이브러리](/foundations/serving-libraries/)로 갑니다.
