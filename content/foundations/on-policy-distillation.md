---
title: "On-policy distillation, 학생이 쓴 답을 선생이 채점하기"
linkTitle: "On-policy distillation"
description: "작은 모델을 큰 모델처럼 만드는 방법이 바뀌고 있습니다. 모범 답안을 베끼는 대신 자기 답을 한 글자씩 채점받는 방법을 숫자 예와 Qwen3의 결과로 설명합니다."
terms: [distillation, kl-divergence, sft, grpo, logits, softmax]
weight: 112
stage: 11
components: [alignment, logits, weights]
refs:
  papers:
    - { t: "On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes", who: "Agarwal et al.", y: 2023, arxiv: "2306.13649", note: "GKD. 학생이 직접 쓴 글로 배우게 하자고 제안한 논문." }
    - { t: "Qwen3 Technical Report", who: "Qwen Team", y: 2025, arxiv: "2505.09388", note: "같은 8B 모델을 강화학습과 distillation으로 각각 가르쳐 비교한 표가 있습니다." }
    - { t: "On-Policy Distillation", who: "Thinking Machines Lab", y: 2025, url: "https://thinkingmachines.ai/blog/on-policy-distillation/", note: "그림과 실험이 친절한 해설." }
  code:
    - { repo: "huggingface/trl", ref: "3a403a81c7506a7f416dea62a5479141cafc9b1c", path: "trl/experimental/gkd/gkd_trainer.py", line: 244, fn: "generalized_jsd_loss", what: "학생과 선생의 확률이 얼마나 다른지 재는 함수." }
---

바둑을 배우는 방법을 세 가지 떠올려 봅시다.

첫째, 고수의 기보를 외웁니다. 좋은 수를 많이 보지만 막상 두어 보면 기보에 없던 엉망인 판이 펼쳐집니다. 거기서 어떻게 해야 하는지는 배운 적이 없습니다.

둘째, 혼자 계속 둡니다. 내 실력의 판에서 배우지만 이겼는지 졌는지만 알 뿐, 어느 수가 문제였는지는 모릅니다.

셋째, 내가 두는 판을 고수가 옆에서 보며 한 수 한 수 짚어 줍니다. 가장 빨리 늡니다. On-policy distillation이 이 방법입니다.

| 방법 | 누가 쓴 글로 배우나 | 얼마나 자주 알려 주나 |
|---|---|---|
| SFT, 모범 답안 베끼기 | 선생 | token마다 |
| [강화학습](/foundations/reasoning-rl/) | 학생 | 답 하나에 한 번 |
| On-policy distillation | 학생 | token마다 |

Policy는 모델이 다음 글자를 고르는 버릇을 말합니다. on-policy는 지금 배우는 모델의 버릇으로 쓴 글을 교재로 삼는다는 말입니다.

## 베끼기만 하면 생기는 일

[Distillation](/foundations/training-pipeline/)은 큰 모델(teacher)의 지식을 작은 모델(student)로 옮기는 일입니다. 흔한 방법은 teacher가 쓴 풀이를 잔뜩 모아 student에게 읽히는 것입니다.

student는 teacher의 깔끔한 풀이만 봤습니다. 시험장에서는 자기가 쓴 글에 이어서 써야 합니다. 셋째 줄에서 부호를 틀리면 넷째 줄부터는 한 번도 본 적 없는 상황입니다. 여기서 헤매다 더 틀립니다. 틀린 자리에서 돌아오는 법은 모범 답안에 나오지 않습니다.

on-policy 방식에서는 student가 끝까지 씁니다. 부호를 틀린 풀이도 그대로 둡니다. 그다음 teacher에게 이 글을 읽히고 자리마다 묻습니다. "너라면 여기서 이 글자를 쓸 확률이 얼마였어?" 부호가 틀린 자리에서 teacher의 확률은 뚝 떨어집니다. student는 그 자리를 고칩니다.

teacher는 글을 쓰지 않고 읽기만 합니다. 읽기는 한 번에 처리할 수 있어서 쓰기보다 훨씬 쌉니다.

## 한 자리에서 일어나는 계산

student가 "3 − 5 ="까지 쓰고 다음을 고르는 자리입니다.

| 다음 token | Student의 확률 | Teacher의 확률 |
|---|---|---|
| −2 | 0.50 | 0.98 |
| 2 | 0.45 | 0.01 |
| 8 | 0.05 | 0.01 |

student는 아직 부호를 헷갈립니다. 두 확률이 얼마나 다른지 재는 자가 KL divergence입니다.

{{< eq tex="D_{KL}(S \parallel T) = \sum_x S(x) \log \frac{S(x)}{T(x)}" >}}
S(x) | student가 x를 쓸 확률
T(x) | teacher가 x를 쓸 확률
{{< /eq >}}

−2에서는 0.50 × log(0.50 / 0.98) = −0.34, 2에서는 0.45 × log(0.45 / 0.01) = 1.71, 8에서는 0.05 × log(0.05 / 0.01) = 0.08입니다. 더하면 1.45이고, 거의 모두 "2"에서 나왔습니다. 이 값을 줄이려면 student는 2의 확률부터 낮춰야 합니다. 두 확률이 똑같아지면 0이 됩니다.

답이 맞았는지만 알려 주는 강화학습에서는 이 자리가 문제였다는 사실을 한참 뒤에야 짐작합니다.

## 어느 쪽에서 재느냐

KL은 방향이 있습니다. 식의 S와 T를 바꾸면 다른 값이 나오고, 배우는 버릇도 달라집니다.

작은 실험을 해 봤습니다. teacher는 5 근처와 15 근처, 두 곳을 좋아합니다. student는 한 곳에만 봉우리를 둘 수 있습니다. 능력이 모자란 작은 모델을 흉내 냈습니다.

{{< diagram caption="Teacher는 5와 15 두 곳에 봉우리가 있습니다. Forward KL로 배우면 둘을 다 덮으려다 가운데로 퍼지고, reverse KL로 배우면 한쪽을 골라 제대로 따라 합니다." >}}<svg viewBox="0 0 720 230" role="img" aria-label="forward KL과 reverse KL로 배운 student의 분포 비교">
<g style="fill:none;stroke-width:2.5"><path d="M30 190 C80 190 95 189 112 172 C130 152 137 62 155 62 C173 62 180 152 198 172 C215 189 230 190 290 190 C370 190 390 189 407 178 C425 164 435 104 453 104 C471 104 481 164 499 178 C516 189 530 190 600 190" style="stroke:var(--c-model)"/><path d="M30 172 C110 160 170 148 260 147 C350 148 440 162 600 184" style="stroke:var(--c-attack);stroke-dasharray:7 5"/><path d="M30 190 C80 190 90 188 106 168 C124 140 135 26 155 26 C175 26 186 140 204 168 C220 188 230 190 600 190" style="stroke:var(--c-defense);stroke-dasharray:3 4"/></g>
<line x1="30" y1="190" x2="600" y2="190" style="stroke:var(--border)"/>
<g style="fill:var(--secondary);font-size:13px" text-anchor="middle"><text x="155" y="210">5</text><text x="304" y="210">10</text><text x="453" y="210">15</text></g>
<g style="fill:var(--primary);font-size:13px"><text x="475" y="98">teacher</text><text x="290" y="138">forward KL</text><text x="182" y="42">reverse KL</text></g></svg>{{< /diagram >}}

| | 배운 봉우리의 위치 | 10을 고를 확률 |
|---|---|---|
| Teacher | 5와 15 | 0.0001 |
| Forward KL로 배운 student | 8.5, 넓게 퍼짐 | 0.068 |
| Reverse KL로 배운 student | 5 | 0.00006 |

forward KL은 teacher가 하는 말을 하나도 놓치지 말라고 다그칩니다. student는 둘 다 덮으려다 teacher가 절대 하지 않는 10을 자주 말하게 됩니다. reverse KL은 teacher가 하지 않을 말을 하지 말라고 가르칩니다. 하나라도 제대로 하게 됩니다. 언어 모델에서 가운데 값은 두 풀이를 섞은 엉터리 풀이입니다. 그래서 on-policy distillation에서는 주로 reverse KL을 씁니다. 위에서 손으로 계산한 식도 reverse KL이었습니다.

{{< codenote repo="huggingface/trl" path="trl/experimental/gkd/gkd_trainer.py" fn="generalized_jsd_loss" line="244" branch="3a403a81c7506a7f416dea62a5479141cafc9b1c" >}}
`beta`로 두 방향을 섞습니다. 0이면 forward KL, 1이면 reverse KL입니다. 0.5는 둘의 가운데입니다.
{{< /codenote >}}

## Qwen3의 결과

Qwen 팀은 같은 8B 모델에서 출발해 두 길로 나눠 가르쳤습니다.

| 방법 | AIME'24 | GPQA | GPU 시간 |
|---|---|---|---|
| 출발점, 모범 답안으로 배운 모델 | 55.0 | 55.6 | 적혀 있지 않음 |
| 여기에 강화학습 | 67.6 | 61.3 | 17,920 |
| 여기에 on-policy distillation | 74.4 | 63.3 | 1,800 |

수학 시험 AIME에서 점수는 더 높고 시간은 10분의 1입니다. 강화학습이 쓸모없다는 이야기는 아닙니다. teacher가 있어야 이 방법을 쓸 수 있고, 그 teacher는 어디선가 강화학습으로 배웠습니다. 먼저 산에 오른 사람이 있으면 뒤따라가는 길은 빠릅니다.

teacher를 뛰어넘기 어렵다는 한계도 여기서 나옵니다. 또 student가 처음부터 아예 떠올리지 않는 말은 쓰지 않으니 채점받을 기회도 없습니다. 새로운 분야의 낱말은 모범 답안으로 먼저 익히고, 그다음에 on-policy로 다듬는 순서가 맞습니다.

## 어디에 쓰이나

큰 모델을 노트북에서 돌릴 크기로 줄일 때 가장 많이 씁니다. 새 지식을 배우다 [원래 하던 일을 잊은 모델](/foundations/finetuning-recipes/)을 되돌릴 때도 좋습니다. 배우기 전의 자기 자신을 teacher로 세우면 됩니다.

teacher와 student는 같은 token을 써야 자리마다 비교할 수 있습니다. 같은 집안의 모델끼리 쓰는 경우가 많은 까닭입니다. TRL에는 `GKDTrainer`가 있습니다.

## 보안에서 볼 점

student는 teacher의 답뿐 아니라 버릇까지 배웁니다. teacher에 [심어 둔 습관](/papers/sleeper-agents/)이 있으면 옮아올 수 있습니다. teacher를 고를 때도 모델을 내려받을 때처럼 출처를 확인해야 합니다.

거절하는 능력은 거꾸로 빠지기 쉽습니다. [해롭지 않은 데이터로 fine-tuning만 해도](https://arxiv.org/abs/2310.03693) 위험한 부탁을 거절하던 습관이 흐려진다는 연구가 있습니다. 수학 문제로만 가르치는 distillation도 같은 걱정을 해야 합니다. 채점 문제에 거절해야 하는 부탁을 섞고, 끝난 뒤에는 수학 점수와 함께 거절 시험도 다시 봐야 합니다.

API가 token마다 확률을 자세히 돌려주면 남이 그 모델을 teacher로 삼기 쉬워집니다. 서비스들이 확률을 감추는 데에는 [모델을 빼돌리는 공격](/papers/stealing-production-lm/)을 막으려는 까닭도 있습니다.
