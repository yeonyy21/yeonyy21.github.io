---
title: "Attention Is All You Hack — 이 블로그를 읽는 법"
date: 2026-12-23
description: "모델 구조를 먼저 이해하고, 그 구조가 어떻게 공격받는지 공부하는 블로그입니다. 어디서부터 읽으면 좋을지 안내합니다."
tags: [blog, guide]
ShowToc: true
---

이 블로그의 주제는 한 문장입니다.

> **모델의 구조를 알면, 공격이 왜 통하는지 보인다.**

prompt cache를 노린 공격은 KV cache를 알아야 이해되고, 다른 사람의 prompt를 훔치는 공격은 MoE router를 알아야 이해됩니다. 그래서 여기서는 공격 목록을 외우지 않고 **구조부터** 공부합니다.

## 무엇이 있나

| 메뉴 | 내용 |
|---|---|
| [구조 기초](/foundations/) | tensor, attention, MLA, MoE, KV cache부터 ViT, VLM, flow matching, MeanFlow까지. 대부분 직접 움직여 볼 수 있는 시각화가 있습니다. |
| [논문 노트](/papers/) | 딥러닝 이론 논문과 AI 보안 논문을 수식, 그림, 공식 코드로 따라 읽습니다. |
| [모델 해부도](/models/) | Qwen4, DeepSeek-V4, Kimi K3, Gemma 4 등의 layer, attention, expert 구성을 나란히 비교합니다. |
| [공격 지도](/atlas/) | 모델의 부위를 누르면 그곳을 노리는 공격과 방어가 나옵니다. |
| [레이더](/radar/) | arXiv의 새 AI 보안 논문을 매일 자동으로 모읍니다. |

## 어디서부터 읽을까

**딥러닝이 처음이라면**
1. [Tensor와 shape](/foundations/tensors/)
2. [Attention](/foundations/attention/)
3. [Transformer Block](/foundations/transformer-block/)
4. [Attention Is All You Need](/papers/attention-is-all-you-need/)

**최신 모델의 구조가 궁금하다면**
1. [MLA](/foundations/mla/)와 [MoE](/foundations/moe/)
2. [Efficient Attention](/foundations/efficient-attention/)과 [Linear Attention](/foundations/linear-attention/)
3. [DeepSeek-V4](/papers/deepseek-v4/)와 [Qwen4 해부](/papers/qwen4/)

**보안에 바로 들어가고 싶다면**
1. [AI 보안 논문 읽는 법](/papers/how-to-read/)
2. [공격 지도](/atlas/)에서 관심 있는 부위 고르기
3. [Refusal Direction](/papers/refusal-direction/)과 [GCG](/papers/gcg/)

**이미지 생성이 궁금하다면**
1. [Diffusion](/foundations/diffusion/) → [Flow Matching](/foundations/flow-matching/) → [MeanFlow](/foundations/meanflow/)

## 글을 쓰는 기준

- **숫자에는 출처를 답니다.** 논문의 표 번호나 공식 model card를 적습니다. 공개되지 않은 값은 비공개라고 씁니다.
- **해석과 사실을 나눕니다.** 논문이 말한 것과 읽으면서 든 생각을 구분합니다.
- **코드는 고정된 commit으로 연결합니다.** 저장소가 바뀌어도 같은 줄을 볼 수 있습니다.
- **논문 그림은 허락된 것만 씁니다.** 그렇지 않은 그림은 새로 그리고 원문을 링크합니다.
- **공격 기법은 이해와 방어를 위해 다룹니다.** 실습은 자신의 환경이나 허락받은 대상에서만 하세요.

틀린 내용을 발견하면 [GitHub 저장소](https://github.com/yeonyy21/yeonyy21.github.io/issues)에 알려 주세요.
