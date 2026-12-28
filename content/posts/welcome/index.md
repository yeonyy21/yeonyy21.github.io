---
title: "이 블로그를 읽는 방법"
guide: true
date: 2026-12-23
description: "모델 구조를 먼저 공부하고, 그 구조가 어떻게 공격받는지 살펴보는 블로그입니다. 처음 온 분을 위한 안내입니다."
tags: [blog, guide]
ShowToc: true
---

prompt cache를 노린 공격은 KV cache를 알아야 이해됩니다. 다른 사람의 prompt를 훔치는 공격은 MoE의 router를 알아야 이해됩니다. 공격 이름을 외우는 것만으로는 다음 공격을 알아볼 수 없어서, 이 블로그는 모델의 구조부터 공부합니다.

## 어디에 무엇이 있나

[기초](/foundations/)에는 모델의 부품을 하나씩 설명한 글이 있습니다. 대부분 숫자로 직접 계산하고, 움직여 볼 수 있는 그림을 붙였습니다. [논문](/papers/)에는 논문 한 편씩을 식과 코드로 따라 읽은 노트가 있습니다. [모델](/models/)에서는 최신 모델들의 구성을 나란히 비교하고, [공격 지도](/atlas/)에서는 부품을 누르면 그곳을 노리는 공격이 나옵니다. [새 논문](/radar/)은 arXiv의 AI 보안 논문을 날마다 모읍니다. 모르는 단어는 [용어집](/glossary/)에서 찾으면 됩니다.

## 처음이라면

AI 보안이 처음이라면 [여기서 시작하세요](/foundations/start-here/). 수식 없이 전체 그림을 먼저 봅니다.

딥러닝부터 차근차근 가고 싶다면 [Tensor](/foundations/tensors/), [Attention](/foundations/attention/), [Transformer block](/foundations/transformer-block/)을 차례로 읽고 [Transformer 논문](/papers/attention-is-all-you-need/)으로 넘어가세요.

요즘 모델의 구조가 궁금하면 [MLA](/foundations/mla/)와 [MoE](/foundations/moe/)를 읽은 뒤 [Qwen4 해부](/papers/qwen4/)와 [Mistral 5 해부](/papers/mistral-5/)를 보면 됩니다.

내 데이터로 모델을 고치거나 문서를 붙이고 싶다면 [LoRA](/foundations/peft-lora/)와 [RAG](/foundations/rag-agents/)가 출발점입니다.

보안으로 바로 가고 싶다면 [논문 읽는 방법](/papers/how-to-read/)을 보고 [공격 지도](/atlas/)에서 마음에 드는 부품을 고르세요. 첫 논문으로는 [Refusal Direction](/papers/refusal-direction/)을 권합니다.

## 글을 쓸 때 지키는 것

숫자에는 출처를 답니다. 공개되지 않은 값은 비공개라고 적습니다. 논문이 말한 것과 제가 짐작한 것을 섞지 않습니다. 코드는 나중에 저장소가 바뀌어도 같은 줄이 열리도록 고정된 commit으로 연결합니다. 논문 그림은 쓰도록 허락된 것만 옮기고 나머지는 새로 그립니다.

공격 방법은 이해하고 막기 위해 다룹니다. 실습은 자기 컴퓨터나 허락받은 대상에서만 하세요.

틀린 내용을 찾으면 [GitHub 저장소](https://github.com/yeonyy21/yeonyy21.github.io/issues)에 알려 주세요.
