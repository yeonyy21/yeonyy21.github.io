---
title: "{{ replace .File.ContentBaseName "-" " " | title }}"
title_ko: ""
date: {{ .Date }}
draft: true
arxiv: ""
authors: ""
venue: ""
year: {{ now.Year }}
status: to-read        # to-read | reading | done
difficulty: 3          # 1~5
targets: []            # data/components.yaml id — 예: [attention, kv-cache]
attack_type: ""        # jailbreak | poisoning | extraction | privacy | injection | integrity
access: black          # white | gray | black
cia: []                # [C, I, A]
owasp: ""              # 예: LLM01
concepts: []           # data/glossary.yaml id — 예: [attention, kv-cache]
description: ""
tldr: ""
code:
  repo: ""             # owner/name (없으면 비우고 reimpl: true)
  license: ""
  branch: main
  reimpl: false
  files: []            # - { path: "...", fn: "...", line: 1, what: "..." }
tags: []
---

{{ "{{<" }} pass {{ ">}}" }}

## 세 줄 요약
{{ "{{<" }} tldr {{ ">}}" }}
1. **문제**:
2. **방법**:
3. **결과**:
{{ "{{<" }} /tldr {{ ">}}" }}

## 왜 중요한가

## 배경 지식

## 위협 모델
{{ "{{<" }} threat-model goal="" knowledge="" capability="" target="" {{ ">}}" }}

## 핵심 아이디어

## 방법 — 단계별

## 수식 해부
{{ "{{<" }} eq tex="" {{ ">}}" }}
기호 | 의미
{{ "{{<" }} /eq {{ ">}}" }}

## 코드로 이해하기
### 공식 구현 읽기
### 최소 재구현

## 결과

## 한계와 반론

## 방어 관점
{{ "{{<" }} callout type="defense" {{ ">}}" }}{{ "{{<" }} /callout {{ ">}}" }}

## 내 질문
{{ "{{<" }} callout type="question" {{ ">}}" }}{{ "{{<" }} /callout {{ ">}}" }}
