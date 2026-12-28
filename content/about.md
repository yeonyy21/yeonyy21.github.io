---
title: "소개"
description: "경찰대학에서 범죄수사학을 공부하며 AI 보안 엔지니어를 준비하고 있습니다. 연구와 프로젝트, 교육 이력을 모았습니다."
ShowToc: true
hidemeta: true
---

경찰대학 법학과에서 범죄수사학을 전공하고 있습니다. 정보보안과 데이터 사이언스를 함께 공부하며, AI 보안을 다루는 엔지니어가 되는 것이 목표입니다.

이 블로그에는 언어 모델이 어떻게 생겼고 어디서 공격당하는지를 공부한 내용을 적습니다. 처음 오셨다면 [여기서 시작하기](/foundations/start-here/)부터 읽어 보세요.

## 프로젝트

### 마약 범죄 이미지 자동 분류

디지털 포렌식으로 확보한 수많은 사진을 네 종류로 나누는 시스템입니다. LLaVA 1.6을 QLoRA로 fine-tuning해서 정확도를 49.6%에서 96.34%로 올렸습니다. 한국정보기술학회 2025년 하계 학술대회 논문의 코드입니다.

[코드 보기](https://github.com/yeonyy21/MayakInvestigation_LLaVA_FineTuned) · 관련 글 [LLaVA 논문 노트](/papers/llava/), [Fine-tuning 실전](/foundations/finetuning-recipes/)

### 오토바이 안전모 착용 판독

CCTV 사진 속 운전자가 안전모를 썼는지 묻고 답하는 모델입니다. 안전모를 쓴 사람을 안 썼다고 잘못 본 경우가 25건에서 3건으로 줄었고, 정확도는 88%에서 95%가 됐습니다. 경찰대학 캡스톤 디자인 수업에서 진행했고 데이터포렌식학회(2025) 연구로 이어졌습니다.

[코드 보기](https://github.com/yeonyy21/TrafficVLM_LLaVA_FineTuned) · 관련 글 [VLM](/foundations/vlm/)

### RAG를 붙인 deepfake 탐지

얼굴의 pixel만 보는 탐지기는 손가락이 여섯 개인 사진을 놓치곤 합니다. pixel 분석 결과에 이미지 설명과 포렌식 지식 검색을 더해 마지막 판단을 내리는 실험입니다.

[두 단계 탐지기](https://github.com/yeonyy21/The_RAGDeepfakeDetector-) · [인물 확인과 뉴스 검색을 붙인 버전](https://github.com/yeonyy21/Deepfake_plus_RAG) · 관련 글 [RAG 깊이 보기](/foundations/rag-deep-dive/)

### Starlink 취약점 제보

SpaceX Starlink의 취약점을 찾아 제보했습니다. [연구 기록](https://github.com/yeonyy21/Starlink-Research)

## 연구

| 제목 | 학회 |
|---|---|
| LLaVA 1.6 기반 마약 범죄 수사 지원 디지털 포렌식 이미지 자동 분류 시스템 | 한국정보기술학회 하계 학술대회, 2025 |
| LLaVA 1.6 기반 오토바이 안전모 착용 여부 자동 판독 시스템 | 데이터포렌식학회, 2025 |
| 불법 유해사이트 연결 실태 분석, 사회 연결망 분석(SNA)을 중심으로 | 데이터포렌식학회, 2025 |
| 형사사건 수사기록 비식별화를 위한 LLaMA3 기반 개인정보 태깅 및 비식별화 처리 연구 | 한국정보기술학회 추계 학술대회, 2024 |

## 교육과 자격

| 언제 | 무엇 |
|---|---|
| 2025 | KITRI BoB(차세대 보안 리더 양성 프로그램) 13기 취약점 분석 트랙 수료 |
| 2024 | KITRI 화이트햇스쿨 수료 |
| 2023 | KISA K-Shield Start-Up Jr. 수료 |
| 2023 | 빅데이터분석 준전문가, 정보처리기능사 |

경찰대학 치안데이터과학연구센터(PSDS) 학생연구원 이력도 있습니다. BoB와 화이트햇스쿨이 궁금하다면 [후기 글](/posts/)을 읽어 보세요.

## 연락

GitHub [@yeonyy21](https://github.com/yeonyy21)로 연락해 주세요. 글에서 틀린 곳을 찾으면 [블로그 저장소](https://github.com/yeonyy21/yeonyy21.github.io)에 issue를 남겨 주셔도 됩니다.
