# Attention Is All You Hack

언어 모델이 어떻게 생겼고 어디서 공격당하는지 공부하는 블로그입니다. https://yeonyy21.github.io/

| 메뉴 | 내용 |
|---|---|
| [기초](https://yeonyy21.github.io/foundations/) | tensor부터 attention, MoE, KV cache, LoRA, RAG, VLM까지 순서대로 읽는 글 |
| [논문](https://yeonyy21.github.io/papers/) | 구조 논문과 보안 논문을 공식 코드와 함께 읽은 노트 |
| [모델](https://yeonyy21.github.io/models/) | 공개된 설정 파일로 비교한 모델 구조 |
| [공격 지도](https://yeonyy21.github.io/atlas/) | 모델의 부위마다 알려진 공격과 방어 |
| [새 논문](https://yeonyy21.github.io/radar/) | arXiv에 올라온 AI 보안 논문. 매일 자동으로 갱신 |
| [용어집](https://yeonyy21.github.io/glossary/) | 처음 보는 말을 한 문장으로 |

AI 보안이 처음이라면 [여기서 시작하기](https://yeonyy21.github.io/foundations/start-here/)부터 읽으면 됩니다.

## 내 컴퓨터에서 보기

[Hugo extended](https://gohugo.io/installation/) 0.172 이상이 필요합니다.

```bash
git clone --recurse-submodules https://github.com/yeonyy21/yeonyy21.github.io.git
cd yeonyy21.github.io
hugo server
```

브라우저에서 http://localhost:1313 을 엽니다.

## 글 쓰기

```bash
python scripts/new_paper.py 2307.15043     # arXiv 번호로 논문 노트의 뼈대 만들기
python scripts/fetch_radar.py              # 새 논문 목록 갱신
```

`main`에 push하면 GitHub Actions가 사이트를 배포합니다.

## 출처

테마는 [PaperMod](https://github.com/adityatelange/hugo-PaperMod)(MIT)입니다. 논문 그림과 코드에는 글마다 출처와 라이선스를 적었습니다. 저작권은 원저자에게 있습니다.
