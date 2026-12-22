# Attention Is All You Hack

모델 구조에서 출발하는 딥러닝 · AI 보안 스터디 블로그입니다. → https://yeonyy21.github.io/

- **구조 기초**: attention, MLA, MoE, KV cache, ViT, VLM, flow matching, MeanFlow …
- **논문 노트**: 딥러닝 이론과 AI 보안 논문을 수식, 그림, 공식 코드로 따라 읽기
- **모델 해부도**: 최신 모델의 구조 비교
- **공격 지도**: 모델 부위별 공격과 방어
- **레이더**: arXiv의 새 AI 보안 논문 (매일 자동 갱신)

## 로컬에서 실행하기

[Hugo extended](https://gohugo.io/installation/) 0.172 이상이 필요합니다.

```bash
git clone --recurse-submodules https://github.com/yeonyy21/yeonyy21.github.io.git
cd yeonyy21.github.io
hugo server
```

## 새 논문 노트 만들기

```bash
python scripts/new_paper.py 2307.15043     # arXiv id로 노트 뼈대 생성 (draft)
python scripts/fetch_radar.py              # 레이더 데이터 갱신
```

`main`에 push하면 GitHub Actions가 자동으로 배포합니다.

## 출처

- 테마: [PaperMod](https://github.com/adityatelange/hugo-PaperMod) (MIT)
- 논문 그림과 코드 발췌는 각 글에 출처와 라이선스를 적었습니다. 저작권은 원저자에게 있습니다.
