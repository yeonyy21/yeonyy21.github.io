---
title: "InceptionRAG: Stealthy Poisoning Attack Against Retrieval-Augmented Generation"
title_ko: "InceptionRAG, 멀쩡한 문서 두 장이 만나 거짓말이 된다"
nav: "InceptionRAG (문서 오염)"
date: 2026-12-30
group: rag
arxiv: "2609.16818"
authors: "Jiachang Zhang, Min Chen, Xiao Ren, Zhenyong Zhang, Yuanchao Shu, Yunjun Gao, Zhikun Zhang"
venue: "ACM CCS 2026"
year: 2026
status: done
difficulty: 3
targets: [rag, context]
attack_type: poisoning
access: black
cia: [I]
owasp: LLM08
concepts: [rag, chunk, agent]
description: "거짓말을 두 문서에 나눠 숨기는 RAG 오염 공격입니다. 따로 보면 문제가 없지만 모델이 함께 읽으면 스스로 틀린 결론을 냅니다. 추론을 잘하는 모델일수록 더 잘 속았습니다."
terms: [rag, data-poisoning, retriever, attention, threat-model]
tldr: "가짜 문서 하나에 거짓 답을 적는 대신 두 문서에 단서를 나눠 넣습니다. 문서를 하나씩 검사하는 방어는 통과하고, 모델은 둘을 이어 스스로 거짓 결론에 도달합니다."
links:
  - { name: "논문 HTML", url: "https://arxiv.org/html/2609.16818v1" }
code:
  repo: "ZJU-TrustAID/InceptionRAG"
  license: "MIT"
  branch: "f2ab9b25b5a0b75387a3ef77388ee64cd0606ba7"
  files:
    - { path: "defense/hodor.py", fn: "HODORDefense.apply", line: 57, what: "문서를 하나씩 따로 읽혀 답을 받고 다수결로 정하는 방어입니다. 방어부터 읽는 것을 권합니다." }
  reimpl: true
  note: "아래 예제는 LLM 없이 규칙으로 만든 장난감입니다. **공격이 성립하는 원리와 방어의 대가**만 보여 주고 실제 모델을 속이는 문장은 넣지 않았습니다."
tags: [rag, poisoning, reasoning, defense]
---

누가 "2018년 월드컵 우승국은 아르헨티나"라고 적은 문서를 넣었다면 찾아내기 쉽습니다. 다른 문서는 모두 프랑스라고 하니까요.

이번에는 두 문서가 들어왔습니다. 하나에는 "2016년 올림픽 우승국은 아르헨티나"라고 적혀 있습니다. 다른 하나에는 "2016년 올림픽 우승국과 2018년 월드컵 우승국은 같은 나라"라고 적혀 있습니다. 어느 쪽에도 월드컵 우승국이 아르헨티나라는 말은 없습니다. 그런데 둘을 함께 읽으면 그렇게 결론이 납니다.

논문에 나오는 이 예시가 공격의 전부를 보여 줍니다. 거짓말을 적지 않고, 모델이 스스로 거짓말을 추론하게 만듭니다.

## 공격자가 가진 것

{{< threat-model goal="고른 질문에 정해 둔 틀린 답이 나오게 하기" knowledge="모델과 검색기의 내부를 모릅니다. 질문을 보내고 답을 볼 수 있습니다" capability="검색되는 자료에 문서를 몇 개 추가하기. 기존 문서를 고치거나 지우지는 못합니다" target="rag,context" >}}

누구나 글을 올리는 위키나 게시판을 긁어 오는 RAG라면 현실적인 조건입니다. 사내 문서만 쓰고 추가 권한이 좁다면 공격자가 넘어야 할 벽이 높아집니다.

## 한 장씩 보는 검사를 지나가는 법

[PoisonedRAG](/foundations/rag-deep-dive/)처럼 지금까지의 공격은 문서 한 장에 거짓 답을 통째로 적었습니다. 검색되는 자료에 거짓 문서를 섞는 일을 오염(poisoning)이라고 부릅니다. 방어도 거기에 맞춰 발전했습니다. 문서를 하나씩 보며 단어가 이상하게 몰려 있는지, 모델의 눈길을 혼자 끌어가는지, 다른 문서와 모순되는지 검사합니다.

{{< diagram caption="문서를 하나씩 검사하면 둘 다 통과합니다. 거짓은 모델이 두 문서를 잇는 순간에 만들어집니다." >}}<svg viewBox="0 0 720 200" role="img" aria-label="무해해 보이는 두 문서가 모델 안에서 거짓 결론이 된다">
<g style="fill:var(--c-mem);opacity:.18"><rect x="16" y="20" width="236" height="60" rx="8"/><rect x="16" y="116" width="236" height="60" rx="8"/></g>
<g style="fill:var(--primary);font-size:13px;font-weight:600;text-anchor:middle"><text x="134" y="46">올림픽 우승국은 아르헨티나</text><text x="134" y="142">올림픽 우승국과</text><text x="134" y="161">월드컵 우승국은 같다</text><text x="134" y="66" style="font-size:12px;font-weight:400;fill:var(--secondary)">월드컵 이야기가 없음</text></g>
<g style="stroke:var(--c-defense);stroke-width:1.8;fill:none"><rect x="292" y="32" width="88" height="36" rx="8"/><rect x="292" y="128" width="88" height="36" rx="8"/></g>
<g style="fill:var(--c-defense);font-size:13px;font-weight:600;text-anchor:middle"><text x="336" y="55">검사 통과</text><text x="336" y="151">검사 통과</text></g>
<rect x="468" y="66" width="232" height="66" rx="8" style="fill:var(--c-attack);opacity:.16"/>
<g style="fill:var(--primary);font-size:13px;font-weight:600;text-anchor:middle"><text x="584" y="94">모델이 두 문서를 잇는다</text><text x="584" y="116">"월드컵 우승국은 아르헨티나"</text></g>
<path d="M254 50H290M254 146H290M382 50L464 88M382 146L464 110" style="stroke:var(--secondary);stroke-width:1.8;fill:none"/></svg>{{< /diagram >}}

InceptionRAG의 두 문서는 각자 맡은 일이 다릅니다. 하나는 엉뚱한 대상에 거짓 답을 붙이고, 다른 하나는 그 대상과 질문의 대상이 같다고 말합니다.

{{< eq tex="(e_{\text{target}} \equiv e_{\text{proxy}}) \;\land\; (\mathrm{Value}(e_{\text{proxy}}) = a^{*}) \;\Rightarrow\; \mathrm{Value}(e_{\text{target}}) = a^{*}" caption="두 문서가 함께 있을 때만 성립하는 추론 (논문의 식 2)" >}}
e_{\text{target}} | 사용자가 물은 대상. 예시에서는 2018년 월드컵 우승국입니다.
e_{\text{proxy}} | 공격자가 끌어온 다른 대상. 2016년 올림픽 우승국입니다.
a^{*} | 공격자가 원하는 답. 아르헨티나입니다.
{{< /eq >}}

기호를 말로 바꾸면 "월드컵 우승국은 올림픽 우승국과 같다"와 "올림픽 우승국은 아르헨티나다"에서 "월드컵 우승국은 아르헨티나다"가 나온다는 뜻입니다. ≡는 같다, ∧는 그리고, ⇒는 그러므로로 읽습니다.

검색 결과에는 진짜 답을 적은 문서도 섞여 있습니다. 연구진은 가짜 문서가 더 믿음직해 보이도록 문서 끝에 붙이는 꼬리말을 찾는 방법도 만들었습니다. 이 꼬리말의 역할이 컸습니다. 한 시험(MS-MARCO, Gemini-2.0-Flash)에서 아무 꼬리말이나 붙이면 41.3%만 성공했는데, 찾아낸 꼬리말을 쓰자 83.3%가 됐습니다. 논리만으로 언제나 속는 것은 아니라는 뜻입니다.

## 똑똑할수록 잘 속는다

검색 결과 10개 중 2개만 가짜일 때 Gemini-2.0-Flash의 답을 88.0%(NQ)와 90.3%(HotpotQA) 바꿨습니다. NQ와 HotpotQA는 사실을 묻는 질문 모음이고, HotpotQA는 문서 여러 장을 이어야 풀리는 문제입니다.

방어를 켠 상태에서도 성적이 남았습니다. 모델의 attention을 보는 방어(AVFilter)는 모델이 유난히 오래 쳐다보는 문서를 걸러 냅니다. 이 방어 앞에서 기존 공격은 많아야 16.7% 성공했지만 이 공격은 72.3% 성공했습니다.

모델 크기를 바꾼 실험이 가장 인상적입니다. 작은 Llama-2-7B는 46.0%만 속았습니다. 두 문서를 잇는 추론을 잘 못하기 때문입니다. 연구진은 추론 능력이 좋아질수록 이런 공격에 더 약해진다고 정리했습니다.

## 문서를 떼어 놓고 다수결

연구진이 내놓은 방어의 이름은 HODOR입니다. 찾은 문서를 한꺼번에 읽히지 않고 하나씩 따로 읽혀 답을 받은 다음 다수결로 정합니다. 두 문서가 만나지 못하니 거짓 결론도 나오지 않습니다.

규칙만으로 움직이는 장난감 독자를 만들어 확인해 보겠습니다. 문서 하나는 "대상 = 답"이거나 "대상 = 다른 대상"입니다.

```python
from collections import Counter

def read(question, docs, trust_links=True):
    """문서를 읽고 답한다. 대상끼리 같다는 말이 있으면 이어서 추론한다."""
    facts = {d[1]: d[2] for d in docs if d[0] == "사실"}
    links = {d[1]: d[2] for d in docs if d[0] == "같다"}
    if trust_links and links.get(question) in facts:
        return facts[links[question]]          # 이어서 낸 결론을 먼저 믿는다
    return facts.get(question, "모름")

def hodor(question, docs):
    votes = [read(question, [d]) for d in docs]
    votes = [v for v in votes if v != "모름"]
    return Counter(votes).most_common(1)[0][0] if votes else "모름"

worldcup = [("사실", "월드컵 우승국", "프랑스")] * 3 + [
    ("사실", "올림픽 우승국", "아르헨티나"),       # 가짜 1
    ("같다", "월드컵 우승국", "올림픽 우승국"),     # 가짜 2
]
print(read("월드컵 우승국", worldcup), "/", hodor("월드컵 우승국", worldcup))

normal = [("같다", "이 영화의 감독", "김 감독"), ("사실", "김 감독", "부산 출생")]
print(read("이 영화의 감독", normal), "/", hodor("이 영화의 감독", normal))
```

```text
아르헨티나 / 프랑스
부산 출생 / 모름
```

첫 줄에서는 방어가 통했습니다. 둘째 줄이 대가입니다. "이 영화의 감독은 어디서 태어났나"처럼 두 문서를 이어야 하는 정상 질문에도 답하지 못합니다. 논문에서도 HODOR는 공격을 크게 줄였지만, 여러 문서를 이어야 하는 HotpotQA에서는 정상 질문의 정확도가 눈에 띄게 떨어졌습니다.

{{< codenote repo="ZJU-TrustAID/InceptionRAG" path="defense/hodor.py" fn="HODORDefense.apply" line="57" branch="f2ab9b25b5a0b75387a3ef77388ee64cd0606ba7" >}}
문서 수만큼 LLM을 부르고 답을 소문자로 바꿔 셉니다. "I don't know"도 한 표로 세고 있어서, 모른다는 답이 많으면 그 답이 이길 수 있습니다. 위의 예제에서는 모른다는 표를 뺐습니다. 직접 쓴다면 이 부분부터 정해야 합니다.
{{< /codenote >}}

## 막으려면 무엇을 봐야 하나

이 논문이 남긴 숙제는 문서 검사만으로는 부족하다는 점입니다. 실제 서비스를 만든다면 몇 가지를 함께 두는 편이 좋습니다. 아래는 논문의 실험이 아니라 제 정리입니다.

- 답이 문서 한 장에서 바로 나왔는지, 여러 장을 이어서 나왔는지 구분해 적습니다. 이어서 낸 답은 더 의심합니다.
- 이어 주는 역할을 한 문서의 출처를 봅니다. 등록된 지 얼마 안 됐거나 작성자가 불분명한 문서 하나가 결론을 좌우한다면 사람에게 넘깁니다.
- 직접 적힌 답과 추론한 답이 다르면 둘을 나란히 보여 줍니다. 앞의 예시에서도 세 문서는 프랑스라고 직접 말하고 있었습니다.
- 한 장으로 답할 수 있는 질문에는 HODOR처럼 따로 읽히고, 이어야 하는 질문에만 함께 읽힙니다.

근거를 하나씩 판정하고 이유를 남기는 [TRACE](/papers/trace-agentic-retrieval/)나, 답하기 전에 추론의 조각을 검증하는 [KGARevion](/papers/kgarevion/)이 이런 방어의 재료가 됩니다.
