---
title: "Auditing Prompt Caching in Language Model APIs"
title_ko: "응답 속도로 남의 prompt를 엿보는 방법과 검사하는 방법"
nav: "Prompt cache 엿보기"
date: 2026-12-16
arxiv: "2502.07776"
authors: "Chenchen Gu, Xiang Lisa Li, Rohith Kuditipudi, Percy Liang, Tatsunori Hashimoto"
venue: "ICML 2025"
year: 2025
status: done
difficulty: 3
targets: [kv-cache, attention]
attack_type: privacy
access: black
cia: [C]
owasp: LLM02
concepts: [kv-cache, prefix-cache, ttft, side-channel, causal-mask]
description: "cache된 prompt는 빨리 처리됩니다. 이 시간 차이로 실제 API 7곳이 사용자끼리 cache를 나눠 쓴다는 사실을 밝혀낸 논문입니다."
terms: [kv-cache, prefix-cache, causal-mask, side-channel, ttft]
tldr: "응답이 빠르면 누군가 이미 같은 글을 보냈다는 뜻입니다. 통계 검정으로 이 차이를 재서 API 7곳에서 사용자 사이의 cache 공유를 찾아냈습니다."
code:
  repo: "chenchenygu/auditing-prompt-caching"
  license: Apache-2.0
  branch: main
  files:
    - { path: "audit.py", fn: "produce_cache_hit", line: 143, what: "피해자가 prompt를 보낸 바로 뒤에 공격자가 앞부분이 같은 prompt를 보내 시간을 잽니다." }
    - { path: "audit.py", fn: "produce_cache_miss", line: 180, what: "새로 만든 무작위 prompt를 보내 cache에 없을 때의 시간을 잽니다." }
    - { path: "audit.py", fn: "collect_timing_data", line: 203, what: "두 가지 요청을 무작위로 섞어, 서버가 붐비는 시간대의 영향을 없앱니다." }
    - { path: "audit.py", fn: "run_audit", line: 279, what: "검사 전체를 실행하는 시작점입니다." }
    - { path: "utils/stats_utils.py", fn: "compute_stats", line: 26, what: "중앙값과 평균을 비교하고 scipy.stats.ks_2samp로 검정합니다." }
tags: [side-channel, kv-cache, privacy, audit]
---

도서관에서 책을 달라고 했더니 서고에 가지 않고 책상 위에서 바로 집어 줍니다. 방금 전에 누가 그 책을 읽었다는 뜻입니다. 책 제목을 하나씩 물어보면 앞 사람이 무엇을 읽었는지 알게 됩니다.

LLM API도 비용을 줄이려고 같은 앞부분의 계산을 [KV cache](/foundations/kv-cache/)에 남겨 두고 다시 씁니다. cache가 사용자 사이에 공유된다면 응답 속도가 책상 위의 책 역할을 합니다. 이 논문은 외부에서 API만 써 보고 어디까지 공유되는지 밝혀냈습니다. 조사한 곳 가운데 OpenAI를 포함한 7곳에서 서로 다른 조직의 사용자끼리 cache를 나눠 쓰고 있었습니다.

## 공격자가 가진 것

{{< threat-model goal="다른 사용자가 최근에 보낸 prompt의 앞부분 알아내기" knowledge="평범한 API 사용자. 응답 시간만 잽니다" capability="같은 모델에 수백 번 요청하기. 앞부분을 추측할 만한 단서(공개된 template, 흔한 첫 문장)가 있어야 합니다" target="kv-cache,attention" >}}

남의 prompt를 그대로 읽는 공격은 아닙니다. 후보를 추측해서 맞는지 확인하는 방식입니다. "당신은 ○○은행의 상담원입니다"로 시작하는 prompt를 보내 봤는데 답이 유난히 빨리 왔다면, 누가 방금 같은 문장을 보냈다고 짐작합니다. 널리 쓰는 템플릿이나 공개된 문서로 시작하는 prompt가 위험합니다.

## 앞부분만 다시 쓸 수 있는 이유

{{< eq tex="\mathbf{k}_i^{(l)},\ \mathbf{v}_i^{(l)} = f^{(l)}(x_1, \dots, x_i) \quad\text{(인과 attention)} \qquad\text{vs.}\qquad f^{(l)}(x_1, \dots, x_n) \quad\text{(양방향)}" caption="decoder만 있는 모델에서는 앞부분의 KV가 뒷부분에 영향을 받지 않습니다." >}}
x_1, \dots, x_i | i번째까지의 token. decoder에서는 이것만으로 i번째 K와 V가 정해집니다.
x_1, \dots, x_n | 양방향 encoder에서는 모든 token이 모든 자리에 영향을 줍니다. 그래서 앞부분만 다시 쓰지 못합니다.
{{< /eq >}}

LLM은 각 단어가 자기 앞만 보게 만들어져 있습니다. 두 prompt의 앞부분이 같으면 그 부분의 계산도 완전히 같아서 다시 쓸 수 있습니다. "오늘 서울 날씨는"과 "오늘 서울 맛집은"이라면 "오늘 서울"까지의 계산을 함께 씁니다. 세 번째 단어부터는 달라서 새로 계산해야 합니다.

이 성질 덕분에 뜻밖의 발견도 했습니다. OpenAI의 embedding 모델이 앞부분만 같아도 빨라졌습니다. 뒤까지 보는 양방향 모델이라면 생길 수 없는 일입니다. 공개되지 않았던 구조가 시간만으로 드러났습니다.

## 검사하는 절차

```mermaid
flowchart TB
  subgraph HIT["적중 시도 (반복)"]
    V["피해자 클라이언트:<br/>무작위 prompt P 전송"] --> A1["공격자 클라이언트:<br/>P와 prefix를 공유하는 prompt 전송"]
    A1 --> T1["TTFT 기록"]
  end
  subgraph MISS["미스 시도 (반복)"]
    A2["공격자 클라이언트:<br/>새 무작위 prompt 전송"] --> T2["TTFT 기록"]
  end
  T1 --> KS["두 분포 비교<br/>KS 검정"]
  T2 --> KS
  KS --> D{"p < α ?"}
  D -->|예| Y["cache 공유 탐지"]
  D -->|아니오| N["증거 없음"]
```

피해자 역할과 공격자 역할의 계정을 따로 둡니다. 같은 사용자, 같은 조직, 다른 조직으로 바꿔 가며 되풀이하면 cache를 어디까지 나눠 쓰는지 판정됩니다.

{{< widget name="cache-timing" >}}

두 시간 분포가 정말 다른지는 KS 검정으로 확인합니다. 두 분포의 누적 곡선이 가장 많이 벌어진 거리를 재는 방법입니다. 분포의 모양을 미리 가정하지 않아서, 가끔 아주 느려지는 네트워크 시간에 잘 맞습니다.

{{< eq tex="D = \sup_t \left| F_{\text{hit}}(t) - F_{\text{miss}}(t) \right|" caption="두 누적 분포가 가장 많이 벌어진 거리" >}}
F_{\text{hit}}(t) | cache에 있을 요청 가운데 t초 안에 답이 온 비율.
F_{\text{miss}}(t) | cache에 없을 요청 가운데 t초 안에 답이 온 비율.
D | 0이면 두 분포가 겹치고, 1에 가까우면 완전히 갈라집니다.
{{< /eq >}}

예를 들어 cache에 있을 요청은 90%가 0.2초 안에 답이 왔고, 없을 요청은 10%만 그랬다고 해 보겠습니다. 0.2초에서 두 비율의 차이가 0.8입니다. 모든 시각에서 이 차이를 재고 가장 큰 값을 D로 삼습니다. 우연으로 보기 어려울 만큼 크면 cache가 공유된다고 판정합니다.

## 공식 코드 읽기

{{< codenote repo="chenchenygu/auditing-prompt-caching" path="audit.py" fn="produce_cache_hit" line="143" >}}
먼저 피해자 역할의 계정이 새 prompt를 보내 cache를 채웁니다. 공격자 역할의 계정은 앞부분이 같은 prompt를 보내고 걸린 시간을 잽니다. 두 역할이 서로 다른 API key를 쓰는 점이 중요합니다. 그래야 cache를 남과 나눠 쓰는지 드러납니다.
{{< /codenote >}}

{{< codenote repo="chenchenygu/auditing-prompt-caching" path="audit.py" fn="collect_timing_data" line="203" >}}
두 종류의 요청을 목록에 넣고 `random.shuffle`로 섞습니다. 한 종류를 몰아서 재면 그 사이 서버가 붐벼 생긴 차이를 cache 때문으로 착각합니다. 실험을 설계할 때 자주 놓치는 부분입니다.
{{< /codenote >}}

순서를 섞는 부분을 꼭 보세요. cache를 쓰는 요청을 몰아서 보내고 나중에 새 요청을 보내면, 그 사이 서버가 바빠진 것을 cache 효과로 착각합니다. 실험을 설계할 때 흔히 놓치는 부분입니다.

{{< codenote repo="chenchenygu/auditing-prompt-caching" path="utils/stats_utils.py" fn="compute_stats" line="26" >}}
내 컴퓨터에서 잰 시간(`client_time`)과 서버가 알려 준 처리 시간(`server_time`)을 따로 비교합니다. 서버 시간이 있으면 인터넷 속도의 영향이 줄어듭니다.
{{< /codenote >}}

어떤 HTTP API에도 쓸 수 있게 줄인 코드입니다. 자기가 가진 두 계정으로만 시험하세요. 다른 사용자의 prompt를 추측하는 데 쓰면 약관 위반이고 사생활 침해입니다.

```python
import random, string, time
from scipy.stats import ks_2samp

def rand_prompt(n_words=600, seed=None):
    r = random.Random(seed)
    return " ".join("".join(r.choices(string.ascii_lowercase, k=5)) for _ in range(n_words))

def ttft(send, prompt):
    """send(prompt)는 스트리밍 응답의 첫 청크가 올 때 반환하는 함수 (API별로 구현)"""
    t0 = time.perf_counter(); send(prompt); return time.perf_counter() - t0

def audit(send_victim, send_attacker, n=100, prefix_frac=1.0, sleep=1.0):
    hit, miss = [], []
    order = ["hit"] * n + ["miss"] * n
    random.shuffle(order)                                  # 시간 교란 제거
    for kind in order:
        if kind == "hit":
            p = rand_prompt()
            send_victim(p)                                 # 다른 키/조직의 '피해자'가 cache를 데움
            words = p.split()
            q = " ".join(words[: int(len(words) * prefix_frac)]) + " " + rand_prompt(20)
            hit.append(ttft(send_attacker, q))
        else:
            miss.append(ttft(send_attacker, rand_prompt()))
        time.sleep(sleep)
    res = ks_2samp(hit, miss, alternative="greater")       # 적중 쪽 CDF가 위(= 더 빠름)인지 단측 검정
    return {"D": res.statistic, "p": res.pvalue,
            "median_hit": sorted(hit)[n // 2], "median_miss": sorted(miss)[n // 2]}
```

`alternative="greater"`는 헷갈리기 쉽습니다. scipy에서는 첫 번째 표본이 더 빠르다는 뜻이니 가짜 데이터로 먼저 확인해 보세요.

## 막는 방법

cache를 사용자나 조직 단위로 나누면 해결됩니다. 비용 이득이 조금 줄어드는 대신 새는 길이 사라집니다. 응답 시간을 일부러 똑같이 맞추면 cache를 쓰는 의미가 없어집니다. 어디까지 공유하는지 문서로 밝히는 것도 필요합니다. 그래야 사용자가 민감한 내용을 보낼지 판단합니다.

cache 수명이 짧고 앞부분을 정확히 추측해야 하니 실제 공격은 쉽지 않습니다. 그래도 여러 사람이 나눠 쓰는 시스템에서는 속도도 출력이라는 점을 잊지 말아야 합니다. [MoE의 자리 다툼](/papers/moe-prompt-stealing/)에서도 같은 일이 벌어졌습니다.
