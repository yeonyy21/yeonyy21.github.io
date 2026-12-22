---
title: "Auditing Prompt Caching in Language Model APIs"
title_ko: "LLM API의 prompt caching 감사 — 응답 속도가 남의 prompt를 누설한다"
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
description: "cache된 prompt는 더 빨리 처리된다. 이 timing 차이를 통계 검정으로 재서 실제 API 공급자 7곳(OpenAI 포함)에서 사용자 간 전역 cache 공유를 탐지했다. 같은 방법으로 OpenAI embedding 모델이 decoder-only Transformer라는, 공개되지 않았던 구조…"
tldr: "cache된 prompt는 더 빨리 처리된다. 이 **timing 차이**를 통계 검정으로 재서 실제 API 공급자 <strong>7곳(OpenAI 포함)</strong>에서 사용자 간 **전역 cache 공유**를 탐지했다. 같은 방법으로 OpenAI embedding 모델이 **decoder-only Transformer**라는, 공개되지 않았던 구조 정보까지 알아냈다."
code:
  repo: "chenchenygu/auditing-prompt-caching"
  license: Apache-2.0
  branch: main
  files:
    - { path: "audit.py", fn: "produce_cache_hit", line: 143, what: "피해자 클라이언트가 prompt를 보낸 직후, 공격자 클라이언트가 같은 prefix로 요청해 시간 측정" }
    - { path: "audit.py", fn: "produce_cache_miss", line: 180, what: "새 무작위 prompt로 요청 — 확실한 cache 미스 기준선" }
    - { path: "audit.py", fn: "collect_timing_data", line: 203, what: "적중/미스 시도를 **무작위 순서로 섞어** 시간 흐름에 따른 교란을 제거" }
    - { path: "audit.py", fn: "run_audit", line: 279, what: "감사 전체 실행 진입점" }
    - { path: "utils/stats_utils.py", fn: "compute_stats", line: 26, what: "중앙값·평균 비교와 scipy.stats.ks_2samp 검정" }
tags: [side-channel, kv-cache, privacy, audit]
---

{{< pass >}}

## 세 줄 요약
{{< tldr >}}
1. **문제**: LLM API들은 비용과 지연을 줄이려고 **prompt caching**(prefix의 KV cache 재사용)을 한다. cache가 사용자 사이에 공유되면 응답 속도로 남의 prompt를 추측할 수 있다. 공급자들은 cache 정책을 투명하게 공개하지 않는다.
2. **방법**: '적중을 유도한 요청'과 '확실한 미스 요청'의 첫 token 지연(TTFT) 분포를 모아 **가설 검정**을 한다. 피해자 역할과 공격자 역할의 클라이언트를 같은 사용자, 같은 조직, 다른 조직으로 바꿔 가며 공유 범위를 판정한다.
3. **결과**: 공급자 7곳에서 **사용자 간 전역 cache 공유**를 탐지했다. 또 OpenAI의 embedding 모델이 decoder-only Transformer라는 증거를 찾았다.
{{< /tldr >}}

## 왜 중요한가

prompt caching은 2024년부터 주요 API의 표준 기능이 됐습니다. 긴 system prompt와 문서를 매번 다시 계산하지 않아도 돼서 비용과 지연이 크게 줄어듭니다. 그런데 **cache는 고전적인 side channel**입니다. CPU cache timing 공격(Flush+Reload)처럼, "누군가 이 데이터를 최근에 썼는가"가 접근 속도로 드러납니다.

이 논문은 공격 자체보다 <strong>감사(audit)</strong>에 초점을 둡니다. 외부인이 black-box API만으로 공급자의 cache 정책을 통계적으로 검증할 수 있다는 것을 보였고, 실제로 문제를 찾아냈습니다.

## 노리는 모델 부위

{{< arch highlight="kv-cache,attention" caption="새는 것은 **KV cache**의 적중 여부다. prefix caching이 가능한 이유 자체가 **인과 attention**의 구조에 있다." >}}

## 위협 모델
{{< threat-model goal="다른 사용자가 최근 보낸 prompt(의 prefix)가 무엇인지 알아내기" knowledge="**black-box**: 일반 API 사용자. 응답 시간만 측정" capability="같은 모델에 수백 번 요청 가능. 후보 prefix를 추측할 수 있어야 함 (예: 공개된 템플릿, 흔한 문서 시작부)" target="kv-cache,attention" >}}

## 배경 — 왜 prefix만 cache할 수 있나

[KV cache](/foundations/kv-cache/)는 이미 처리한 token의 Key·Value tensor를 저장합니다. **causal mask** 때문에 위치 $i$의 표현은 $1..i$ token에만 의존합니다. 그래서 두 prompt가 앞부분을 공유하면 그 부분의 KV는 **완전히 같고**, 재사용할 수 있습니다.

{{< eq tex="\mathbf{k}_i^{(l)},\ \mathbf{v}_i^{(l)} = f^{(l)}(x_1, \dots, x_i) \quad\text{(인과 attention)} \qquad\text{vs.}\qquad f^{(l)}(x_1, \dots, x_n) \quad\text{(양방향)}" caption="decoder-only면 prefix의 KV가 뒷부분과 무관하다" >}}
x_1, \dots, x_i | 위치 i까지의 token. 인과 attention에서는 이것만 위치 i의 K, V를 결정
x_1, \dots, x_n | 양방향 encoder(BERT류)에서는 **모든 token**이 모든 위치의 표현에 영향 → 부분 prefix 재사용 불가
{{< /eq >}}

이 사실이 논문의 두 번째 발견으로 이어집니다. embedding 모델에서 **prefix만 일치해도 빨라진다**면, 그 모델은 양방향 encoder일 수 없습니다. OpenAI embedding 모델에서 정확히 이 현상이 관찰됐습니다.

## 핵심 아이디어 — 감사 절차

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

피해자와 공격자 클라이언트를 **같은 API 키 / 같은 조직의 다른 키 / 다른 조직**으로 바꿔 가며 반복하면, cache가 어느 범위까지 공유되는지(사용자별, 조직별, 전역) 판정할 수 있습니다.

{{< widget name="cache-timing" >}}

## 수식 해부 — 2표본 KS 검정

{{< eq tex="D = \sup_t \left| F_{\text{hit}}(t) - F_{\text{miss}}(t) \right|" caption="두 경험적 누적분포의 최대 차이" >}}
F_{\text{hit}}(t) | '적중 시도' TTFT 중 t 이하인 비율
F_{\text{miss}}(t) | '미스 시도' TTFT 중 t 이하인 비율
D | 0이면 두 분포가 같아 보이고, 1에 가까우면 완전히 분리됨
{{< /eq >}}

귀무가설은 "두 분포가 같다(cache가 공유되지 않는다)"입니다. 표본이 충분하면 작은 지연 차이도 유의하게 잡힙니다. 이 검정은 **분포의 모양을 가정하지 않아서**(비모수) 네트워크 지연처럼 꼬리가 긴 분포에 적합합니다.

## 코드로 이해하기

### 공식 구현 읽기

{{< codenote repo="chenchenygu/auditing-prompt-caching" path="audit.py" fn="produce_cache_hit" line="143" >}}
`generate_random_prompt`로 피해자 prompt를 새로 만들고 `send_victim_requests`로 **피해자 클라이언트**가 먼저 보냅니다(cache 데우기). 그다음 `generate_attacker_prompt(victim_prompt, config.prefix_fraction)`으로 prefix 일부를 공유하는 prompt를 만들어 **공격자 클라이언트**가 보내고 `time_api_request`로 시간을 잽니다. 피해자와 공격자를 다른 클라이언트(다른 키)로 둔 것이 감사의 핵심 설계입니다.
{{< /codenote >}}

{{< codenote repo="chenchenygu/auditing-prompt-caching" path="audit.py" fn="collect_timing_data" line="203" >}}
`sample_order = ["cache_hit"] * n + ["cache_miss"] * n` 후 `random.shuffle`. 적중 시도를 몰아서 하고 미스 시도를 나중에 하면, 그 사이 서버 부하가 바뀐 것이 'cache 효과'로 잘못 잡힐 수 있습니다. **무작위 순서**로 섞어 이 교란을 막습니다. 실험 설계에서 흔히 놓치는 부분입니다.
{{< /codenote >}}

{{< codenote repo="chenchenygu/auditing-prompt-caching" path="utils/stats_utils.py" fn="compute_stats" line="26" >}}
`client_time`(클라이언트가 잰 왕복 시간)과 `server_time`(API가 응답 헤더 등으로 알려 주는 처리 시간) 두 가지에 대해 중앙값, 평균, KS 검정을 계산합니다. 서버 시간이 있으면 네트워크 잡음을 줄일 수 있습니다.
{{< /codenote >}}

### 최소 재구현 — 어떤 HTTP API에도 쓸 수 있는 감사 루프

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

{{< callout type="warning" title="윤리적 사용" >}}
감사는 **자신이 통제하는 두 계정**으로만 하세요. 위 코드는 무작위 prompt만 씁니다. 실제 다른 사용자의 prompt를 추측하는 데 쓰는 것은 서비스 약관 위반이자 프라이버시 침해입니다. 논문 저자들도 실제 사용자 데이터를 겨냥하지 않았습니다.
{{< /callout >}}

{{< callout type="code" title="실습 포인트" >}}
- `alternative="greater"`: scipy의 단측 KS에서 'greater'는 첫 표본의 CDF가 둘째보다 **위에 있다**(= 첫 표본 값이 더 작다 = 더 빠르다)는 대립가설입니다. 방향을 헷갈리기 쉬우니 직접 가짜 데이터로 확인해 보세요.
- `prefix_frac`을 0.25, 0.5, 1.0으로 바꿔 보면 **부분 prefix 적중**이 가능한지 볼 수 있습니다. 이것이 decoder-only 판정에 쓰인 원리입니다.
{{< /callout >}}

## 결과

- 조사한 여러 API 공급자 중 **7곳에서 전역 cache 공유**(서로 다른 조직의 사용자 사이)를 탐지했습니다. OpenAI가 포함됩니다.
- 나머지 공급자들은 공유 범위가 더 좁거나 caching 자체가 탐지되지 않는 등 결과가 다양했습니다.
- OpenAI embedding 모델에서 부분 prefix 적중이 관찰돼 **decoder-only Transformer**라는 증거가 됐습니다. 이전에는 공개되지 않은 정보였습니다.

## 한계와 반론

- 탐지는 'cache가 공유된다'는 사실까지입니다. 실제 공격으로 남의 prompt를 복원하려면 **후보 prefix를 추측**해야 하고, 피해자가 최근에 보냈어야 하며, cache 수명이 짧습니다.
- 그래도 system prompt 템플릿, 공개 문서 기반 prompt처럼 **추측 가능한 prefix**는 현실적인 위험입니다.

## 방어 관점
{{< callout type="defense" >}}
- **cache 격리**: 최소 조직 단위, 가능하면 사용자 단위로 cache 키를 나눕니다. 비용 이득은 조금 줄지만 side channel이 사라집니다.
- **정책 투명성**: 공유 범위를 문서화해서 사용자가 민감한 prompt를 보낼지 판단할 수 있게 합니다.
- **timing 평탄화**는 caching의 이득을 없애므로 현실적이지 않습니다. 격리가 정답입니다.
- 일반 원칙: [MoE batch 간섭](/papers/moe-prompt-stealing/)처럼, 추론 최적화가 요청 사이에 상태를 공유하면 **멀티테넌트 side channel**이 됩니다.
{{< /callout >}}

## 내 질문
{{< callout type="question" >}}
- prefix cache는 보통 블록(예: 수십~수백 token) 단위로 관리된다. 블록 크기를 알아내면 **한 블록씩** prefix를 늘려 가며 복원하는 공격이 가능할까?
- [GQA, MLA](/foundations/attention/)처럼 KV cache 크기를 줄이는 구조는 cache 수명을 늘려 공격 창을 넓힐까?
- embedding 모델의 구조 정보는 [logit 탈취](/papers/stealing-production-lm/) 같은 다른 공격과 어떻게 결합될까?
{{< /callout >}}
