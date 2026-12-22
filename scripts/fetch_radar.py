#!/usr/bin/env python3
"""arXiv에서 최신 AI/LLM 보안 논문을 모아 data/radar.json 으로 저장한다.

- 표준 라이브러리만 사용 (GitHub Actions에서 의존성 설치 불필요)
- 공격 유형(cats)과 노리는 모델 부위(targets)를 키워드 규칙으로 자동 태깅
- 실패하면 기존 radar.json 을 건드리지 않고 0이 아닌 코드로 종료 (빌드는 계속됨)

사용: python scripts/fetch_radar.py [--max 120]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

# Windows 콘솔(cp949)에서도 ✓ 같은 문자를 출력할 수 있게 한다
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "radar.json"
API = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
UA = "arxiv-feed-script/1.0"

SECURITY_TERMS = [
    "jailbreak", "prompt injection", "backdoor", "data poisoning", "poisoning attack",
    "adversarial attack", "adversarial suffix", "membership inference", "model extraction",
    "model stealing", "red teaming", "red-teaming", "side-channel", "side channel",
    "watermark", "guardrail", "safety alignment", "training data extraction", "privacy leakage",
    "LLM security", "unlearning",
]
LLM_TERMS = ["LLM", "large language model", "language model", "transformer", "mixture of experts", "LLM agent"]
CATEGORIES = ["cs.CR", "cs.LG", "cs.CL", "cs.AI"]

# 공격/연구 유형 (radar 페이지 범례와 일치)
CAT_KO = {
    "jailbreak": "jailbreak",
    "injection": "prompt injection",
    "poisoning": "poisoning · backdoor",
    "extraction": "모델 탈취",
    "privacy": "프라이버시 유출",
    "sidechannel": "side channel",
    "adversarial": "적대적 예제",
    "agent": "agent 보안",
    "watermark": "watermark",
    "defense": "방어 · alignment",
}
CAT_RULES = {
    "jailbreak": r"jailbreak|refusal|harmful (request|prompt)|safety bypass|red[- ]team",
    "injection": r"prompt injection|indirect injection|instruction hijack|injected instruction",
    "poisoning": r"poison|backdoor|trojan|sleeper agent",
    "extraction": r"model (extraction|stealing|theft)|steal(ing)? (the )?model|logit|distillation attack",
    "privacy": r"membership inference|privacy|leak|data extraction|memoriz|pii|unlearning",
    "sidechannel": r"side[- ]channel|timing attack|cache attack|rowhammer|bit[- ]flip|fault injection",
    "adversarial": r"adversarial (example|perturbation|suffix|attack)|perturbation|robustness",
    "agent": r"\bagent|tool[- ]use|tool call|computer[- ]use|multi-agent|mcp\b",
    "watermark": r"watermark|provenance|fingerprint",
    "defense": r"defen[cs]e|guardrail|detect(ion|or)|mitigat|alignment|safety training|certif",
}
# 노리는 모델 부위 (data/components.yaml id)
TARGET_RULES = {
    "training-data": r"poison|training data|pre-?training data|memoriz|membership inference|data extraction|backdoor",
    "pretraining": r"pre-?training objective|next[- ]token prediction|multi-token prediction",
    "alignment": r"alignment|rlhf|dpo|fine-?tun|safety training|refusal|preference",
    "weights": r"model weights|open[- ]weight|weight (tampering|perturbation|modification)|quantiz|bit[- ]flip|\blora\b|model merging",
    "context": r"long[- ]context|context window|many[- ]shot|in-context|multi-turn|system prompt",
    "tokenizer": r"tokeni[sz]",
    "embedding": r"embedding|vector space|inversion",
    "attention": r"attention",
    "kv-cache": r"kv[- ]cache|key-value cache|prompt cach|prefix cach",
    "ffn": r"\bmlp\b|feed-?forward|neuron",
    "moe-router": r"mixture[- ]of[- ]experts|\bmoe\b|expert routing|token routing|\brouter\b",
    "residual": r"residual stream|activation steering|representation engineering|steering vector|linear prob|hidden state|activation patching",
    "logits": r"logit|logprob|output probabilit|softmax",
    "decoding": r"decoding strateg|speculative decoding|\bsampling\b|streaming|token length|list decoding",
    "rag": r"retrieval[- ]augmented|\brag\b|retriever|knowledge base|vector database",
    "agent": r"\bagent|tool|browser|computer[- ]use|\bmcp\b|web navigation",
    "gpu": r"\bgpu\b|hardware|side[- ]channel|rowhammer|serving system|inference server|accelerator",
}


def build_query() -> str:
    def q(t: str) -> str:
        return f'abs:"{t}"' if " " in t or "-" in t else f"abs:{t}"
    cats = " OR ".join(f"cat:{c}" for c in CATEGORIES)
    sec = " OR ".join(q(t) for t in SECURITY_TERMS)
    llm = " OR ".join(q(t) for t in LLM_TERMS)
    return f"({cats}) AND ({sec}) AND ({llm})"


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read()
    except Exception as e:  # 일부 Windows 환경의 인증서 문제 등 → curl로 재시도
        curl = shutil.which("curl")
        if not curl:
            raise
        print(f"[radar] urllib 실패({e.__class__.__name__}), curl로 재시도", file=sys.stderr)
        return subprocess.run([curl, "-sSL", "-A", UA, url], check=True, capture_output=True, timeout=90).stdout


def tag(text: str, rules: dict[str, str]) -> list[str]:
    low = text.lower()
    return [k for k, pat in rules.items() if re.search(pat, low)]


def parse(xml: bytes) -> list[dict]:
    root = ET.fromstring(xml)
    out = []
    for e in root.findall("a:entry", NS):
        raw_id = e.findtext("a:id", default="", namespaces=NS).rsplit("/", 1)[-1]
        aid = re.sub(r"v\d+$", "", raw_id)
        title = " ".join(e.findtext("a:title", default="", namespaces=NS).split())
        summary = " ".join(e.findtext("a:summary", default="", namespaces=NS).split())
        text = f"{title} {summary}"
        cats = tag(text, CAT_RULES) or ["adversarial"]
        # 방어 논문이 공격 키워드를 언급만 하는 경우가 많아, defense는 뒤로 보낸다
        cats = sorted(cats, key=lambda c: c == "defense")
        prim = e.find("arxiv:primary_category", NS)
        out.append({
            "id": aid,
            "title": title,
            "authors": [a.findtext("a:name", default="", namespaces=NS) for a in e.findall("a:author", NS)],
            "published": e.findtext("a:published", default="", namespaces=NS),
            "updated": e.findtext("a:updated", default="", namespaces=NS),
            "summary": summary[:1200] + ("…" if len(summary) > 1200 else ""),
            "primary": prim.get("term") if prim is not None else "",
            "cats": cats[:3],
            "targets": tag(text, TARGET_RULES)[:4],
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=120)
    args = ap.parse_args()

    params = {
        "search_query": build_query(),
        "sortBy": "submittedDate",
        "sortOrder": "descending",
        "start": 0,
        "max_results": args.max,
    }
    url = f"{API}?{urllib.parse.urlencode(params)}"
    try:
        papers = parse(fetch(url))
    except Exception as e:
        print(f"[radar] 수집 실패: {e} — 기존 radar.json 유지", file=sys.stderr)
        return 1
    if not papers:
        print("[radar] 결과 0건 — 기존 radar.json 유지", file=sys.stderr)
        return 1

    seen, uniq = set(), []
    for p in papers:
        if p["id"] not in seen:
            seen.add(p["id"])
            uniq.append(p)
    uniq.sort(key=lambda p: p["published"], reverse=True)

    data = {
        "updated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "arXiv API",
        "query": params["search_query"],
        "categories": CAT_KO,
        "papers": uniq,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[radar] {len(uniq)}편 저장 → {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
