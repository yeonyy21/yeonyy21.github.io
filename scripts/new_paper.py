#!/usr/bin/env python3
"""arXiv id 하나로 논문 해부 노트 뼈대를 만든다.

    python scripts/new_paper.py 2307.15043
    python scripts/new_paper.py 2307.15043 --slug gcg --repo llm-attacks/llm-attacks

제목·저자·연도·초록을 arXiv API에서 가져와 content/papers/<slug>/index.md 를 만든다.
초록은 노트 맨 아래 '원문 초록' 접기 안에 넣어 두니, 읽으면서 위 섹션을 채우면 된다.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

# Windows 콘솔(cp949)에서도 ✓ 같은 문자를 출력할 수 있게 한다
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
UA = "arxiv-note-script/1.0"


def fetch(url: str) -> bytes:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60) as r:
            return r.read()
    except Exception:
        curl = shutil.which("curl")
        if not curl:
            raise
        return subprocess.run([curl, "-sSL", "-A", UA, url], check=True, capture_output=True, timeout=90).stdout


def slugify(title: str) -> str:
    words = re.findall(r"[a-z0-9]+", title.lower())
    stop = {"a", "an", "the", "of", "on", "for", "in", "to", "and", "with", "via", "from", "is", "are"}
    keep = [w for w in words if w not in stop][:6]
    return "-".join(keep) or "paper"


def yq(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("arxiv_id")
    ap.add_argument("--slug")
    ap.add_argument("--repo", default="", help="공식 코드 저장소 owner/name")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    aid = re.sub(r"v\d+$", "", a.arxiv_id.strip().split("/")[-1])
    xml = fetch(f"https://export.arxiv.org/api/query?id_list={aid}")
    e = ET.fromstring(xml).find("a:entry", NS)
    if e is None or e.find("a:title", NS) is None:
        print(f"arXiv에서 {aid}를 찾지 못했습니다.", file=sys.stderr)
        return 1
    title = " ".join(e.findtext("a:title", namespaces=NS).split())
    authors = [x.findtext("a:name", namespaces=NS) for x in e.findall("a:author", NS)]
    published = e.findtext("a:published", namespaces=NS)[:10]
    summary = " ".join(e.findtext("a:summary", namespaces=NS).split())
    comment = (e.findtext("arxiv:comment", default="", namespaces=NS) or "").strip()

    slug = a.slug or slugify(title)
    out = ROOT / "content" / "papers" / slug / "index.md"
    if out.exists() and not a.force:
        print(f"이미 있습니다: {out.relative_to(ROOT)} (--force 로 덮어쓰기)", file=sys.stderr)
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    auth = ", ".join(authors[:6]) + (f" 외 {len(authors) - 6}명" if len(authors) > 6 else "")
    now = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

    body = f"""---
title: {yq(title)}
title_ko: ""
date: {now}
draft: true
arxiv: "{aid}"
authors: {yq(auth)}
venue: {yq(comment[:60]) if comment else '""'}
year: {published[:4]}
status: reading
difficulty: 3
targets: []
attack_type: ""
access: black
cia: []
owasp: ""
concepts: []
description: ""
tldr: ""
code:
  repo: "{a.repo}"
  license: ""
  branch: main
  reimpl: false
  files: []
tags: []
---

{{{{< pass >}}}}

## 세 줄 요약
{{{{< tldr >}}}}
1. **문제**:
2. **방법**:
3. **결과**:
{{{{< /tldr >}}}}

## 왜 중요한가

## 위협 모델
{{{{< threat-model goal="" knowledge="" capability="" target="" >}}}}

## 핵심 아이디어

## 방법 — 단계별

## 수식 해부

## 코드로 이해하기
### 공식 구현 읽기
### 최소 재구현

## 결과

## 한계와 반론

## 방어 관점
{{{{< callout type="defense" >}}}}
{{{{< /callout >}}}}

## 내 질문
{{{{< callout type="question" >}}}}
{{{{< /callout >}}}}

<details><summary>원문 초록 (arXiv, {published})</summary>

{summary}

</details>
"""
    out.write_text(body, encoding="utf-8")
    print(f"✓ {out.relative_to(ROOT)} 생성 — draft: true 상태입니다. 다 쓰면 false로 바꾸세요.")
    print(f"  미리보기: hugo server -D  →  /papers/{slug}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
