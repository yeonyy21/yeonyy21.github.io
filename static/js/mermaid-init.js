// mermaid 다이어그램이 있는 페이지에서만 불러온다 (render-codeblock-mermaid.html). module이라 여러 번 적어도 한 번만 실행된다.
import mermaid from "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs";
const dark = document.documentElement.dataset.theme !== "light";
mermaid.initialize({
  startOnLoad: true, securityLevel: "strict", fontFamily: "Pretendard Variable, sans-serif",
  theme: "base",
  themeVariables: dark ? {
    background: "#0c1220", primaryColor: "#0f1b2e", primaryTextColor: "#e8eef9", primaryBorderColor: "#22d3ee",
    lineColor: "#64748b", secondaryColor: "#1a1030", tertiaryColor: "#0c1220", noteBkgColor: "#1f1530", noteTextColor: "#e8eef9",
    clusterBkg: "#0a1424", clusterBorder: "#1e3a5f", edgeLabelBackground: "#0c1220", fontSize: "14px"
  } : {
    primaryColor: "#ecfeff", primaryTextColor: "#0b1220", primaryBorderColor: "#0891b2", lineColor: "#64748b",
    secondaryColor: "#f5f3ff", tertiaryColor: "#ffffff", fontSize: "14px"
  }
});
