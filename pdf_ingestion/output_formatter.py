from __future__ import annotations
from typing import List
from dataclasses import dataclass, asdict
from summary_agent import Summary
from verifier_agent import VerificationIssue
from research_agent import ResearchResult
import json
import html


@dataclass
class FinalOutput:
    file_name: str
    num_pages: int
    summary: Summary
    research: dict  # query -> List[ResearchResult]
    issues: List[VerificationIssue]

    def to_json(self) -> str:
        """Return JSON string"""
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)

    def to_markdown(self) -> str:
        """Return Markdown formatted report"""
        lines = []
        lines.append(f"# Report for {self.file_name}")
        lines.append("")
        lines.append(f"**Pages:** {self.num_pages}")
        lines.append(f"**Summary Word Count:** {self.summary.word_count}")
        lines.append("")
        lines.append("## Summary")
        lines.append(self.summary.text)
        lines.append("")
        lines.append("## Research Results")
        for query, cites in self.research.items():
            lines.append(f"- **Query:** {query}")
            for c in cites:
                lines.append(f"  - [{c.title}]({c.url}) — {c.snippet[:150]}...")
        lines.append("")
        lines.append("## Verification Issues")
        if not self.issues:
            lines.append("- No issues detected")
        else:
            for i in self.issues:
                lines.append(f"- **{i.severity.upper()}** | Claim: {i.related_claim}")
                lines.append(f"  Message: {i.message}")
                if i.supporting_citations:
                    for url in i.supporting_citations:
                        lines.append(f"    - {url}")
        return "\n".join(lines)

    def to_html(self) -> str:
        """Return simple HTML formatted report"""
        md = self.to_markdown()
        esc = html.escape(md).replace("\n", "<br>")
        return f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Report - {html.escape(self.file_name)}</title>
<style>
body {{ font-family: Arial, sans-serif; line-height: 1.5; margin: 2em; }}
h1,h2 {{ color: #2C3E50; }}
</style>
</head>
<body>
{esc}
</body>
</html>"""
