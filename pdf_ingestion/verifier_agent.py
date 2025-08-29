from __future__ import annotations
from typing import List, Dict
from dataclasses import dataclass
import os
from openai import OpenAI
from research_agent import ResearchResult
from dotenv import load_dotenv

load_dotenv(override=True)

@dataclass
class VerificationIssue:
    severity: str   # "info", "warning", "error"
    message: str
    related_claim: str
    supporting_citations: List[str]


class VerifierAgent:
    def __init__(self, model: str = "gpt-4o-mini"):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is missing in environment variables")
        self.client = OpenAI(api_key=api_key)
        self.model = model
    
    def verify_claims(
        self, claims: List[str], research: Dict[str, List[ResearchResult]]
    ) -> List[VerificationIssue]:
        """Cross-check claims against research results using LLM."""
        issues: List[VerificationIssue] = []

        for claim in claims:
            cites = research.get(claim, [])
            cite_text = "\n".join([f"- {c.title} ({c.url}): {c.snippet}" for c in cites[:3]])

            prompt = f"""
You are a fact-checking agent.
Verify the following claim using the given citations.

Claim:
{claim}

Citations:
{cite_text if cite_text else "No citations found"}

Instructions:
- Classify if the claim is supported, uncertain, or contradicted by the citations.
- Output severity as:
  - info → supported
  - warning → uncertain or partially supported
  - error → contradicted or no supporting evidence
- Provide a short explanation.
"""

            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a strict verifier agent."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=500,
            )

            verdict = response.choices[0].message.content.strip()

            # simple parse: look for severity keywords
            sev = "info"
            if "error" in verdict.lower():
                sev = "error"
            elif "warning" in verdict.lower() or "uncertain" in verdict.lower():
                sev = "warning"

            issues.append(
                VerificationIssue(
                    severity=sev,
                    message=verdict,
                    related_claim=claim,
                    supporting_citations=[c.url for c in cites],
                )
            )

        return issues