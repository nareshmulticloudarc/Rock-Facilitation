from __future__ import annotations
from typing import List
import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv(override=True)


class QueryGenerator:
    def __init__(self, model: str = "gpt-4o-mini"):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is missing in environment variables")
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def generate_queries(self, summary_text: str, num_queries: int = 8) -> List[str]:
        """Generate search queries from a summary or text input."""
        prompt = f"""
You are an expert Knowledge Management Specialist.

Based on the following summary text, generate {num_queries} concise web search queries.
The queries should help fact-check and enrich the summary with:
- replicable content
- lessons learned
- best practices
- technological innovation
- tacit knowledge capture
- training & enablement
- ROI and business impact

Summary Text:
{summary_text}
"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a helpful query generation assistant."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.4,
            max_tokens=500,
        )

        queries_text = response.choices[0].message.content.strip()
        queries = [
            q.lstrip("-•*1234567890. ").strip()
            for q in queries_text.splitlines()
            if q.strip()
        ]
        return queries[:num_queries]
