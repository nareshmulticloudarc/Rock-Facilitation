from __future__ import annotations
import os, requests
from typing import List, Dict
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv(override=True)

@dataclass
class ResearchResult:
    query: str
    url: str
    title: str
    snippet: str
class ResearchAgent:
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv("SERPER_API_KEY")
        if not self.api_key:
            raise ValueError("SERPER_API_KEY is missing in environment variables")
    
    def search(self, query: str, max_results: int = 3) -> List[ResearchResult]:
        """Search using Serper API for a single query."""
        url = "https://google.serper.dev/search"
        headers = {
            "X-API-KEY": self.api_key,
            "Content-Type": "application/json",
        }
        payload = {"q": query}
        resp = requests.post(url, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()

        results = []
        for r in data.get("organic", [])[:max_results]:
            results.append(
                ResearchResult(
                    query=query,
                    url=r.get("link", ""),
                    title=r.get("title", ""),
                    snippet=r.get("snippet", ""),
                )
            )
        return results

    def batch_search(self, queries: List[str], max_results: int = 3) -> Dict[str, List[ResearchResult]]:
        """Run search for multiple queries."""
        results = {}
        for q in queries:
            try:
                results[q] = self.search(q, max_results=max_results)
            except Exception as e:
                print(f"⚠️ Search failed for {q}: {e}")
                results[q] = []
        return results
    
