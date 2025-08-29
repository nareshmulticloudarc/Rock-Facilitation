from research_agent import ResearchAgent

def run_research_test():
    agent = ResearchAgent()

    queries = [
        "AI in knowledge management 2025",
        "CrewAI vs Autogen for agent orchestration",
        "Supabase PostgreSQL features"
    ]

    results = agent.batch_search(queries, max_results=2)

    for q, cites in results.items():
        print(f"\n🔎 Query: {q}")
        for c in cites:
            print(f"- {c.title} ({c.url})")
            print(f"  Snippet: {c.snippet[:200]}...\n")

if __name__ == "__main__":
    run_research_test()
