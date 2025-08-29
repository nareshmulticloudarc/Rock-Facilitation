from pdf_agent import PDFAgent
from chunking import clean_text, chunk_text_by_tokens
from summary_agent import SummaryAgent
from query_generator import QueryGenerator
from research_agent import ResearchAgent


def run_pipeline(pdf_path: str):
    # Step 1: Ingest PDF
    agent = PDFAgent(pdf_path)
    result = agent.extract_text()
    cleaned = clean_text(result["text"])

    # Step 2: Chunk & Summarize
    chunks = chunk_text_by_tokens(cleaned, max_tokens=400, overlap=50)
    summarizer = SummaryAgent(model="gpt-4o-mini", word_limit=330)
    summary = summarizer.summarize(chunks[:5])

    print("\n📄 File:", result["file_name"])
    print("📑 Pages:", result["num_pages"])
    print("📝 Summary Preview:\n", summary.text[:400], "...\n")

    # Step 3: Generate queries from summary
    query_gen = QueryGenerator()
    queries = query_gen.generate_queries(summary.text, num_queries=8)

    print("\n🔎 Generated Queries:")
    for q in queries:
        print("-", q)

    # Step 4: Research using Serper
    researcher = ResearchAgent()
    results = researcher.batch_search(queries, max_results=2)

    print("\n📚 Research Results:")
    for q, cites in results.items():
        print(f"\nQuery: {q}")
        for c in cites:
            print(f"- {c.title} ({c.url})")
            print(f"  {c.snippet[:200]}...\n")


if __name__ == "__main__":
    run_pipeline("sample.pdf")
