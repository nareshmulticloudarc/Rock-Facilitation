from pdf_agent import PDFAgent
from chunking import clean_text, chunk_text_by_tokens
from summary_agent import SummaryAgent
from query_generator import QueryGenerator
from research_agent import ResearchAgent
from verifier_agent import VerifierAgent

def run_verifier_pipeline(pdf_path: str):
    # Step 1: Ingest PDF
    agent = PDFAgent(pdf_path)
    result = agent.extract_text()
    cleaned = clean_text(result["text"])

    # Step 2: Chunk & Summarize
    chunks = chunk_text_by_tokens(cleaned, max_tokens=400, overlap=50)
    summarizer = SummaryAgent(model="gpt-4o-mini", word_limit=200)
    summary = summarizer.summarize(chunks[:5])

    # Step 3: Generate Queries
    query_gen = QueryGenerator()
    queries = query_gen.generate_queries(summary.text, num_queries=5)

    # Step 4: Research
    researcher = ResearchAgent()
    research_results = researcher.batch_search(queries, max_results=2)

    # Step 5: Verify
    verifier = VerifierAgent()
    issues = verifier.verify_claims(queries, research_results)

    print("\n📄 File:", result["file_name"])
    print("📑 Pages:", result["num_pages"])
    print("📝 Summary Preview:\n", summary.text[:300], "...\n")

    print("\n🔎 Generated Queries:")
    for q in queries:
        print("-", q)

    print("\n📚 Verification Issues:")
    for i in issues:
        print(f"[{i.severity.upper()}] Claim: {i.related_claim}")
        print(f"Message: {i.message}")
        print(f"Citations: {i.supporting_citations}\n")


if __name__ == "__main__":
    run_verifier_pipeline("sample.pdf")