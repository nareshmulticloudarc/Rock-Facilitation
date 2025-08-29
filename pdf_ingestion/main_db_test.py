from pdf_agent import PDFAgent
from chunking import clean_text, chunk_text_by_tokens
from summary_agent import SummaryAgent
from query_generator import QueryGenerator
from research_agent import ResearchAgent
from verifier_agent import VerifierAgent
from output_formatter import FinalOutput
from db_manager import DBManager


def run_db_pipeline(pdf_path: str):
    # Step 1: Ingest PDF
    agent = PDFAgent(pdf_path)
    result = agent.extract_text()
    cleaned = clean_text(result["text"])

    # Step 2: Summarization
    chunks = chunk_text_by_tokens(cleaned, max_tokens=400, overlap=50)
    summarizer = SummaryAgent(model="gpt-4o-mini", word_limit=200)
    summary = summarizer.summarize(chunks[:5])

    # Step 3: Query Generation
    query_gen = QueryGenerator()
    queries = query_gen.generate_queries(summary.text, num_queries=5)

    # Step 4: Research
    researcher = ResearchAgent()
    research_results = researcher.batch_search(queries, max_results=2)

    # Step 5: Verification
    verifier = VerifierAgent()
    issues = verifier.verify_claims(queries, research_results)

    # Step 6: Output Formatting
    final = FinalOutput(
        file_name=result["file_name"],
        num_pages=result["num_pages"],
        summary=summary,
        research=research_results,
        issues=issues,
    )

    # Step 7: Save to DB
    db = DBManager("sqlite:///app.db")  # or use PostgreSQL URL
    record_id = db.save_output(final)
    print(f"\n✅ Output saved to DB with record ID: {record_id}")

    # Fetch back to verify
    all_records = db.fetch_all()
    print(f"\n📚 Total Records in DB: {len(all_records)}")
    for r in all_records:
        print(f"- {r.id}: {r.file_name} ({r.created_at})")


if __name__ == "__main__":
    run_db_pipeline("sample.pdf")
