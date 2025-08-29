from pdf_agent import PDFAgent
from chunking import clean_text, chunk_text_by_tokens
from summary_agent import SummaryAgent

def run_summary_test(pdf_path: str):
    # Step 1: Ingest PDF
    agent = PDFAgent(pdf_path)
    result = agent.extract_text()

    # Step 2: Clean text
    cleaned = clean_text(result["text"])

    # Step 3: Token-based chunking (better for LLM)
    chunks = chunk_text_by_tokens(cleaned, max_tokens=400, overlap=50)

    # Step 4: Summarization
    summarizer = SummaryAgent(model="gpt-4o-mini", word_limit=500)
    summary = summarizer.summarize(chunks[:5])  # limit to first 5 chunks for demo

    print("\n📄 File:", result["file_name"])
    print("📑 Pages:", result["num_pages"])
    print("🔠 Raw words:", result["word_count"])
    print("📝 Summary (", summary.word_count, "words ):\n")
    print(summary.text)


if __name__ == "__main__":
    run_summary_test("sample.pdf")
