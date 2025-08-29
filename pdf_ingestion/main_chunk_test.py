# main_chunk_test.py
from pdf_agent import PDFAgent   # assumes pdf_agent.PDFAgent exists in same folder
from chunking import clean_text, chunk_text_by_tokens
#,chunk_text
#import json

def run_token_chunk_test(pdf_path: str):
    agent = PDFAgent(pdf_path)
    result = agent.extract_text()

    raw_text = result["text"]
    print("📄 File:", result["file_name"])
    print("📑 Pages:", result["num_pages"])
    print("🔠 Raw words:", result["word_count"])

    cleaned = clean_text(raw_text)
    chunks = chunk_text_by_tokens(cleaned, max_tokens=400, overlap=50)

    print("\n📊 Chunking Summary:")
    print("Total chunks:", len(chunks))
    for c in chunks[:3]:  # preview first 3
        print(f"\n{c.id} | tokens={c.token_count}")
        print(c.text[:300], "...\n")

if __name__ == "__main__":
    run_token_chunk_test("sample.pdf")


# def run_test(pdf_path: str, chunk_size: int = 1200, chunk_overlap: int = 120):
#     agent = PDFAgent(pdf_path)
#     result = agent.extract_text()
#     raw = result["text"]
#     print("FILE:", result["file_name"], "| PAGES:", result["num_pages"], "| RAW_WORDS:", result["word_count"])

#     cleaned = clean_text(raw, remove_page_headers=True)
#     print("CLEANED_WORDS:", len(cleaned.split()))

#     chunks = chunk_text(cleaned, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
#     print("NUM_CHUNKS:", len(chunks))
#     print("--- SAMPLE CHUNKS ---")
#     for c in chunks[:3]:
#         print(f"{c.id} (len={len(c.text)}):")
#         print(c.text[:400])
#         print("----\n")

#     # Save a small JSON preview
#     preview = {
#         "meta": {"file_name": result["file_name"], "num_pages": result["num_pages"]},
#         "num_chunks": len(chunks),
#         "sample_chunk_texts": [c.text[:500] for c in chunks[:3]]
#     }
#     with open("chunk_preview.json", "w", encoding="utf-8") as f:
#         json.dump(preview, f, indent=2, ensure_ascii=False)
#     print("Wrote chunk_preview.json")

# if __name__ == "__main__":
#     # replace with your test PDF
#     run_test("sample.pdf", chunk_size=1200, chunk_overlap=120)
