from pdf_agent import PDFAgent

if __name__ =="__main__":
    pdf_path="sample.pdf"  #replace with test file
    agent = PDFAgent(pdf_path)
    result = agent.extract_text()

    print("File: ", result["file_name"])
    print("Pages: ", result["num_pages"])
    print("Word count: ", result["word_count"])
    print("\n Preview:\n", result["text"][:500], "...")