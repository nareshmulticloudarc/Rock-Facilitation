from langchain.document_loaders import PyPDFLoader
from pathlib import Path

class PDFAgent:
    """PDF Agent to extract the text and metadata from PDF files."""

    def __init__(self, file_path:str):
        self.file_path = Path(file_path)
    
    def extract_text(self):
        """Extract text using LangChain's pyPDFLoader."""
        loader = PyPDFLoader(str(self.file_path))
        docs = loader.load()

        text_content="\n".join([d.page_content for d in docs])
        num_pages = len(docs)

        return{
            "file_name": self.file_path.name,
            "num_pages": num_pages,
            "text": text_content,
            "word_count": len(text_content.split()),
        }