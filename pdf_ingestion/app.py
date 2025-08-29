
import streamlit as st
import tempfile
from pdf_agent import PDFAgent
from chunking import clean_text, chunk_text_by_tokens
from summary_agent import SummaryAgent
from query_generator import QueryGenerator
from research_agent import ResearchAgent
from verifier_agent import VerifierAgent
from output_formatter import FinalOutput
from db_manager import DBManager


def run_db_pipeline_streamlit(pdf_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(pdf_file.read())
        tmp_path = tmp.name

    # Step 1: Ingest PDF
    agent = PDFAgent(tmp_path)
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
    db = DBManager("sqlite:///app.db")
    record_id = db.save_output(final)

    return {
        "summary": summary.text,
        "issues": issues,
        "research": research_results,
        "record_id": record_id
    }

# Streamlit UI
st.set_page_config(page_title="LFE PDF Analyzer", layout="centered")
st.title("📄 LFE PDF Analyzer")

uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

if uploaded_file:
    st.success("PDF uploaded successfully!")

    if st.button("Run Analysis"):
        with st.spinner("Running pipeline..."):
            result = run_db_pipeline_streamlit(uploaded_file)

        st.subheader("📋 Summary")
        st.write(result["summary"])

        st.subheader("🔍 Verification Issues")
        st.write(result["issues"] or "No issues found.")

        st.subheader("🌐 Research Results")
        for i, res in enumerate(result["research"], 1):
            st.markdown(f"**{i}.** {res}")

        st.success(f"✅ Output saved to DB with record ID: {result['record_id']}")
