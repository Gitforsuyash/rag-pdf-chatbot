import os

import streamlit as st
from dotenv import load_dotenv

from utils.pdf_loader import extract_text_from_pdf
from utils.vector_store import create_vector_store
from utils.qa import answer_question

load_dotenv()

st.set_page_config(page_title="📄 RAG Chatbot for PDFs")
st.title("📄 RAG Chatbot for PDFs")

api_key = os.environ.get("OPENAI_API_KEY") or st.sidebar.text_input(
    "OpenAI API key", type="password", help="Required to generate answers."
)

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file:
    text = extract_text_from_pdf(uploaded_file)

    if not text.strip():
        st.error("Couldn't extract any text from this PDF. It may be scanned/image-only.")
        st.stop()

    st.success(f"✅ PDF uploaded successfully. Extracted {len(text)} characters.")

    if (
        "vector_db" not in st.session_state
        or st.session_state.get("file_name") != uploaded_file.name
    ):
        with st.spinner("Building vector store..."):
            st.session_state.vector_db = create_vector_store(text)
            st.session_state.file_name = uploaded_file.name
        st.success("✅ Vector store created using FAISS.")

    st.header("💬 Ask questions about your PDF")
    user_question = st.text_input("Enter your question")

    if user_question:
        if not api_key:
            st.warning("Enter your OpenAI API key in the sidebar to get an answer.")
        else:
            with st.spinner("Thinking..."):
                try:
                    answer, docs = answer_question(
                        st.session_state.vector_db, user_question, api_key
                    )
                except Exception as exc:
                    st.error(f"Failed to generate an answer: {exc}")
                else:
                    st.subheader("🧠 Answer")
                    st.write(answer)

                    with st.expander("🔍 Source chunks used"):
                        for i, doc in enumerate(docs):
                            st.markdown(f"**Match {i + 1}:**")
                            st.write(doc.page_content)
