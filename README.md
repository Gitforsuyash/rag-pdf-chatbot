
# 🧠 RAG Chatbot for PDFs

Upload a PDF → Ask any question → Get AI-powered answers based on the document.

## Features
- Upload PDFs (limit: 200MB)
- Chunks and embeds the document locally with HuggingFace sentence-transformers
- Retrieves relevant chunks with FAISS and answers questions using OpenAI's LLM

## Setup
1. Clone repo
2. Install dependencies:
```bash
pip install -r requirements.txt
```
3. Set your OpenAI API key, either by copying `.env.example` to `.env` and filling it in,
   or by entering it in the app's sidebar at runtime:
```bash
cp .env.example .env
```
4. (Optional) Verify your environment is set up correctly:
```bash
python check_env.py
```
5. Run the app:
```bash
streamlit run app.py
```
