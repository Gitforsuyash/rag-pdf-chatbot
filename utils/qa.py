from langchain_openai import ChatOpenAI

_PROMPT_TEMPLATE = """Answer the question using only the context below. \
If the answer isn't contained in the context, say you don't know.

Context:
{context}

Question: {question}
Answer:"""


def answer_question(vector_db, question: str, api_key: str, k: int = 3):
    """Retrieve relevant chunks and ask the LLM to answer using them as context."""
    docs = vector_db.similarity_search(question, k=k)
    context = "\n\n".join(doc.page_content for doc in docs)
    prompt = _PROMPT_TEMPLATE.format(context=context, question=question)

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=api_key)
    response = llm.invoke(prompt)
    return response.content, docs
