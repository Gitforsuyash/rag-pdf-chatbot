from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def split_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_text(text)


def create_vector_store(text: str) -> FAISS:
    """Chunk the text and build an in-memory FAISS vector store (no API key needed)."""
    chunks = split_text(text)
    embeddings = HuggingFaceEmbeddings(model_name=_EMBEDDING_MODEL)
    return FAISS.from_texts(chunks, embeddings)
