"""Verify that the environment is ready to run the app."""
import importlib.util
import os
import sys

from dotenv import load_dotenv

REQUIRED_PACKAGES = [
    "streamlit",
    "PyPDF2",
    "langchain",
    "langchain_community",
    "langchain_openai",
    "langchain_huggingface",
    "langchain_text_splitters",
    "faiss",
    "sentence_transformers",
]


def main() -> int:
    load_dotenv()
    ok = True

    for package in REQUIRED_PACKAGES:
        if importlib.util.find_spec(package) is None:
            print(f"❌ Missing package: {package}")
            ok = False
        else:
            print(f"✅ Found package: {package}")

    if os.environ.get("OPENAI_API_KEY"):
        print("✅ OPENAI_API_KEY is set")
    else:
        print("⚠️  OPENAI_API_KEY is not set (you can also enter it in the app sidebar)")

    if ok:
        print("\nEnvironment looks good. Run: streamlit run app.py")
    else:
        print("\nRun: pip install -r requirements.txt")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
