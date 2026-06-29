from PyPDF2 import PdfReader


def extract_text_from_pdf(pdf_file) -> str:
    """Extract text from a PDF given a file path or a file-like object."""
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text
