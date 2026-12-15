
from io import BytesIO
from pathlib import Path
from pypdf import PdfReader
from docx import Document


def load_pdf(file_bytes):
    reader = PdfReader(BytesIO(file_bytes))
    records = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            records.append({
                "text": text,
                "page": page_number
            })

    return records


def load_docx(file_bytes):
    document = Document(BytesIO(file_bytes))

    text = "\n".join(
        paragraph.text
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    )

    return [{"text": text, "page": 1}] if text else []


def load_txt(file_bytes):
    text = file_bytes.decode("utf-8")

    return [{"text": text, "page": 1}] if text.strip() else []


def load_document(file_name, file_bytes):
    extension = Path(file_name).suffix.lower()

    if extension == ".pdf":
        return load_pdf(file_bytes)

    if extension == ".docx":
        return load_docx(file_bytes)

    if extension == ".txt":
        return load_txt(file_bytes)

    raise ValueError("Unsupported file format")
