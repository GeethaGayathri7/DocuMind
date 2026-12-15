
import re


def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    return text.strip()



def split_text(text, chunk_size=500, overlap=50):
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid chunk size or overlap")

    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))

        if end >= len(words):
            break

        start = end - overlap

    return chunks


def create_chunks(text, chunk_size=500, overlap=50):
    cleaned_text = clean_text(text)
    return split_text(cleaned_text, chunk_size, overlap)
