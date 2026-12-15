
import time

from google import genai
from google.genai import types

from .chunking import create_chunks
from .loaders import load_document
from .prompts import build_prompt


class RAGPipeline:

    def __init__(self, vector_store, settings):
        self.vector_store = vector_store
        self.settings = settings

        self.client = (
            genai.Client(api_key=settings.gemini_api_key)
            if settings.gemini_api_key else None
        )

    def ingest(self, file_name, file_bytes):
        records = load_document(file_name, file_bytes)

        all_chunks = []

        for record in records:
            text_chunks = create_chunks(
                record["text"],
                self.settings.chunk_size,
                self.settings.chunk_overlap
            )

            for chunk_index, chunk in enumerate(text_chunks):
                all_chunks.append({
                    "text": chunk,
                    "metadata": {
                        "source": file_name,
                        "page": record["page"],
                        "chunk_index": chunk_index
                    }
                })

        return self.vector_store.add_chunks(all_chunks)

    def retrieve(self, question, top_k=None):
        return self.vector_store.search(
            question,
            top_k or self.settings.top_k
        )

    def generate_summary(self, prompt):
        for attempt in range(3):
            try:
                response = self.client.models.generate_content(
                    model=self.settings.gemini_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.2
                    )
                )

                if response.text:
                    return response.text

                raise ValueError(
                    "Gemini returned an empty response."
                )

            except Exception as exc:
                error = str(exc)

                temporary_error = (
                    "503" in error
                    or "UNAVAILABLE" in error
                )

                if not temporary_error or attempt == 2:
                    raise

                time.sleep(5 * (attempt + 1))

        raise RuntimeError("Summary generation failed.")

    def summarize_document(self, source_name):
        if not self.client:
            raise ValueError(
                "Gemini API key is missing. Configure GEMINI_API_KEY in .env."
            )

        chunks = self.vector_store.get_document_chunks(
            source_name
        )

        if not chunks:
            raise ValueError(
                "No indexed content found for this document."
            )

        chunks = sorted(
            chunks,
            key=lambda item: (
                item["metadata"].get("page", 0),
                item["metadata"].get("chunk_index", 0)
            )
        )

        batch_size = 8
        partial_summaries = []

        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]

            context = "\n\n".join(
                item["text"] for item in batch
            )

            prompt = f"""
You are DocuMind, an expert document summarization assistant.

Summarize the following section of a document.

Instructions:
- Identify all important topics and subtopics.
- Preserve technical terms and definitions.
- Include important examples and explanations.
- Organize information using headings and bullet points.
- Do not invent information.
- Do not omit important details.

Document section:
{context}

Write a detailed summary of this section.
"""

            partial_summary = self.generate_summary(prompt)

            partial_summaries.append(partial_summary)

        final_context = "\n\n".join(partial_summaries)

        final_prompt = f"""
You are DocuMind, an expert document summarization assistant.

Create a complete and detailed summary of the entire document
using the section summaries below.

Instructions:
- Cover every major topic and subtopic.
- Preserve important technical definitions.
- Include relevant examples and explanations.
- Organize the summary with clear headings and bullet points.
- Avoid unnecessary repetition.
- Do not introduce information that is not present in the summaries.
- Make the summary easy for a student to understand.

Document: {source_name}

Section summaries:
{final_context}

Generate the final comprehensive document summary.
"""

        return self.generate_summary(final_prompt)

    def answer(self, question, top_k=None):
        matches = self.retrieve(question, top_k)

        if not matches:
            return {
                "answer": (
                    "No indexed document passages are available yet. "
                    "Upload and index a document first."
                ),
                "sources": []
            }

        context = "\n\n".join(
            match["text"] for match in matches
        )

        if not self.client:
            return {
                "answer": (
                    "Gemini is not configured. Here are the most "
                    "relevant passages retrieved from your documents:\n\n"
                    + context
                ),
                "sources": matches
            }

        prompt = build_prompt(question, context)

        response = self.client.models.generate_content(
            model=self.settings.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2
            )
        )

        return {
            "answer": (
                response.text
                or "The model returned an empty response."
            ),
            "sources": matches
        }
