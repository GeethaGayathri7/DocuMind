
import streamlit as st

from src.documind.config import settings
from src.documind.vector_store import VectorStore
from src.documind.rag_pipeline import RAGPipeline


st.set_page_config(
    page_title="DocuMind | Chat with Documents",
    page_icon="📚",
    layout="wide"
)


@st.cache_resource
def get_pipeline():
    store = VectorStore(
        settings.chroma_path,
        settings.collection_name,
        settings.embedding_model
    )

    return RAGPipeline(store, settings)


pipeline = get_pipeline()

st.title("📚 DocuMind")
st.caption("Chat with your documents using Retrieval-Augmented Generation.")


if "messages" not in st.session_state:
    st.session_state.messages = []

if "document_summary" not in st.session_state:
    st.session_state.document_summary = ""

if "summary_source" not in st.session_state:
    st.session_state.summary_source = ""


with st.sidebar:
    st.header("Knowledge Base")

    st.write(f"Indexed chunks: **{pipeline.vector_store.count()}**")
    st.write(f"Embedding model: `{settings.embedding_model}`")

    st.write(
        "Answer generation: **Gemini enabled**"
        if settings.gemini_api_key
        else "Answer generation: **Retrieval only**"
    )

    st.divider()

    st.subheader("Upload Documents")

    uploads = st.file_uploader(
        "Choose PDF, DOCX or TXT files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True
    )

    if st.button(
        "Index Uploaded Documents",
        type="primary",
        use_container_width=True
    ):
        if not uploads:
            st.warning("Choose at least one document first.")
        else:
            total = 0
            errors = []

            progress = st.progress(0)

            for index, uploaded in enumerate(uploads, start=1):
                try:
                    total += pipeline.ingest(
                        uploaded.name,
                        uploaded.getvalue()
                    )
                except Exception as exc:
                    errors.append(f"{uploaded.name}: {exc}")

                progress.progress(index / len(uploads))

            st.success(f"Indexed {total} chunks.")

            for error in errors:
                st.error(error)

            st.rerun()

    st.divider()

    st.subheader("Document Summary")

    sources = pipeline.vector_store.list_sources()

    if sources:
        selected_source = st.selectbox(
            "Select a document",
            sources,
            key="summary_selector"
        )

        if st.button(
            "Summarize Document",
            use_container_width=True
        ):
            with st.spinner(
                "Reading and summarizing the entire document..."
            ):
                try:
                    summary = pipeline.summarize_document(
                        selected_source
                    )

                    st.session_state.document_summary = summary
                    st.session_state.summary_source = selected_source

                except Exception as exc:
                    st.error(f"Summary failed: {exc}")

        if (
            st.session_state.summary_source == selected_source
            and st.session_state.document_summary
        ):
            st.success("Summary generated successfully.")

    else:
        st.caption("Upload and index a document first.")

    st.divider()

    st.subheader("Indexed Documents")

    if sources:
        for source in sources:
            col1, col2 = st.columns([4, 1])

            col1.caption(source)

            if col2.button(
                "✕",
                key=f"delete_{source}",
                help=f"Delete {source}"
            ):
                pipeline.vector_store.delete_source(source)

                if st.session_state.summary_source == source:
                    st.session_state.document_summary = ""
                    st.session_state.summary_source = ""

                st.success(f"Deleted {source}.")
                st.rerun()

    else:
        st.caption("No documents indexed yet.")

    st.divider()

    if st.button(
        "Clear Knowledge Base",
        use_container_width=True
    ):
        pipeline.vector_store.clear()
        st.session_state.messages = []
        st.session_state.document_summary = ""
        st.session_state.summary_source = ""

        st.success("Knowledge base cleared.")
        st.rerun()


if st.session_state.document_summary:
    st.header("📖 Document Summary")

    st.caption(
        f"Summary of: {st.session_state.summary_source}"
    )

    st.markdown(st.session_state.document_summary)

    st.divider()


st.header("💬 Ask Your Documents")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("sources"):
            with st.expander("Retrieved Sources"):
                for source in message["sources"]:
                    metadata = source["metadata"]

                    st.markdown(
                        f"**{metadata.get('source', 'Unknown')}** · "
                        f"Page {metadata.get('page', '?')} · "
                        f"Distance `{source.get('distance', 0):.3f}`"
                    )

                    st.write(source["text"])


question = st.chat_input(
    "Ask a question about your uploaded documents..."
)

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and preparing an answer..."):
            try:
                result = pipeline.answer(question)

                st.markdown(result["answer"])

                if result["sources"]:
                    with st.expander("Retrieved Sources"):
                        for source in result["sources"]:
                            metadata = source["metadata"]

                            st.markdown(
                                f"**{metadata.get('source', 'Unknown')}** · "
                                f"Page {metadata.get('page', '?')} · "
                                f"Distance `{source.get('distance', 0):.3f}`"
                            )

                            st.write(source["text"])

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"]
                })

            except Exception as exc:
                error_message = f"Something went wrong: {exc}"

                st.error(error_message)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message
                })
