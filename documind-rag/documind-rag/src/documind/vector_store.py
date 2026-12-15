from pathlib import Path
from uuid import uuid4
import chromadb
from sentence_transformers import SentenceTransformer

class VectorStore:
    def __init__(self, persist_path: str, collection_name: str, embedding_model: str):
        Path(persist_path).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_path)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        self.encoder = SentenceTransformer(embedding_model)

    def add_chunks(self, chunks: list[dict]) -> int:
        if not chunks:
            return 0
        texts = [item["text"] for item in chunks]
        embeddings = self.encoder.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        ).tolist()
        ids = [str(uuid4()) for _ in chunks]
        metadatas = [item["metadata"] for item in chunks]
        self.collection.add(
            ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas
        )
        return len(chunks)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if self.collection.count() == 0:
            return []
        query_embedding = self.encoder.encode(
            [query], normalize_embeddings=True
        ).tolist()[0]
        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"]
        )
        matches = []
        for doc, metadata, distance in zip(
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0]
        ):
            matches.append({
                "text": doc,
                "metadata": metadata,
                "distance": float(distance)
            })
        return matches
    
    def get_document_chunks(self, source_name):
        result = self.collection.get(
            where={"source": source_name},
            include=["documents", "metadatas"]
        )

        chunks = []

        for text, metadata in zip(
            result["documents"],
            result["metadatas"]
        ):
            chunks.append({
                "text": text,
                "metadata": metadata
            })

        return sorted(
            chunks,
            key=lambda item: item["metadata"].get("page", 0)
        )


    def clear(self):
        name = self.collection.name
        self.client.delete_collection(name)
        self.collection = self.client.get_or_create_collection(
            name=name, metadata={"hnsw:space": "cosine"}
        )

    def count(self) -> int:
        return self.collection.count()

    def delete_source(self, source_name: str) -> int:
        result = self.collection.get(where={"source": source_name}, include=[])
        ids = result.get("ids", [])
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)

    def list_sources(self) -> list[str]:
        result = self.collection.get(include=["metadatas"])
        names = {
            metadata.get("source", "Unknown")
            for metadata in result.get("metadatas", [])
        }
        return sorted(names)
