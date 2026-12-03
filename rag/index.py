from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import chromadb
from sentence_transformers import SentenceTransformer

from rag.documents import chunk_pages, load_documents


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"


def open_store(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(path))


def build_index(
    client,
    directory: Path,
    embedding_model: SentenceTransformer,
    embedding_model_name: str,
    chunk_size: int,
    chunk_overlap: int,
):
    pages, warnings = load_documents(directory)
    chunks = chunk_pages(pages, chunk_size, chunk_overlap)
    metadata = {
        "hnsw:space": "cosine",
        "embedding_model": embedding_model_name,
        "source_directory": str(directory.resolve()),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "document_count": len({page.source for page in pages}),
        "text_sections": len(pages),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
    }
    collection = client.create_collection(name=f"rag-{uuid4().hex}", metadata=metadata)
    try:
        for start in range(0, len(chunks), 64):
            batch = chunks[start:start + 64]
            embeddings = embedding_model.encode(
                [chunk.text for chunk in batch],
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            collection.add(
                ids=[f"chunk-{chunk.number}" for chunk in batch],
                embeddings=embeddings.tolist(),
                documents=[chunk.text for chunk in batch],
                metadatas=[
                    {"source": chunk.source, "page": chunk.page or 0, "chunk": chunk.number}
                    for chunk in batch
                ],
            )
    except Exception:
        client.delete_collection(collection.name)
        raise
    return collection, warnings