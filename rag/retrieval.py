from dataclasses import dataclass

from sentence_transformers import CrossEncoder, SentenceTransformer


DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@dataclass(frozen=True)
class SearchResult:
    text: str
    source: str
    page: int | None
    chunk: int
    similarity: float
    rerank_score: float


def retrieve_and_rerank(
    collection,
    embedding_model: SentenceTransformer,
    reranker: CrossEncoder,
    question: str,
    retrieve_count: int,
    context_count: int,
) -> list[SearchResult]:
    if not question.strip():
        raise ValueError("Enter a question.")
    if retrieve_count < 1 or context_count < 1 or context_count > retrieve_count:
        raise ValueError("Context count must be between 1 and the retrieval count.")
    count = min(retrieve_count, collection.count())
    if count == 0:
        raise ValueError("The selected index is empty.")

    query_vector = embedding_model.encode(
        [question], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
    )
    results = collection.query(
        query_embeddings=query_vector.tolist(),
        n_results=count,
        include=["documents", "metadatas", "distances"],
    )
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]
    if not documents:
        return []
    scores = reranker.predict([(question, document) for document in documents])
    ranked = [
        SearchResult(
            text=document,
            source=metadata["source"],
            page=metadata["page"] or None,
            chunk=metadata["chunk"],
            similarity=1.0 - float(distance),
            rerank_score=float(score),
        )
        for document, metadata, distance, score in zip(documents, metadatas, distances, scores)
    ]
    ranked.sort(key=lambda result: result.rerank_score, reverse=True)
    return ranked[:context_count]