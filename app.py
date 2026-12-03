from pathlib import Path

import streamlit as st
from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import pipeline

from rag.generation import DEFAULT_GENERATOR_MODEL, generate_answer
from rag.index import DEFAULT_EMBEDDING_MODEL, build_index, open_store
from rag.retrieval import DEFAULT_RERANKER_MODEL, retrieve_and_rerank


ROOT = Path(__file__).resolve().parent
STORE_PATH = ROOT / "data" / "chroma"


@st.cache_resource
def get_store():
    return open_store(STORE_PATH)


@st.cache_resource
def get_embedding_model(name: str):
    return SentenceTransformer(name)


@st.cache_resource
def get_reranker(name: str):
    return CrossEncoder(name)


@st.cache_resource
def get_generator(name: str):
    return pipeline("text-generation", model=name, torch_dtype="auto", device_map="auto")


def index_label(collection) -> str:
    metadata = collection.metadata or {}
    return f"{Path(metadata.get('source_directory', '')).name or 'Documents'} | {metadata.get('created_at', 'unknown date')} | {collection.name[-8:]}"


def main():
    st.set_page_config(page_title="Document RAG Tester", layout="wide")
    st.title("Document RAG Tester")
    client = get_store()

    with st.sidebar:
        st.header("Index")
        folder = st.text_input("Document folder", value="data/documents")
        embedding_name = st.text_input("Embedding model for new indexes", value=DEFAULT_EMBEDDING_MODEL)
        chunk_size = st.number_input("Chunk size (words)", min_value=1, max_value=1000, value=180)
        chunk_overlap = st.number_input("Chunk overlap (words)", min_value=0, max_value=999, value=40)

        if st.button("Build new index", type="primary"):
            try:
                if not folder.strip() or not embedding_name.strip():
                    raise ValueError("Enter a document folder and embedding model.")
                if chunk_overlap >= chunk_size:
                    raise ValueError("Chunk overlap must be smaller than chunk size.")
                directory = Path(folder).expanduser()
                if not directory.is_absolute():
                    directory = ROOT / directory
                with st.spinner("Loading documents and building the index..."):
                    collection, warnings = build_index(
                        client, directory, get_embedding_model(embedding_name.strip()),
                        embedding_name.strip(), int(chunk_size), int(chunk_overlap),
                    )
                st.session_state["selected_index"] = collection.name
                st.session_state.setdefault("index_warnings", {})[collection.name] = warnings
                st.success(f"Indexed {collection.count()} chunks.")
            except Exception as error:
                st.error(f"Indexing failed: {error}")

        collections = {
            collection.name: collection for collection in client.list_collections()
            if collection.name.startswith("rag-") and (collection.metadata or {}).get("embedding_model")
        }
        if not collections:
            st.info("Build an index to start asking questions.")
            return
        if st.session_state.get("selected_index") not in collections:
            st.session_state["selected_index"] = next(iter(collections))
        selected = st.selectbox(
            "Active index", options=list(collections),
            format_func=lambda name: index_label(collections[name]), key="selected_index",
        )
        collection = collections[selected]
        metadata = collection.metadata or {}
        st.caption(f"Embedding model: {metadata['embedding_model']}")
        st.caption(
            f"{metadata.get('document_count', '?')} documents | "
            f"{metadata.get('text_sections', '?')} text sections | {collection.count()} chunks"
        )
        warnings = st.session_state.get("index_warnings", {}).get(selected, [])
        if warnings:
            with st.expander("Indexing warnings"):
                for warning in warnings:
                    st.write(warning)

        st.header("Question Settings")
        reranker_name = st.text_input("Reranker model", value=DEFAULT_RERANKER_MODEL)
        generator_name = st.text_input("Generator model", value=DEFAULT_GENERATOR_MODEL)
        retrieve_count = st.number_input("Retrieve candidates", min_value=1, max_value=100, value=12)
        context_count = st.number_input("Reranked excerpts", min_value=1, max_value=int(retrieve_count), value=min(4, int(retrieve_count)))
        max_input_tokens = st.number_input("Input token budget", min_value=256, max_value=8192, value=3072, step=256)
        max_new_tokens = st.number_input("Maximum answer tokens", min_value=32, max_value=1024, value=256, step=32)

    with st.form("question_form"):
        question = st.text_area("Question", height=100, placeholder="Ask a question about the indexed documents")
        submitted = st.form_submit_button("Ask")

    if submitted:
        st.session_state.pop("last_answer", None)
        try:
            if not question.strip() or not reranker_name.strip() or not generator_name.strip():
                raise ValueError("Enter a question and both model names.")
            with st.spinner("Retrieving, reranking, and generating an answer..."):
                results = retrieve_and_rerank(
                    collection, get_embedding_model(metadata["embedding_model"]),
                    get_reranker(reranker_name.strip()), question.strip(),
                    int(retrieve_count), int(context_count),
                )
                answer = generate_answer(
                    get_generator(generator_name.strip()), question.strip(), results,
                    int(max_input_tokens), int(max_new_tokens),
                )
            st.session_state["last_answer"] = (selected, question.strip(), answer)
        except Exception as error:
            st.error(f"Question failed: {error}")

    last_answer = st.session_state.get("last_answer")
    if last_answer and last_answer[0] == selected:
        _, answered_question, answer = last_answer
        st.subheader("Answer")
        st.caption(answered_question)
        st.write(answer.text)
        if answer.omitted_count:
            st.warning(f"{answer.omitted_count} reranked excerpts did not fit the input token budget.")
        st.subheader("Source Excerpts")
        for number, result in enumerate(answer.sources, start=1):
            location = f"{result.source}, page {result.page}" if result.page else result.source
            with st.expander(f"[{number}] {location} | chunk {result.chunk}", expanded=True):
                st.caption(f"Retrieval cosine similarity: {result.similarity:.3f} | Reranker score: {result.rerank_score:.3f}")
                st.write(result.text)


if __name__ == "__main__":
    main()