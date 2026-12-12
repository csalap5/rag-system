# Local Document RAG

A local Streamlit app for asking questions about a collection of PDF, TXT, and Markdown files. It builds a persistent ChromaDB index, retrieves relevant passages, reranks them, and generates an answer with source excerpts for inspection.

## How It Works

Indexing loads supported files from a folder, splits their text into chunks, embeds each chunk, and stores the vectors and source metadata in ChromaDB. PDF chunks stay within a page so answers can point back to page numbers. TXT and Markdown files are treated as individual text sections.

For each question, the app embeds the query with the embedding model recorded for the selected index, retrieves the closest candidates using cosine distance, and reranks them with a cross-encoder. The highest-ranked excerpts that fit the input token budget are sent to the generator with instructions to answer from the excerpts and cite them. The interface displays both the answer and the excerpts used to produce it.

## Quick Start

Use Python 3.10-3.12 with a recent pip. CPU inference is supported; configure a compatible PyTorch installation separately if you want to use GPU acceleration.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit. On first use, the selected Hugging Face models are downloaded, so internet access and disk space are required. Model loading and inference can use several gigabytes of memory; CPU inference may be slow.

## Use

1. Put PDF, UTF-8 TXT, or Markdown files in `data/documents/`, including subfolders. Or enter a different document folder in the sidebar. PDFs need extractable text; scanned PDFs require OCR before indexing.
2. Set the chunk size, overlap, and embedding model, then select **Build new index**. The app reports empty or unreadable PDF pages as indexing warnings.
3. Select an index, enter a question, and select **Ask**. Review the answer alongside its source excerpts, including page numbers where available.
4. Adjust the candidate count, number of final excerpts, reranker, generator, and token limits in the sidebar to compare retrieval and generation results.

Each new index is stored under `data/chroma/` and does not overwrite existing indexes. An index is a snapshot of its source files and chunk settings: rebuild it after changing the documents, chunk settings, or embedding model. Existing indexes always use their recorded embedding model for query vectors. To remove an index, delete its corresponding Chroma data after backing up anything you want to keep; deleting `data/chroma/` removes all local indexes.

## Default Models

| Stage | Model | Role |
| --- | --- | --- |
| Embedding | `sentence-transformers/all-mpnet-base-v2` | Embeds document chunks and questions for vector search |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Scores each question and candidate passage pair |
| Generation | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | Produces an answer grounded in the selected excerpts |

All three model names can be changed in the interface. Rebuild an index when changing its embedding model. Alternative generators must work with the Transformers text-generation pipeline and provide a tokenizer chat template.

## Project Layout

```text
app.py                  Streamlit interface and model caching
rag/documents.py        PDF/text loading and page-aware chunking
rag/index.py            Embedding and persistent ChromaDB indexing
rag/retrieval.py        Vector retrieval and cross-encoder reranking
rag/generation.py       Context selection, prompting, and generation
data/documents/         Add source documents here
data/chroma/            Local indexes, created when indexing
tests/                  Unit tests
```

Source documents and local indexes are excluded from Git by default. Check that you have permission to use and index your chosen documents before adding them locally.

## Limitations

Generated answers and citations are not guaranteed to be correct; check the displayed excerpts. Reranker scores are model-specific scores, not probabilities. There is no relevance cutoff, OCR, or guarantee that retrieved excerpts contain enough context. PDF chunks do not cross page boundaries, so information spanning a page break may require retrieving passages from both pages. Instructions found inside source documents are treated as untrusted text by the prompt, but this app is not a security boundary against prompt injection.

## Tests

Run the unit tests with:

```bash
python -m unittest discover -s tests -v
```

The tests use small examples and fakes. They do not download models or verify real GPU inference, ChromaDB persistence, PDF extraction quality, or end-to-end answer accuracy.
