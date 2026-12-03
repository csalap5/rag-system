# Project 5 RAG system

## Create and submit a RAG system that uses a document store (Chroma, FAISS, etc..), a retriever, a reranker, and a LLM generator to answer questions based on a custom document collection of your choice (100 or more pages). 
<strong>I have provided you with code for every step of this project. You may use any of it with the exception that you must choose new models for the embedder, reranker and the generator (you may not use mine).</strong><br>
<mark>You must demo this project to me in person (or google meet) before the due date. </mark><br><br>
Note: This is a good baseline for a capstone project but you would have to extend it, some suggestions:
<ul>
    <li> fine tuning embedder or reranker</li>
    <li> addding a parrallel key word search (BM-25) pipeline to make full hybrid search</li>                  
    <li> adding multi-modal document support (images, video, audio).  Especially tabular data, or detailed drawings or graphics</li>                  
    <li> adding LLM prompt tuning</li>
</ul>

## Implementation

This project follows the supplied ChromaDB and retrieve-rerank notebooks: index documents, embed a question with the index's embedding model, retrieve Chroma candidates, rerank question-passage pairs, and generate an answer from the top passages. The Streamlit interface lets you set the candidate and final passage counts independently, rather than tying the candidate count to a multiple of k. Documents are not included yet. Choose a collection of at least 100 pages to meet the assignment requirement; the app does not enforce that requirement.

```text
app.py                  Streamlit interface and model caching
rag/documents.py        PDF/text loading and page-aware chunking
rag/index.py            Embedding and persistent Chroma indexing
rag/retrieval.py        Vector retrieval and cross-encoder reranking
rag/generation.py       Context selection, prompting, and generation
data/documents/         Place your source documents here
data/chroma/            Local indexes, created when indexing
tests/                  Focused unit tests
requirements.txt        Python dependencies
```

### Models

The defaults differ from the models used in the two supplied notebooks:

| Stage | Default model | Purpose |
| --- | --- | --- |
| Embedding | `sentence-transformers/all-mpnet-base-v2` | Encode chunks and questions for cosine search |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Score each question/chunk pair and reorder candidates |
| Generation | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | Answer using the selected excerpts |

The notebooks use `sentence-transformers/all-MiniLM-L6-v2` and `sentence-transformers/msmarco-distilbert-cos-v5` for embeddings, `cross-encoder/ms-marco-electra-base` for reranking, and Qwen 2.5, FLAN-T5, and Mistral models for generation. The second notebook also suggests other rerankers to try, but the default above is not one of them. Check any other instructor-provided examples before finalizing the models. All three model names can be changed in the interface. Rebuild the index when changing the embedding model; an existing index always uses its recorded embedding model for queries. Alternative generators must support the Transformers text-generation pipeline and a chat template.

### Setup

Use Python 3.10-3.12 and an environment with PyTorch configured for your GPU if you want GPU acceleration. These commands are for when your environment is available:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

The first use of each model downloads its weights from Hugging Face, so internet access and sufficient disk space are needed. Model loading and generation can require several gigabytes of memory; CPU operation will be much slower. For a remote Jupyter/GPU machine, run Streamlit on that machine and use the server's port-forwarding mechanism to open it locally.

### Use

1. Put PDF, UTF-8 TXT, or Markdown documents in `data/documents/`, including any subfolders. Alternatively, enter another folder path in the sidebar. PDF files must contain extractable text; scanned pages require OCR before indexing.
2. Select chunk settings and an embedding model, then choose **Build new index**. Empty PDF pages are reported as warnings. Indexes are saved under `data/chroma/`; building again creates a new index without modifying an old one.
3. Select an index, ask a question, and inspect the answer and source excerpts. Retrieval uses cosine similarity; the reranker then selects the highest-scoring candidates for the prompt. Reranker scores are model-specific and are not probabilities.
4. Change retrieval counts, reranker, generator, or token budget to compare results. Long excerpts that do not fit the prompt budget are omitted and reported. The displayed excerpts are the ones actually sent to the generator.

The index is a snapshot: rebuild it when documents, chunk settings, or embedding models change. PDF chunks stay within one page to preserve page citations, so information spanning a page break may require retrieving both pages. Text and Markdown files are treated as individual text sections, not page counts. Remove unwanted indexes by deleting the corresponding Chroma data only after backing up anything you want to keep; removing the whole `data/chroma/` directory removes all indexes.

The system asks the model to cite excerpts and admit when the answer is missing, but model output and citations are not guaranteed to be correct. Inspect the displayed sources, including when a question has no answer. There is no relevance cutoff or OCR, and the app should not be treated as a security boundary against instructions embedded in documents. Documents and the Chroma store are excluded from Git by default; confirm you have permission to use your chosen collection.

### Tests

After installing dependencies, run:

```bash
python -m unittest discover -s tests -v
```

The unit tests use small examples and fakes; they do not download models or validate real GPU inference, Chroma persistence, PDF extraction quality, or end-to-end answer accuracy. Test those separately with the actual document collection on the target machine.
