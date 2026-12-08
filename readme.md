# DoCu Assistant - MultimModal PDF RAG Pipeline 
This is a local Retrieval-Augmented Generation(RAG) system built to parse, index and query complete pdf documents containing dense prose, structured tables and technical figures. Instead of flattening pdfs into plain text which might destroy tabular relationships and discard diagrams, this pipeline partition documents into atomic elements, summarizes visual and tabular blocks at ingestion time, stores raw HTML tables nd base64 images alongside dense embeddings in ChromaDB and reranks retrieved candidates with CrossEncoder before passing multimodal context to Gemini.


## System Architecture 
The application is split into 2 distinct pipelines: an **offline/on-demand ingestion pipeline** (`ingest.py`) and a **real-time retrieval and generation service** (`main.py` + `streamli_app.py`).

### 1. Ingestion Pipeline (`ingest.py`)
1. **High-resolution partitioning.** It uses `unstructured` i.e (`strategy="hi-res"`) to separate PDFs into text blocks, structured HTML tables(`infer_table_structure=True`) and extratced figures.
2. **Noise filtering.** It filters out decorative icons and low-resolution artifacts i.e less than (`150*150px`) via Pillow before embedding or summarizing.
3. **Title-aware chunking.** This means grouping elements semantically with `chunk_by_title` so headings stay attached to their body content.
4. **Multimodal summarization.** Chunks containing tables or figures are summarized concurrently using (`ThreadPoolExecutor`) via Gemini to create searchable text representations while preserving the exact raw table-html and raw image-b64 in ChromaDB metadata.
4. **Local vector storage.**This embeds enriched chunks locally using a free embedding model named `sentence-transformers/all-MiniLM-L6-v2` and persists them to ChromaDB using cosine similarity. 

### 2. Retrieval & Geneation Pipeline (`main.py` & `streamlit_app.py`)
1. **Conversational query rewriting.** For multi-turn follow-ups, recent chat history is used to rewrite pronoun-heavy questions into self-contained search queries prior to retrieval.
2. **Two-stage retrieval and reranking.** This involves fetching the top `k=10` candidates from ChromaDB via cosine similarity then rescoring `(query, chunk)` pairs using crossencoder so as to select the top 3 highest-precision contexts.
3. **Multimodal grounding.** This involve passing retrieved text, raw HTML tables and decoded image bytes directly to Gemini specifically (`gemini-3.8-flash`).
4. **Interactive frontend.** A streamlit interface supporing dynamic pdf uploads, knowledge base resets, inline figure rendering on visual queries and expendable source citations with page and chunk numbers.

## Tech Stack 
|layer |Tools and Libraries |
|:--- |:--- |
|**Document parsing**| `unstructured[pdf`, `Pillow` (PIL), Poppler, Tesseract OCR |
|**Embeddings and reranking**| `sentence-transformers/all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L-6-v2` |
|**Vector store**| `ChromaDB` (`langchain-chroma`) |
|**LLM and multimodal vision**| google Gemini API('google-genai') with retry |
|**Backend API**| `FastAPI`, `Uvicorn`, `Pydantic` |
|**Frontend UI**| `Streamlit` |
|**Evaluation**| Custom retrieval metrics  (Hit Rate @ 3, MRR) + LLM as a judge(`eval.py`) |

## Project Structure 

```text
|-- data/                  # Input pdf directory (populated initially or via UI uploads)
|-- db/
      |-- chroma_db/       # Local persistent ChromaDB vector store(git-ignored)
|-- ingest.py              # Offline & incremental hi-res PDF partitioning, multimodal summarization and embedding     
|-- main.py                # FastAPI backend with query rewriting, Cross-Encoder reranking and Gemini
|-- streamlit_app.py       # Streamlit chat UI with dynamic PDF uploader and inline figure rendering
|-- eval.py                # Automated retrieval metrics (Hit Rate @ 3, MRR) and LLM as a judge evaluation
|-- requirements.txt       # python dependencies
|-- .env                   # Environment variables (Gemini_api_key)
|--- .gitignore
```

## Prerequisites and Setup 

### 1. System Dependencies (Required for `hi_res` PDF Partitioning)
`unstructured` requires **Poppler** (PDF rendering) and **Tesseract OCR** (layout and text extraction) installed on your system `PATH`:
* **Windows:** Download Poppler (`Release-*.zip`) and Tesseract OCR (`tesseract-ocr-w64-setup-*.exe`), extract/install them, and add their `bin/` folders to your System `PATH`.
* **Linux (Ubuntu/Debian):**
  ```bash
  sudo apt-get update && sudo apt-get install -y poppler-utils tesseract-ocr
  ```

### 2. Clone and Configure Virual Environment 
```bash
git clone [https://github.com/Tochoramaina/multimodal-rag-assistant.git](https://github.com/Tochoramaina/multimodal-rag-assistant.git)
cd multimodal-rag-assistant

python -m venv venv
#Windows:
venv\Scripts\activate.bat 
#linux 
source venv/bin/activate 

pip install -r requirements.txt 
```

### 3. Environment Variables 
Create a `.env` file in the project root 
and add your Google gemini API key:
```env
GEMINI_API_KEY= your_gemini_api_key
```

## Running the application 

1. **Build the initial vectore store**(place atleast one '.pdf'inside data folder first)
```bash
python ingest.py 
```

2. **Start the FastAPI backend(Terminal 1):**
```bash
uvicorn main:app --reload 
``` 
The API will be live at 'http://localhost:8000'

3. **Start the streamlit frontend(Terminal 2):**
```bash 
streamlit run streamlit_app.py 
```
Open 'http://localhost:8501' in your browser to uploadpdfs and ask questions across text, tables and figures

## API Endpoints (`main.py`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/chat` | Accepts `{"question": "...", "history": [...]}`. Rewrites follow-up queries using recent turns, retrieves top `k=10` candidates from ChromaDB, reranks with `ms-marco-MiniLM-L-6-v2` to top 3, and generates a grounded multimodal answer with source citations. |
| `POST` | `/upload` | Accepts a multipart `.pdf` upload, saves it to `./data/`, runs incremental `hi_res` extraction and embedding via `ingest_single_pdf()`, and appends chunks to the active ChromaDB collection. |
| `GET` | `/documents` | Lists all `.pdf` filenames currently indexed in `./data/`. |
| `DELETE` | `/reset` | Deletes uploaded PDFs from `./data/` and wipes the active ChromaDB collection via `db.reset_collection()`. |

---

## Key Engineering Decisions

* **Two-Stage Retrieval + Cross-Encoder Reranking:** Bi-encoder embeddings (`all-MiniLM-L6-v2`) provide fast initial recall (`k=10`), while a Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) scores exact `(query, passage)` attention pairs to promote the most relevant text, table, or figure chunk into the top 3 context slots.
* **Dual Representation for Tables & Figures:** At ingestion time, visual and tabular blocks are summarized into dense text so semantic vector search can find them, while the unmodified `raw_table_html` and `raw_image_b64` are stored in metadata and passed directly to Gemini at inference time to prevent summarization loss.
* **Conversational Query Rewriting:** Follow-up questions containing pronouns (e.g., *"How long did it train?"*) are rewritten into standalone queries using the last 4 chat messages before hitting ChromaDB, skipping the extra LLM call on single-turn queries.
* **Transient Error Resilience & Model Failover:** Both ingestion and inference wrap Gemini API calls with exponential backoff and automatic model fallback (`gemini-3.8-flash` -> `gemini-2.5-flash`) to handle `429` rate limits and `503` service spikes gracefully.
* **Windows-Safe Collection Resets:** Uses Chroma's `db.reset_collection()` rather than deleting `./db/chroma_db` via `shutil.rmtree()`, avoiding `[WinError 32]` file-lock collisions on open HNSW memory-mapped index files (`data_level0.bin`).

---