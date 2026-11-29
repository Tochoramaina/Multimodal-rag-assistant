import os
import time
import base64
import shutil
from fastapi import FastAPI,UploadFile, File, HTTPException
from ingest import ingest_single_pdf, DATA_PATH, PERSIST_DIRECTORY
from pydantic import BaseModel
from google import genai
from google.genai import types
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder

load_dotenv()
os.makedirs(DATA_PATH, exist_ok=True)

app = FastAPI(title="Mulimodal RAG BACkEND WITH RERANKER")
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = Chroma(persist_directory=PERSIST_DIRECTORY, embedding_function=embeddings, collection_metadata={"hnsw:space": "cosine"})
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


class QueryRequest(BaseModel):
    question: str

def call_gemini_with_retry(contents, model_name="gemini-3.8-flash", max_retries=4):
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents = contents
                )
            return response.text.strip()

        except Exception as e:
            err = str(e)
            if ("503" in err or "429" in err) and attempt < max_retries- 1:
                time.sleep(2**(attempt + 1))
            else:
                raise e
@app.post("/upload")
async def upload_pdf(file:UploadFile=File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only pdf files are allowed!")
    # Sanitizing a  filename to prevent directory traversal
    safe_filename = os.path.basename(file.filename)
    save_path = os.path.join(DATA_PATH, safe_filename)
    
    with open(save_path, 'wb') as buffer:
        shutil.copyfileobj(file.file, buffer)
    chunks_added = ingest_single_pdf(save_path)
    return{
        "filename": safe_filename,
        "chunks_added": chunks_added,
        "message": f"Successfully indexed {safe_filename} ({chunks_added} chunks)"
    }
@app.get("/documents"):
def list_documents():
    files = [f for f in os.listdir(DATA_PATH) if f.lower().endswith(".pdf")]
    return {"documents": files}

@app.delete("/reset")
def reset_knowledge_base():
    global db 
    for f in os.listdir(DATA_PATH):
        if f.lower().endswith(".pdf"):
            os.remove(os.path.join(DATA_PATH, f))
    if os.path.exists(PERSIST_DIRECTORY):
        shutil.rmtree(PERSIST_DIRECTORY)
    db = Chroma(persist_directory=PERSIST_DIRECTORY, embedding_function=embeddings, collection_metadata={"hnsw:space": "cosine"})
    return {"message": "Knowledge base cleared!"}

@app.post("/chat")
def chat_endpoint(request: QueryRequest):
    initial_docs = db.similarity_search(request.question, k=10)
    if not initial_docs:
        return {"answer": "No relevant documents found in the database.", "sources": []}
    pairs = [[request.question, doc.page_content] for doc in initial_docs]
    scores = reranker.predict(pairs)
    scored_docs = sorted(zip(scores, initial_docs), key=lambda x: x[0], reverse=True)
    top_docs = [doc for _, doc in scored_docs[:3]]
    multimodal_contents = [
    "Answer the user's question strictly using the provided document text, HTML tables, and images.\n\n"
    ]
    sources_used = []
    for i, doc in enumerate(top_docs):
        multimodal_contents.append(f"--- Document {i + 1} ---\n{doc.page_content}\n")
        raw_table = doc.metadata.get("raw_table_html", "")
        if raw_table:
            multimodal_contents.append(f"[Document {i + 1} exact HTML Table]:\n{raw_table}\n")
        raw_image_b64 = doc.metadata.get("raw_image_b64", "")
        if raw_image_b64:
            image_bytes = base64.b64decode(raw_image_b64)
            mime_type = "image/png" if image_bytes.startswith(b"\x89PNG") else "image/jpeg"
            multimodal_contents.append(
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type))
        sources_used.append({
            "source": os.path.basename(doc.metadata.get("source", "unknown")),
            "chunk_index": doc.metadata.get("chunk_index", -1),
            "has_table": doc.metadata.get("has_table", False),
            "has_image": doc.metadata.get("has_image", False),
            "raw_table_html": raw_table,
            "raw_image_b64": raw_image_b64
            })
    multimodal_contents.append(f"\nUser Question: {request.question}")
    answer = call_gemini_with_retry(multimodal_contents)
    return {"answer": answer, "sources": sources_used}