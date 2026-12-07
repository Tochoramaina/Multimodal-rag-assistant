import os
import json
import time
import requests
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder
from google import genai
from dotenv import load_dotenv

from ingest import PERSIST_DIRECTORY

load_dotenv()

API_URL = "http://localhost:8000/chat"
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
EVAL_DATASET = [
    {
        "question": "What is the BLEU score of the Transformer (big) model on WMT 2014 English-to-German?",
        "expected_keywords": ["28.4"],
        "ground_truth": "The Transformer (big) model achieves a BLEU score of 28.4 on the WMT 2014 English-to-German translation task.",
        "requires_table": True,
        "requires_image": False,
    },
    {
        "question": "How many attention heads are used in the base Transformer model, and what is the dimensionality of keys and values?",
        "expected_keywords": ["8", "64"],
        "ground_truth": "The base Transformer employs 8 parallel attention layers (heads), with dk = dv = dmodel/h = 64 for each.",
        "requires_table": False,
        "requires_image": False,
    },
    {
        "question": "Explain the Scaled Dot-Product Attention architecture shown in the diagram.",
        "expected_keywords": ["MatMul", "Scale", "Mask", "SoftMax"],
        "ground_truth": "Scaled Dot-Product Attention computes MatMul of Q and K, scales by 1/sqrt(dk), applies optional Mask, applies SoftMax, and multiplies by V.",
        "requires_table": False,
        "requires_image": True,
    },
]


def evaluate_retrieval_and_reranker(dataset: list[dict]):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = Chroma(
        persist_directory=PERSIST_DIRECTORY,
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    raw_hits = 0
    reranked_hits = 0
    raw_mrr = 0.0
    reranked_mrr = 0.0
    for item in dataset:
        q = item["question"]
        keywords = [kw.lower() for kw in item["expected_keywords"]]

        initial_docs = db.similarity_search(q, k=10)
        if not initial_docs:
            continue

        # Checking top-3 before reranking
        raw_top3 = initial_docs[:3]
        for rank, doc in enumerate(raw_top3, start=1):
            content = (doc.page_content + " " + doc.metadata.get("raw_table_html", "")).lower()
            if all(kw in content for kw in keywords):
                raw_hits += 1
                raw_mrr += 1.0 / rank
                break

        # Checking reranked top-3 after using cross-encoder
        pairs = [[q, doc.page_content] for doc in initial_docs]
        scores = reranker.predict(pairs)
        reranked_top3 = [
            doc for _, doc in sorted(zip(scores, initial_docs), key=lambda x: x[0], reverse=True)[:3]
        ]
        for rank, doc in enumerate(reranked_top3, start=1):
            content = (doc.page_content + " " + doc.metadata.get("raw_table_html", "")).lower()
            if all(kw in content for kw in keywords):
                reranked_hits += 1
                reranked_mrr += 1.0 / rank
                break

    total = len(dataset)
    return {
        "raw_hit_rate_at_3": round(raw_hits / total, 3),
        "reranked_hit_rate_at_3": round(reranked_hits / total, 3),
        "raw_mrr": round(raw_mrr / total, 3),
        "reranked_mrr": round(reranked_mrr / total, 3),
    }


def judge_answer(question: str, ground_truth: str, generated_answer: str) -> dict:
    """Uses Gemini as an LLM-as-a-Judge to score correctness and faithfulness (1-5)."""
    judge_prompt = (
        "You are an impartial RAG evaluator. Compare the Generated Answer against the Ground Truth.\n"
        "Return ONLY valid JSON with two keys:\n"
        '- "correctness": integer from 1 to 5 (5 = captures all facts in ground truth accurately)\n'
        '- "reason": one short sentence explaining the score\n\n'
        f"Question: {question}\n"
        f"Ground Truth: {ground_truth}\n"
        f"Generated Answer: {generated_answer}\n"
    )
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=judge_prompt,
    )
    raw = response.text.strip().removeprefix("```json").removesuffix("```").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"correctness": 0, "reason": f"Failed to parse judge output: {raw[:80]}"}


def run_full_evaluation():
    print("1. Evaluating Vector Search vs. Cross-Encoder Reranker...")
    retrieval_metrics = evaluate_retrieval_and_reranker(EVAL_DATASET)
    print(f"   Raw Top-3 Hit Rate:      {retrieval_metrics['raw_hit_rate_at_3']:.1%} | MRR: {retrieval_metrics['raw_mrr']:.3f}")
    print(f"   Reranked Top-3 Hit Rate: {retrieval_metrics['reranked_hit_rate_at_3']:.1%} | MRR: {retrieval_metrics['reranked_mrr']:.3f}\n")

    print("2. Evaluating End-to-End FastAPI /chat Generation...")
    scores = []
    detailed_results = []
    for idx, item in enumerate(EVAL_DATASET, start=1):
        start = time.time()
        res = requests.post(API_URL, json={"question": item["question"], "history": []}, timeout=200)
        res.raise_for_status()
        latency = round(time.time() - start, 2)
        payload = res.json()
        answer = payload.get("answer", "")
        sources = payload.get("sources", [])

        modality_ok = True
        if item["requires_table"]:
            modality_ok = any(s.get("has_table") for s in sources)
        if item["requires_image"]:
            modality_ok = modality_ok and any(s.get("has_image") for s in sources)

        verdict = judge_answer(item["question"], item["ground_truth"], answer)
        scores.append(verdict["correctness"])

        print(
            f"   [Q{idx}] Score: {verdict['correctness']}/5 | Modality Match: {modality_ok} "
            f"| Latency: {latency}s -> {verdict['reason']}"
        )
        detailed_results.append({
            "question": item["question"],
            "score": verdict["correctness"],
            "modality_match": modality_ok,
            "latency_sec": latency,
            "reason": verdict["reason"],
            "answer": answer,
        })
        time.sleep(1.5)

    avg_score = round(sum(scores) / len(scores), 2) if scores else 0
    report = {
        "retrieval_metrics": retrieval_metrics,
        "average_correctness_out_of_5": avg_score,
        "results": detailed_results,
    }

    with open("eval_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nEvaluation complete! Average Correctness: {avg_score}/5. Saved full report to eval_report.json.")


if __name__ == "__main__":
    run_full_evaluation()