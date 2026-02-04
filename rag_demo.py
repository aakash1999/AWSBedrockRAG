import os
import json
import math
import numpy as np
import boto3
from dotenv import load_dotenv

# -----------------------------
# CONFIG
# -----------------------------
load_dotenv()
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

# Embedding model (Bedrock)
EMBED_MODEL_ID = "amazon.titan-embed-text-v2:0"

# Text generation model (Bedrock)
TEXT_MODEL_ID = "meta.llama3-8b-instruct-v1:0"

# Small, cheap “knowledge base” (6 short docs)
DOCUMENTS = [
    "Savings Plans reduce EC2 costs by committing to consistent usage over 1 or 3 years.",
    "S3 Versioning keeps multiple versions of an object to protect from overwrites and deletions.",
    "CloudWatch Alarms can notify you or trigger actions when metrics like CPU cross a threshold.",
    "Amazon Bedrock provides access to foundation models via API for generative AI applications.",
    "Embeddings convert text into vectors so we can do semantic similarity search by meaning.",
    "RAG retrieves relevant chunks and grounds the LLM answer in that provided context."
]

QUERY = "How to make scrabled bananas?"

# -----------------------------
# AWS CLIENT (Bedrock Runtime)
# -----------------------------
brt = boto3.client("bedrock-runtime", region_name=AWS_REGION)


# ============================================================
# 1) embed(text): Convert text -> embedding vector
# ============================================================
def embed(text: str) -> np.ndarray:
    """
    What this does:
    - Sends 'text' to Titan Embeddings v2 (Bedrock Runtime API)
    - Receives a list of numbers (vector) representing meaning
    - Returns a NumPy array for easy math

    Why:
    - Similar meaning texts produce vectors that are close in vector space.
    """
    body = {"inputText": text}

    resp = brt.invoke_model(
        modelId=EMBED_MODEL_ID,
        accept="application/json",
        contentType="application/json",
        body=json.dumps(body)
    )

    payload = json.loads(resp["body"].read())
    return np.array(payload["embedding"], dtype=np.float32)


# ============================================================
# 2) cosine_sim(a, b): Measure “meaning closeness”
# ============================================================
def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """
    What this does:
    - Computes cosine similarity between vectors a and b

    Intuition:
    - Think of vectors like arrows.
    - If two arrows point in the same direction, meaning is similar.
    - Output range: [-1..1], but for embeddings typically [0..1]
      Higher = more similar.
    """
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# ============================================================
# 3) rank_documents(query, documents, k): Similarity search
# ============================================================
def rank_documents(query: str, documents: list[str], k: int = 3) -> list[tuple[float, str]]:
    """
    What this does (Similarity Search / Nearest Neighbor):
    1) Embeds every document sentence -> vectors
    2) Embeds the query -> vector
    3) Computes similarity score of query vs each document
    4) Sorts by score and returns top-k matches

    Why this is important:
    - This is semantic search.
    - Query might not share keywords with the best doc,
      but embeddings still match by meaning.
    """
    print("\n[step 1] embedding the documents...")
    doc_vectors = [embed(doc) for doc in documents]

    print("[step 2] embedding the query...")
    qv = embed(query)

    print("[step 3] scoring similarity (cosine similarity)...")
    scored = []
    for doc, dv in zip(documents, doc_vectors):
        score = cosine_sim(qv, dv)
        scored.append((score, doc))

    scored.sort(reverse=True, key=lambda x: x[0])
    return scored[:k]


# ============================================================
# 4) mini_rag_answer(query, retrieved_chunks): RAG generation
# ============================================================
def mini_rag_answer(query: str, retrieved_chunks: list[str]) -> str:
    """
    What this does (Mini-RAG):
    - Takes the top retrieved chunks (from similarity search)
    - Sends them as 'Context' to the LLM (Llama 3 Instruct)
    - Enforces strict instruction: answer ONLY from context
    - Returns the model response

    Why:
    - This is 'document grounding' in action.
    - Instead of letting the LLM invent facts, we force it to use provided text.
    """
    context = "\n".join([f"- {c}" for c in retrieved_chunks])

    # The strict grounding prompt (simple & exam-focused)
    prompt_core = f"""
You are an exam-focused AWS AI instructor.

RULES:
1) Answer using ONLY the context below.
2) If the answer is not in the context, say exactly:
   "I don't have enough information in the provided context."

Context:
{context}

Question:
{query}

Output format:
- Short answer (2-4 sentences)
- Then 3 bullet points
"""

    # Llama 3 Instruct wrapper (required format)
    llama_prompt = f"""<|begin_of_text|><|start_header_id|>user<|end_header_id|>
{prompt_core}
<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""

    body = {
        "prompt": llama_prompt,
        "max_gen_len": 350,
        "temperature": 0.2,
        "top_p": 0.9
    }

    resp = brt.invoke_model(
        modelId=TEXT_MODEL_ID,
        accept="application/json",
        contentType="application/json",
        body=json.dumps(body),
    )

    payload = json.loads(resp["body"].read())

    # For Llama on Bedrock, the response is commonly under "generation"
    return payload.get("generation", json.dumps(payload, indent=2))


# ============================================================
# 5) main(): Orchestrate the full demo flow
# ============================================================
def main():
    print("\n=== Episode 6 Demo: Embeddings + Similarity Search + Mini-RAG (Bedrock) ===")
    print(f"Region: {AWS_REGION}")
    print(f"Embedding model: {EMBED_MODEL_ID}")
    print(f"Text model: {TEXT_MODEL_ID}")
    print("\nUser query:", QUERY)

    # Part A: Similarity Search (retrieve top matches)
    top_matches = rank_documents(QUERY, DOCUMENTS, k=3)

    print("\nTop matches (higher score = closer meaning):")
    for score, doc in top_matches:
        print(f"{score:.4f}  |  {doc}")

    retrieved = [doc for _, doc in top_matches]

    # Part B: Mini-RAG generation (grounded answer)
    print("\n[mini-rag] retrieved context we will give the LLM:")
    for i, c in enumerate(retrieved, 1):
        print(f"{i}. {c}")

    print("\n[mini-rag] generating grounded answer...\n")
    answer = mini_rag_answer(QUERY, retrieved)
    print(answer)

    print("\nDone.\n")


if __name__ == "__main__":
    main()
