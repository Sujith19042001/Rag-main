import os
import fitz
import requests
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import faiss
import pandas as pd
import re

def extract_year(query):
    match = re.search(r"(19|20)\d{2}", query)
    return int(match.group()) if match else None

# -------------------------
# CONFIG
# -------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
print("GROQ_API_KEY:", GROQ_API_KEY )
if not GROQ_API_KEY:
    raise RuntimeError("GROQ_API_KEY not set")

# PDF_FOLDER = "annual_reports"
FINANCIAL_FOLDER = "financial_data"

# -------------------------
# FASTAPI APP
# -------------------------
app = FastAPI(title="PDF RAG Chatbot")

# -------------------------
# PDF PROCESSING
# -------------------------
def extract_text_from_pdf(path):
    text = ""
    doc = fitz.open(path)
    for page in doc:
        text += page.get_text()
    return text

def extract_text_from_csv(path):
    df = pd.read_csv(path)
    return dataframe_to_text(df, os.path.basename(path))

def dataframe_to_chunks(df, source_name):
    chunks = []

    for _, row in df.iterrows():
        year = int(row["Year"])

        text = f"Source: {source_name}. Year: {year}. " + ", ".join(
            f"{col}: {row[col]}"
            for col in df.columns
            if pd.notna(row[col])
        )

        chunks.append({
            "year": year,
            "text": text
        })

    return chunks

def split_text(text, max_chars=600):
    chunks = []
    buf = ""

    for line in text.split("\n"):
        if len(buf) + len(line) < max_chars:
            buf += line + " "
        else:
            chunks.append(buf.strip())
            buf = line + " "

    if buf:
        chunks.append(buf.strip())
    return chunks


# -------------------------
# LOAD & INDEX ON STARTUP
# -------------------------
print("🔄 Loading PDFs...")

all_chunks = []
texts = []

# for file in os.listdir(PDF_FOLDER):
#     if file.endswith(".pdf"):
#         print("Reading:", file)
#         raw = extract_text_from_pdf(os.path.join(PDF_FOLDER, file))
#         all_chunks.extend(split_text(raw))

for file in os.listdir(FINANCIAL_FOLDER):
    full_path = os.path.join(FINANCIAL_FOLDER, file)

    if file.endswith(".csv"):
        print("Reading CSV:", file)
        df = pd.read_csv(full_path)
        row_chunks = dataframe_to_chunks(df, file)
        all_chunks.extend(row_chunks)
        texts.extend([c["text"] for c in row_chunks])



print("Total Chunks:", len(all_chunks))

print("🔄 Loading embedding model...")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = embed_model.encode(texts, show_progress_bar=True)
embeddings = np.array(embeddings).astype("float32")

index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

print("✅ FAISS index ready")

# -------------------------
# GROQ CALL
# -------------------------
def groq_answer(context, question):
    payload = {
        "model": "llama-3.1-8b-instant",
        "messages": [
            {
                "role": "system",
                "content": "Answer strictly from the context. If not found, say 'Not available in documents'."
            },
            {
                "role": "user",
                "content": context
            },
            {
                "role": "user",
                "content": question
            }
        ],
        "temperature": 0.2,
        "max_tokens": 256
    }

    res = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json"
        },
        json=payload,
        timeout=60
    )

    if res.status_code != 200:
        raise RuntimeError(f"Groq error {res.status_code}: {res.text}")

    return res.json()["choices"][0]["message"]["content"]




# -------------------------
# RAG LOGIC
# -------------------------
def get_context(query, top_k=5):
    year = extract_year(query)

    # 1️⃣ Exact year match (MOST IMPORTANT)
    if year:
        matched = [c["text"] for c in all_chunks if c["year"] == year]
        if matched:
            return "\n\n".join(matched)

    # 2️⃣ Semantic fallback
    augmented_query = f"Financial data. {query}"
    q_emb = embed_model.encode([augmented_query]).astype("float32")
    _, I = index.search(q_emb, top_k)

    ctx = ""
    for idx in I[0]:
        ctx += texts[idx] + "\n\n"

    return ctx


# -------------------------
# API MODELS
# -------------------------
class Question(BaseModel):
    question: str


# -------------------------
# API ENDPOINT
# -------------------------
@app.post("/ask")
def ask(q: Question):
    ctx = get_context(q.question)

    if not ctx.strip():
        return {"answer": "No relevant information found in documents."}

    answer = groq_answer(ctx, q.question)
    return {"answer": answer}



