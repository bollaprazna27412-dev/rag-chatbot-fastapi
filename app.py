import json
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from google import genai

# Gemini API KEY
client = genai.Client(api_key="AIzaSyDsFPr3yY-PDI2qdKor_M3yKC0g2TP-vdc")

# Load embedding model
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

app = FastAPI()

# Load documents
with open("docs.json") as f:
    docs = json.load(f)

vector_store = []

# Generate embedding
def get_embedding(text):
    return embedding_model.encode(text)


# Cosine similarity
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


# Create embeddings for docs
for doc in docs:
    emb = get_embedding(doc["content"])
    vector_store.append({
        "text": doc["content"],
        "embedding": emb
    })


class ChatRequest(BaseModel):
    sessionId: str
    message: str


@app.post("/api/chat")
def chat(req: ChatRequest):

    query_emb = get_embedding(req.message)

    scores = []

    for item in vector_store:
        sim = cosine_similarity(query_emb, item["embedding"])
        scores.append((sim, item["text"]))

    scores.sort(reverse=True)

    top_chunks = [s[1] for s in scores[:3]]

    context = "\n".join(top_chunks)

    prompt = f"""
Answer the question only using the context.

Context:
{context}

Question:
{req.message}
"""

    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt
    )

    return {
        "reply": response.candidates[0].content.parts[0].text,
        "retrievedChunks": len(top_chunks)
    }