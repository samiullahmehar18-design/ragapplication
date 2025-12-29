import os
import gdown
import faiss
import gradio as gr
import numpy as np
import pandas as pd
from groq import Groq
from sentence_transformers import SentenceTransformer

# =========================
# CONFIG
# =========================
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("❌ GROQ_API_KEY not found. Add it in Hugging Face Secrets.")

LLM_MODEL = "llama-3.3-70b-versatile"
EMBED_MODEL = "all-MiniLM-L6-v2"
TOP_K = 3

# =========================
# KNOWLEDGE BASE
# =========================
KNOWLEDGE_BASE = [
    {"name": "games_kb", "file_id": "1tBChILcGq_a8h2rc2PpDFseCFe0yPcTb"}
]

# =========================
# INIT
# =========================
client = Groq(api_key=GROQ_API_KEY)
embedder = SentenceTransformer(EMBED_MODEL)
faiss_index = None
documents = []

# =========================
# HELPERS
# =========================
def download_csvs():
    os.makedirs("data", exist_ok=True)
    paths = []
    for doc in KNOWLEDGE_BASE:
        path = f"data/{doc['name']}.csv"
        url = f"https://drive.google.com/uc?id={doc['file_id']}"
        gdown.download(url, path, quiet=True, fuzzy=True)
        paths.append(path)
    return paths

def csv_to_text(csv_path):
    df = pd.read_csv(csv_path).fillna("")
    texts = []
    for _, row in df.iterrows():
        texts.append(
            f"Name: {row['Name']}\n"
            f"Genre: {row['Genre']}\n"
            f"Release: {row['Release']}\n"
            f"Developer: {row['Developer']}\n"
            f"Publisher: {row['Publisher']}\n"
            f"Sales: {row['Sales']} million copies"
        )
    return texts

def build_knowledge_base():
    global faiss_index, documents

    all_rows = []
    for csv_file in download_csvs():
        all_rows.extend(csv_to_text(csv_file))

    documents = all_rows

    embeddings = embedder.encode(all_rows, convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(embeddings)

    faiss_index = faiss.IndexFlatIP(embeddings.shape[1])
    faiss_index.add(embeddings)

    return f"✅ Knowledge base ready ({len(all_rows)} rows)"

def answer_question(question):
    if not question.strip():
        return "⚠️ Please ask a valid question."

    query_emb = embedder.encode([question], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(query_emb)

    _, indices = faiss_index.search(query_emb, TOP_K)
    context = "\n\n".join([documents[i] for i in indices[0]])

    prompt = f"""
Answer ONLY using the context below.
If the answer is not present, say:
"I don't know based on the provided data."

Context:
{context}

Question:
{question}

Answer:
"""

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content.strip()

# =========================
# BUILD KB ON STARTUP
# =========================
status = build_knowledge_base()

# =========================
# UI
# =========================
css = """
body { background: #1e1b2f; font-family: Inter, system-ui, sans-serif; }
.gr-textbox textarea {
    background: #2a2540 !important;
    color: #ffffff !important;
    border-radius: 12px;
}
.gr-button {
    background: #ff61a6 !important;
    color: white !important;
    font-weight: 600;
    border-radius: 10px;
}
"""

with gr.Blocks(css=css) as demo:
    gr.Markdown("<h1 style='color:#ff61a6'>📊 CSV Knowledge Base Assistant</h1>")
    gr.Markdown(f"**Status:** {status}")

    question = gr.Textbox(
        label="Ask a question",
        placeholder="Ask about games, sales, publishers..."
    )

    answer = gr.Textbox(label="Answer", lines=8)

    gr.Button("Get Answer").click(answer_question, question, answer)

demo.launch()
