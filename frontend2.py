# ASTRA Streamlit Frontend
"""
Automated Pen‑Testing Research Assistant (ASTRA)

* Uses pre‑built ChromaDB vector stores for CVE and MITRE ATT&CK data
* Embeddings: BAAI/bge-m3 (single singleton model)
* LLM: Ollama (local models such as llama3.1:8b, mistral:7b, deepseek‑r1)
* Streamlit UI with dark/glass‑morphic styling, tabs for CVE search, MITRE search, and a LLM‑powered Copilot chat

The code follows the strict embedding and DB connection rules you specified.
"""

import streamlit as st
from pathlib import Path
import json
import logging
import requests

# LangChain & Ollama imports
from langchain_community.llms import Ollama
from langchain_community.chat_models import ChatOllama

# Sentence‑Transformer for embeddings
from sentence_transformers import SentenceTransformer

# ChromaDB persistent client
import chromadb

# ---------------------------------------------------------------------------
# 1️⃣  Singleton resources (cached for the whole session)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_embedder() -> SentenceTransformer:
    """Load BAAI/bge‑m3 once and reuse it.
    The model is placed on GPU if available, otherwise CPU.
    """
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return SentenceTransformer("BAAI/bge-m3", device=device)


def get_available_ollama_models():
    """Detect locally available Ollama models via the /api/tags endpoint.
    Returns a list of model names (e.g., ['llama3.1:8b', 'mistral:7b']).
    If the request fails, returns an empty list.
    """
    try:
        resp = requests.get("http://localhost:11434/api/tags", timeout=2)
        resp.raise_for_status()
        data = resp.json()
        models = [item["name"] for item in data.get("models", [])]
        return models
    except Exception:
        return []

@st.cache_resource(show_spinner=False)
def get_chroma_clients():
    """Return the two persistent ChromaDB collections.
    * CVE DB – root folder (".")
    * MITRE DB – sub‑folder "mitre_db"
    """
    # CVE collection (root)
    cve_client = chromadb.PersistentClient(path=".")
    cve_collection = cve_client.get_collection("cves")

    # MITRE collection (sub‑folder)
    mitre_client = chromadb.PersistentClient(path="./mitre_db")
    mitre_collection = mitre_client.get_collection("mitre_attack")

    return cve_collection, mitre_collection

embedder = get_embedder()
CVE_COLLECTION, MITRE_COLLECTION = get_chroma_clients()

# ---------------------------------------------------------------------------
# 2️⃣  Helper: query a collection using the required embedding pattern
# ---------------------------------------------------------------------------
def query_collection(collection, query_text: str, n_results: int = 5):
    """Encode *query_text* with the singleton embedder and query the collection.
    Returns the raw LangChain‑style dict with documents, metadatas, ids.
    """
    emb = embedder.encode([query_text], normalize_embeddings=True).tolist()
    return collection.query(query_embeddings=emb, n_results=n_results)

# ---------------------------------------------------------------------------
# 3️⃣  LLM (Ollama) setup – automatically picks a local model if available
# ---------------------------------------------------------------------------
def get_ollama_llm(model_name: str = None):
    """Create an Ollama LLM instance.
    If *model_name* is not provided, it is read from session state (set by the sidebar).
    """
    if model_name is None:
        model_name = st.session_state.get("ollama_model", "llama3.1:8b")
    return Ollama(model=model_name, temperature=0.7)

# ---------------------------------------------------------------------------
# 4️⃣  UI – custom dark / glass‑morphic CSS
# ---------------------------------------------------------------------------
def inject_css():
    """Inject premium CSS for a dark glass‑morphic look.
    Uses minimal inline CSS – no external files.
    """
    st.markdown(
        """
        <style>
        .app-header {font-family: 'Inter', sans-serif; font-size: 2rem; color: #e0e0e0; text-align:center; margin-bottom:1rem;}
        .glass {background: rgba(20,20,20,0.45); backdrop-filter: blur(12px); border-radius: 12px; padding: 1.5rem; margin: 1rem 0; color:#f0f0f0;}
        .badge {display:inline-block;padding:0.2rem 0.6rem;border-radius:0.5rem;font-size:0.8rem;font-weight:600;}
        .badge-low {background:#ff6b6b; color:#111;}
        .badge-medium {background:#ffa500; color:#111;}
        .badge-high {background:#ff4500; color:#fff;}
        .stButton>button {background: linear-gradient(135deg, #4a90e2, #9013fe); color:#fff; border:none; border-radius:8px;}
        </style>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# 5️⃣  Main App
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(page_title="ASTRA – Pen‑Testing Copilot", layout="centered")
    inject_css()
    st.markdown("<h1 class='app-header'>ASTRA Autonomous Security Testing and Reconnaissance Agent</h1>", unsafe_allow_html=True)

    # Sidebar – model selector and brief instructions
    with st.sidebar:
        st.subheader("🔧 Settings")
        # Detect available local Ollama models
        available_models = get_available_ollama_models()
        if not available_models:
            st.warning("No local Ollama models detected. Falling back to default.")
            available_models = ["llama3.1:8b"]
        # Determine default selection
        default_model = st.session_state.get("ollama_model", available_models[0])
        default_index = available_models.index(default_model) if default_model in available_models else 0
        ollama_model = st.selectbox(
            "Select Ollama model",
            options=available_models,
            index=default_index,
        )
        st.session_state["ollama_model"] = ollama_model
        st.caption(f"Detected models: {', '.join(available_models)}")
        st.info(
            "The UI reads from the pre‑built CVE and MITRE vector stores.\n"
            "No DB files are modified or rebuilt."
        )

    # Tabs for the three main functionalities
    tabs = st.tabs(["CVE Search", "MITRE ATT&CK", "LLM MODELS"])

    # ---------------------------------------------------
    # CVE Search Tab
    # ---------------------------------------------------
    with tabs[0]:
        st.markdown("<div class='glass'>Search CVE entries using natural language.</div>", unsafe_allow_html=True)
        query = st.text_input("Enter a vulnerability description or keyword")
        if st.button("Search CVE") and query:
            with st.spinner("Querying CVE DB…"):
                results = query_collection(CVE_COLLECTION, query)
            for i, doc in enumerate(results["documents"][0]):
                meta = results["metadatas"][0][i]
                # CVSS badge colour based on score
                score = meta.get("score", 0)
                if score >= 9.0:
                    badge_class = "badge-high"
                elif score >= 7.0:
                    badge_class = "badge-medium"
                else:
                    badge_class = "badge-low"
                st.markdown(
                    f"""<div class='glass'>
                    <strong>{meta.get('cve_id','')}</strong> 
                    <span class='badge {badge_class}'>CVSS {score}</span>
                    <p>{doc[:320]}…</p>
                    </div>""",
                    unsafe_allow_html=True,
                )

    # ---------------------------------------------------
    # MITRE ATT&CK Tab
    # ---------------------------------------------------
    with tabs[1]:
        st.markdown("<div class='glass'>Search MITRE ATT&CK techniques.</div>", unsafe_allow_html=True)
        query = st.text_input("Enter technique description or tactic", key="mitre_query")
        if st.button("Search MITRE") and query:
            with st.spinner("Querying MITRE DB…"):
                results = query_collection(MITRE_COLLECTION, query)
            for i, doc in enumerate(results["documents"][0]):
                meta = results["metadatas"][0][i]
                st.markdown(
                    f"""<div class='glass'>
                    <strong>{meta.get('technique_id','')}</strong> – {meta.get('name','')}
                    <p>{doc[:300]}…</p>
                    </div>""",
                    unsafe_allow_html=True,
                )

    # ---------------------------------------------------
    # LLM models – simple RAG using both collections
    # ---------------------------------------------------
    with tabs[2]:
        st.markdown("<div class='glass'>Ask ASTRA to synthesize a penetration‑testing plan.</div>", unsafe_allow_html=True)
        user_input = st.chat_input("Enter your request (e.g., \"How to exploit CVE‑2021‑44228?\")")
        if user_input:
            # 1️⃣ Retrieve top CVE and MITRE results
            cve_res = query_collection(CVE_COLLECTION, user_input, n_results=3)
            mitre_res = query_collection(MITRE_COLLECTION, user_input, n_results=3)
            # 2️⃣ Summarize results for concise context
            def summarize_results(res, top_n=3):
                docs = res["documents"][0][:top_n]
                metas = res["metadatas"][0][:top_n]
                lines = []
                for doc, meta in zip(docs, metas):
                    if "cve_id" in meta:
                        lines.append(f"- CVE {meta.get('cve_id','')}: {doc.split('\n')[0][:200]}")
                    elif "technique_id" in meta:
                        lines.append(f"- Technique {meta.get('technique_id','')}: {doc.split('\n')[0][:200]}")
                return "\n".join(lines)
            cve_summary = summarize_results(cve_res)
            mitre_summary = summarize_results(mitre_res)
            # 3️⃣ Prompt the LLM with summaries
            prompt = f"You are a security researcher. Using the following summaries, answer the user query concisely and cite relevant CVE IDs and MITRE technique IDs.\n\nCVE Summary:\n{cve_summary}\n\nMITRE Summary:\n{mitre_summary}\n\nUser query: {user_input}"
            llm = get_ollama_llm()
            answer = llm.invoke(prompt)
            # 4️⃣ Display chat bubble
            st.markdown(f"**User:** {user_input}")
            st.markdown(f"**ASTRA:** {answer}")

if __name__ == "__main__":
    main()