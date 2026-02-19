import streamlit as st
import PyPDF2
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import ollama
import uuid
import io

# ─────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="PDF Chat AI",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

    html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
    .stApp { background-color: #0e0e0e; color: #e8e8e8; }
    section[data-testid="stSidebar"] { background-color: #141414; border-right: 1px solid #2a2a2a; }
    h1 { font-family: 'IBM Plex Mono', monospace !important; font-size: 1.6rem !important; color: #f0f0f0 !important; border-bottom: 1px solid #2a2a2a; padding-bottom: 0.6rem; }
    h2, h3 { font-family: 'IBM Plex Mono', monospace !important; color: #d0d0d0 !important; }

    .answer-box {
        background: #1a1a1a; border: 1px solid #2a2a2a;
        border-left: 3px solid #60a5fa; border-radius: 6px;
        padding: 16px 20px; margin: 10px 0 20px 0;
        font-size: 0.95rem; color: #e0e0e0; line-height: 1.7;
    }

    .summary-box {
        background: #1a1a1a; border: 1px solid #2a2a2a;
        border-left: 3px solid #f59e0b; border-radius: 6px;
        padding: 16px 20px; margin: 10px 0 20px 0;
        font-size: 0.95rem; color: #e0e0e0; line-height: 1.8;
    }

    .source-card {
        background: #1a1a1a; border: 1px solid #2a2a2a;
        border-left: 3px solid #4ade80; border-radius: 6px;
        padding: 12px 16px; margin-bottom: 10px;
        font-size: 0.85rem; color: #b0b0b0; font-family: 'IBM Plex Mono', monospace;
    }

    .source-label { color: #4ade80; font-size: 0.75rem; font-weight: 600; margin-bottom: 6px; text-transform: uppercase; letter-spacing: 1px; }

    .db-entry { background: #1e1e1e; border: 1px solid #2a2a2a; border-radius: 5px; padding: 10px 12px; margin-bottom: 8px; font-size: 0.8rem; color: #a0a0a0; }
    .db-entry strong { color: #e0e0e0; display: block; margin-bottom: 2px; font-family: 'IBM Plex Mono', monospace; }

    .stTextInput input { background-color: #1a1a1a !important; border: 1px solid #333 !important; color: #e0e0e0 !important; border-radius: 6px !important; }
    .stButton button { background-color: #1e1e1e !important; border: 1px solid #333 !important; color: #ccc !important; border-radius: 5px !important; font-size: 0.8rem !important; }
    .stButton button:hover { border-color: #f59e0b !important; color: #f59e0b !important; }
    hr { border-color: #2a2a2a !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────
# LOAD MODELS — only runs once
# ─────────────────────────────────────────────────────────────────

@st.cache_resource
def load_models():
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    db = chromadb.PersistentClient(
        path="./vector_db",
        settings=Settings(anonymized_telemetry=False)
    )
    return embedder, db

with st.spinner("Loading AI models..."):
    embedder, db = load_models()

# ─────────────────────────────────────────────────────────────────
# HELPER — call Ollama safely
# ─────────────────────────────────────────────────────────────────

def ask_ollama(prompt):
    try:
        response = ollama.chat(
            model="mistral",
            messages=[{"role": "user", "content": prompt}]
        )
        return response["message"]["content"]
    except Exception as e:
        st.error(f"Could not connect to Ollama. Make sure it is running.\n\nError: {e}")
        st.info("Open a new terminal and run: ollama serve")
        st.stop()

# ─────────────────────────────────────────────────────────────────
# SUMMARIZATION — map-reduce for large PDFs
# ─────────────────────────────────────────────────────────────────

def summarize_document(collection, summary_type):
    all_data = collection.get(include=["documents"])
    all_chunks = all_data["documents"]

    if not all_chunks:
        return "No content found in this document."

    # Split into batches of 5 chunks (map step)
    batch_size = 5
    batches = [all_chunks[i:i+batch_size] for i in range(0, len(all_chunks), batch_size)]

    if summary_type == "Executive Summary":
        map_instruction = "Summarize the key points from this section in 3-4 sentences."
        reduce_instruction = "Using the section summaries below, write a concise executive summary of the entire document in 1-2 paragraphs. Focus on the main purpose, key findings, and conclusions."

    elif summary_type == "Section-wise Summary":
        map_instruction = "List the main topics and points covered in this section as bullet points."
        reduce_instruction = "Using the section notes below, create a structured section-by-section summary of the document. Group related topics with clear headings."

    elif summary_type == "Key Insights":
        map_instruction = "Extract any important facts, numbers, conclusions, or insights from this section."
        reduce_instruction = "From all the insights collected below, compile the TOP 10 most important insights, facts, or takeaways from this document. Number each one clearly."

    # MAP — summarize each batch
    batch_summaries = []
    progress = st.progress(0, text="Reading document sections...")

    for i, batch in enumerate(batches):
        progress.progress(
            int((i / len(batches)) * 80),
            text=f"Processing section {i+1} of {len(batches)}..."
        )
        batch_text = "\n\n".join(batch)
        prompt = f"{map_instruction}\n\nSection text:\n{batch_text}\n\nSummary:"
        summary = ask_ollama(prompt)
        batch_summaries.append(summary)

    # REDUCE — combine into final summary
    progress.progress(85, text="Generating final summary...")
    combined = "\n\n---\n\n".join(batch_summaries)

    final_prompt = f"""{reduce_instruction}

Section summaries:
{combined}

Final summary:"""

    final_summary = ask_ollama(final_prompt)
    progress.progress(100, text="Done!")
    return final_summary

# ─────────────────────────────────────────────────────────────────
# SIDEBAR — Vector Database Viewer
# ─────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## Database")
    st.caption("Saved permanently to disk")
    st.markdown("---")

    existing_collections = db.list_collections()
    collection_names = [c.name for c in existing_collections]

    if collection_names:
        st.markdown(f"**{len(collection_names)} PDF(s) stored**")

        for name in collection_names:
            col = db.get_collection(name)
            count = col.count()
            display_name = name.replace("pdf_", "").replace("_", " ").title()

            st.markdown(f"""
            <div class="db-entry">
                <strong>📂 {display_name}</strong>
                {count} chunks stored
            </div>
            """, unsafe_allow_html=True)

            if st.button("Delete", key=f"del_{name}"):
                db.delete_collection(name)
                st.rerun()

        st.markdown("---")
        total = sum(db.get_collection(n).count() for n in collection_names)
        st.caption(f"Total vectors: **{total}**")
        st.caption("DB folder: ./vector_db")
    else:
        st.info("No PDFs stored yet.")

# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

st.title("📄 PDF Chat AI")
st.caption("Upload a PDF · Summarize it · Ask anything about it")
st.markdown("")

# ── UPLOAD ──────────────────────────────────────────────────────

uploaded_file = st.file_uploader("Upload a PDF file", type="pdf", label_visibility="collapsed")

if uploaded_file:
    collection_name = "pdf_" + (
        uploaded_file.name
        .replace(".pdf", "")
        .replace(" ", "_")
        .replace("-", "_")
        .lower()
    )

    existing_collections = db.list_collections()
    collection_names = [c.name for c in existing_collections]

    if collection_name in collection_names:
        st.success(f"✅ {uploaded_file.name} is already stored. Ready!")
    else:
        bar = st.progress(0, text="Starting...")

        bar.progress(10, text="Extracting text from PDF...")
        reader = PyPDF2.PdfReader(io.BytesIO(uploaded_file.read()))
        pages_data = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():
                pages_data.append({"text": text, "page": i + 1})

        if not pages_data:
            st.error("Could not extract text. This may be a scanned image PDF.")
            st.stop()

        bar.progress(30, text="Splitting into chunks...")
        chunks, metadatas = [], []
        for page_data in pages_data:
            words = page_data["text"].split()
            for i in range(0, len(words), 300):
                chunk = " ".join(words[i:i+300])
                if chunk.strip():
                    chunks.append(chunk)
                    metadatas.append({"page": str(page_data["page"]), "source": uploaded_file.name})

        bar.progress(55, text=f"Generating embeddings for {len(chunks)} chunks...")
        embeddings = embedder.encode(chunks, show_progress_bar=False).tolist()

        bar.progress(80, text="Saving to vector database...")
        collection = db.create_collection(collection_name)
        collection.add(
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=[str(uuid.uuid4()) for _ in chunks]
        )

        bar.progress(100, text="Done!")
        st.success(f"✅ Indexed {len(chunks)} chunks from {len(pages_data)} pages. Saved to vector database!")
        st.rerun()

st.markdown("---")

# Refresh after upload
existing_collections = db.list_collections()
collection_names = [c.name for c in existing_collections]

if not collection_names:
    st.markdown("""
    <div style="text-align:center; padding: 60px 20px; color: #555;">
        <div style="font-size: 3rem;">📂</div>
        <div style="margin-top: 10px;">Upload a PDF above to get started</div>
    </div>
    """, unsafe_allow_html=True)

else:
    selected = st.selectbox(
        "Select a PDF:",
        collection_names,
        format_func=lambda x: x.replace("pdf_", "").replace("_", " ").title()
    )
    collection = db.get_collection(selected)

    # ── TABS ────────────────────────────────────────────────────
    tab1, tab2 = st.tabs(["📝  Summarize", "💬  Chat"])

    # ── TAB 1: SUMMARIZE ────────────────────────────────────────
    with tab1:
        st.subheader("Document Summarization")
        st.caption("Reads the ENTIRE document and generates a summary — not just a few pages")
        st.markdown("")

        summary_type = st.radio(
            "Choose summary type:",
            ["Executive Summary", "Section-wise Summary", "Key Insights"],
            horizontal=True
        )

        st.markdown("")

        if st.button("✨  Generate Summary", use_container_width=True):
            with st.spinner(""):
                result = summarize_document(collection, summary_type)

            st.markdown(f"### {summary_type}")
            st.markdown(f'<div class="summary-box">{result}</div>', unsafe_allow_html=True)

            st.download_button(
                label="⬇️  Download as .txt",
                data=result,
                file_name=f"{selected}_{summary_type.replace(' ', '_')}.txt",
                mime="text/plain"
            )

    # ── TAB 2: CHAT ─────────────────────────────────────────────
    with tab2:
        st.subheader("Ask a Question")
        st.caption("Searches the vector database for relevant sections, then answers using AI")
        st.markdown("")

        col1, col2 = st.columns([4, 1])
        with col1:
            question = st.text_input(
                "Question",
                placeholder="e.g. What is the main topic of this document?",
                label_visibility="collapsed"
            )
        with col2:
            top_k = st.selectbox("Sources:", [3, 4, 5], index=0)

        if question:
            with st.spinner("Searching vector database and generating answer..."):
                q_vector = embedder.encode([question]).tolist()

                results = collection.query(
                    query_embeddings=q_vector,
                    n_results=top_k,
                    include=["documents", "metadatas", "distances"]
                )

                chunks_found = results["documents"][0]
                metas        = results["metadatas"][0]
                distances    = results["distances"][0]
                context      = "\n\n---\n\n".join(chunks_found)

                prompt = f"""You are a helpful assistant. Answer ONLY using the context below.
If the answer is not in the context, say: "I don't know based on this document."
Be concise and direct.

Context:
{context}

Question: {question}
Answer:"""

                answer = ask_ollama(prompt)

            st.markdown("### Answer")
            st.markdown(f'<div class="answer-box">{answer}</div>', unsafe_allow_html=True)

            st.markdown("### Sources from Vector Database")
            for i, (chunk, meta, dist) in enumerate(zip(chunks_found, metas, distances)):
                confidence = round((1 - dist) * 100, 1)
                bar_vis = "█" * int(confidence / 10) + "░" * (10 - int(confidence / 10))
                with st.expander(f"Source {i+1}  ·  Page {meta.get('page','?')}  ·  Match: {confidence}%  {bar_vis}"):
                    st.markdown(f"""
                    <div class="source-card">
                        <div class="source-label">Page {meta.get('page','?')} · {meta.get('source','unknown')}</div>
                        {chunk}
                    </div>
                    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────

st.markdown("---")
st.caption("Runs 100% locally · No internet required · ChromaDB + Mistral + Sentence Transformers")