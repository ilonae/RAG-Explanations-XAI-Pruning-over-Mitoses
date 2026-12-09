"""
RAG pipeline: index building, loading, and querying

LLM selection (checked in order):
  1. GROQ_API_KEY env var / st.secrets
  2. fallback: Ollama (local)

Memory notes (Streamlit Community Cloud):
  - The ChromaDB index is committed to the repo under ``chroma_db/`` and loaded
    from disk at startup. It is NOT rebuilt on every restart, so there is no
    embedding spike on boot. Rebuild only happens if the committed index is
    missing/empty (see ``build_or_load_index``), and even then it is done in
    small batches to cap peak memory.
  - Chroma's default (ONNX) embedding function is never used: embeddings come
    from LlamaIndex, so ``onnxruntime`` is intentionally not a dependency.
  - Chroma telemetry (posthog) is disabled.
"""

import json
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
import fitz  # pymupdf
from llama_index.core import (Document, Settings, StorageContext, VectorStoreIndex)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

PAPERS_DIR = Path(__file__).parent / "papers"
CHROMA_DIR = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "xai_papers"

EMBED_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# Groq keeps retiring/renaming models, and NOT every API key can call every
# documented model — many keys are scoped to a subset (e.g. only the gpt-oss
# family), and Groq's /models listing can even report a model the key still
# cannot invoke (which then 404s at query time). So at startup we pick the best
# model this key can ACTUALLY call, verifying with a tiny real request (see
# _pick_groq_model). A GROQ_MODEL env var/secret forces a specific model and
# skips the probing.
# See https://console.groq.com/docs/models and /docs/deprecations
#
# Fallback used only when the live check can't run (e.g. the server can't reach
# Groq's /models from here). It must be broadly callable across keys — gpt-oss-20b
# is the safe, widely-available choice.
GROQ_MODEL_DEFAULT = "openai/gpt-oss-20b"
# Preferred chat models, best first; the first one the key can actually CALL
# wins. gpt-oss leads because it is the most broadly available family (and the
# one many restricted keys are limited to); llama/qwen/gemma follow for keys
# that have them.
GROQ_MODEL_PREFERENCE = (
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "qwen/qwen3.8-27b",
    "gemma2-9b-it",
    "mixtral-8x7b-32768",
)
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50

# Nodes are embedded and inserted in batches of this size so that the whole
# corpus is never embedded in one shot (keeps peak RAM low on a rebuild).
INSERT_BATCH_SIZE = 64

# Papers to auto-download ONLY when the papers dir is completely empty
# (e.g. a fresh checkout without the committed PDFs). When the repo already
# ships PDFs in ``papers/`` these are skipped, so papers are never indexed
# twice under two different file names.
REMOTE_PAPERS = {
    # Core: CRP — the central method of this project
    "crp_achtibat_2022.pdf": "https://arxiv.org/pdf/2206.03208",
    # Core: LRP — the foundation CRP builds on
    "lrp_bach_2015.pdf": (
        "https://journals.plos.org/plosone/article/file"
        "?id=10.1371/journal.pone.0130140&type=printable"
    ),
    # Zennit: the library used to implement LRP/CRP in this project
    "zennit_anders_2021.pdf": "https://arxiv.org/pdf/2106.13200",
    # TCAV: concept-based XAI baseline / comparison point
    "tcav_kim_2018.pdf": "https://arxiv.org/pdf/1711.11279",
    # Pruning by Explaining: direct inspiration for concept pruning strategy
    "pruning_by_explaining_yeom_2019.pdf": "https://arxiv.org/pdf/1912.08290",
}


def _chroma_client(chroma_dir: Path) -> "chromadb.ClientAPI":
    """Persistent Chroma client with telemetry off."""
    return chromadb.PersistentClient(
        path=str(chroma_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def _runtime_chroma_dir() -> Path:
    """
    Writable, per-container working directory for the Chroma store.

    Chroma MUTATES its store on open (migrations, WAL). If we pointed it at the
    git-tracked committed index, that would dirty the working tree; after a
    redeploy's `git` sync the collection can then read back empty and the app
    would wastefully rebuild (re-embed) on every boot. So we keep the committed
    index read-only and run Chroma against a writable copy instead. Override
    with CHROMA_RUNTIME_DIR if /tmp is not usable.
    """
    override = os.getenv("CHROMA_RUNTIME_DIR")
    return Path(override) if override else Path(tempfile.gettempdir()) / "xai_chroma_db"


def _ensure_nltk() -> None:
    """
    Make the NLTK corpora llama-index's SentenceSplitter needs
    (`punkt`/`punkt_tab` + `stopwords`) available in a PRIVATE directory.

    Newer NLTK refuses to auto-download into llama-index's world-writable
    bundled cache, so an index (re)build would otherwise raise LookupError.
    Only needed when a rebuild happens; loading the committed index does not
    touch NLTK.
    """
    try:
        import nltk
    except Exception:
        return
    data_dir = Path.home() / "nltk_data"
    try:
        data_dir.mkdir(mode=0o700, exist_ok=True)
    except OSError:
        data_dir = Path(tempfile.gettempdir()) / "nltk_data"
        data_dir.mkdir(mode=0o700, exist_ok=True)
    os.environ.setdefault("NLTK_DATA", str(data_dir))
    if str(data_dir) not in nltk.data.path:
        nltk.data.path.insert(0, str(data_dir))
    for pkg in ("stopwords", "punkt", "punkt_tab"):
        try:
            nltk.download(pkg, download_dir=str(data_dir), quiet=True)
        except Exception:
            pass


def load_pdfs(papers_dir: Path) -> list[Document]:
    """
    Load PDFs using PyMuPDF (fitz) instead of pypdf, as it correctly decodes font encodings in LaTeX-compiled PDFs,
    where pypdf often returns binary garbage
    """
    documents = []
    pdf_files = sorted(papers_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDFs found in {papers_dir}.")

    for pdf_path in pdf_files:
        doc = fitz.open(str(pdf_path))
        for page_num, page in enumerate(doc):
            text = page.get_text()
            if not text.strip():
                continue  # image-only pages
            documents.append(Document(
                text=text,
                metadata={
                    "file_name": pdf_path.name,
                    "page_label": str(page_num + 1),
                },
            ))
        doc.close()

    return documents


def ensure_papers(papers_dir: Path = PAPERS_DIR) -> None:
    """
    Make sure some papers exist locally.

    If ``papers_dir`` already contains any PDF (the repo ships them), do
    nothing — this avoids downloading the same papers a second time under
    different names and indexing them twice. Only when the dir is empty do we
    fetch the open-access copies listed in REMOTE_PAPERS.
    """
    papers_dir.mkdir(parents=True, exist_ok=True)
    if any(papers_dir.glob("*.pdf")):
        return

    for filename, url in REMOTE_PAPERS.items():
        dest = papers_dir / filename
        if not dest.exists():
            print(f"Downloading {filename}…")
            urllib.request.urlretrieve(url, dest)
            print(f"  Saved to {dest}")


def _groq_can_call(api_key: str, model: str) -> bool:
    """
    True if a minimal chat completion with ``model`` succeeds for ``api_key``.

    Groq's /models listing is not a reliable access check — it can include a
    model the key is not allowed to invoke (which then 404s at query time). The
    only trustworthy test is a real request, so we send a 1-token completion and
    check for a 2xx.
    """
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 1,
    }).encode()
    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


def _pick_groq_model(api_key: str) -> str:
    """
    Choose a Groq chat model that ``api_key`` can actually call.

    Groq gates models per key/tier, and its /models listing can even include a
    model the key cannot invoke (which then 404s at query time). So, when we can
    reach the listing, we try the preferred-and-listed models first (then any
    other listed chat model) and return the first that a real 1-token request
    confirms is callable. If the listing is unreachable from here, we return the
    broadly-available ``GROQ_MODEL_DEFAULT`` and let the actual LLM client (a
    different HTTP stack) make the call. A ``GROQ_MODEL`` override wins outright.
    """
    override = os.getenv("GROQ_MODEL")
    if override:
        return override.strip()

    # Models Groq reports for this key (listing is key-scoped, but being listed
    # does not guarantee being callable — see _groq_can_call).
    available: set[str] = set()
    try:
        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.load(resp)
        available = {m.get("id") for m in data.get("data", []) if m.get("id")}
    except Exception:
        available = set()

    if not available:
        # Can't reach Groq's listing from here; don't hammer chat probes that
        # would fail the same way (slowly). Hand back the safe default and let
        # the real LLM client make the call.
        return GROQ_MODEL_DEFAULT

    def _is_chat_model(mid: str) -> bool:
        low = mid.lower()
        return not any(
            x in low for x in ("whisper", "tts", "guard", "embed", "prompt", "orpheus")
        )

    candidates = [m for m in GROQ_MODEL_PREFERENCE if m in available]
    candidates += [m for m in sorted(available) if _is_chat_model(m) and m not in candidates]

    for model in candidates[:6]:
        if _groq_can_call(api_key, model):
            return model
    # Listed chat models exist but none verified (unexpected); use the first.
    return candidates[0] if candidates else GROQ_MODEL_DEFAULT


def configure_settings(
    groq_api_key: str | None = None,
    embed_model_name: str = EMBED_MODEL_NAME,
):
    """
    Configure LlamaIndex - Groq if a key is provided or found in the environment, otherwise fallback to local Ollama instance
    """
    embed_model = HuggingFaceEmbedding(model_name=embed_model_name)

    key = groq_api_key or os.getenv("GROQ_API_KEY")
    if key:
        from llama_index.llms.groq import Groq  # pip install llama-index-llms-groq
        llm = Groq(model=_pick_groq_model(key), api_key=key)
    else:
        from llama_index.llms.ollama import Ollama
        llm = Ollama(model=OLLAMA_MODEL, request_timeout=120.0)

    Settings.embed_model = embed_model
    Settings.llm = llm
    return embed_model


def build_or_load_index(
    papers_dir: Path = PAPERS_DIR, chroma_dir: Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME, force_rebuild: bool = False,
    in_place: bool = False ):
    """
    Load the committed ChromaDB index, or build from scratch if it is empty;
    returns (index, chroma_collection).

    By default the committed index at ``chroma_dir`` is copied into a writable
    per-container directory and Chroma runs against the copy, so the tracked
    files are never mutated (see _runtime_chroma_dir). Pass ``in_place=True``
    (the offline builder does) to read/write ``chroma_dir`` directly.

    A build embeds + inserts nodes in batches of INSERT_BATCH_SIZE to keep peak
    memory low; normally the committed index is loaded and nothing is embedded.
    """
    if in_place:
        work_dir = chroma_dir
    else:
        work_dir = _runtime_chroma_dir()
        committed_ok = chroma_dir.exists() and any(chroma_dir.glob("*.sqlite3"))
        if not force_rebuild and committed_ok and not work_dir.exists():
            shutil.copytree(chroma_dir, work_dir)

    chroma_client = _chroma_client(work_dir)
    chroma_collection = chroma_client.get_or_create_collection(collection_name)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    if chroma_collection.count() == 0 or force_rebuild:
        if force_rebuild and chroma_collection.count() > 0:
            chroma_client.delete_collection(collection_name)
            chroma_collection = chroma_client.get_or_create_collection(collection_name)
            vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
            storage_context = StorageContext.from_defaults(vector_store=vector_store)

        _ensure_nltk()  # SentenceSplitter tokenization needs NLTK data present
        documents = load_pdfs(papers_dir)

        splitter = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        nodes = splitter.get_nodes_from_documents(documents)

        # Start empty, then insert in batches so we never embed the whole
        # corpus at once (this is what used to blow the memory budget).
        index = VectorStoreIndex(nodes=[], storage_context=storage_context)
        for start in range(0, len(nodes), INSERT_BATCH_SIZE):
            index.insert_nodes(nodes[start:start + INSERT_BATCH_SIZE])
    else:
        index = VectorStoreIndex.from_vector_store(vector_store, storage_context=storage_context)

    return index, chroma_collection


def query(index: VectorStoreIndex, question: str, top_k: int = 5):
    """Run a RAG query, returns a LlamaIndex Response obj"""
    engine = index.as_query_engine(similarity_top_k=top_k)
    return engine.query(question)


if __name__ == "__main__":
    # Offline index builder — run this locally to (re)generate chroma_db/,
    # which is then committed so the deployed app never rebuilds on restart.
    #   python rag/pipeline.py
    os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
    print("Loading embedding model…")
    Settings.embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL_NAME)
    ensure_papers()
    print("Building index (batched)…")
    _, collection = build_or_load_index(force_rebuild=True, in_place=True)
    print(f"Done. {collection.count()} chunks indexed into {CHROMA_DIR}")
