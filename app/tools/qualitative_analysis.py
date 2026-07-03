"""
QualitativeAnalysisTool
=========================
A LangChain tool that performs Retrieval-Augmented Generation (RAG) over 2-3
past TCS earnings call transcripts to surface recurring themes, management
sentiment, forward-looking statements, risks, and opportunities.

Pipeline: load transcripts -> chunk -> embed (Google Gemini) -> persist in ChromaDB
-> semantic retrieval -> LLM synthesis -> strict JSON.
"""

import json
import logging
import os
from typing import Any, Dict, List

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings
from app.core.exceptions import DataSourceNotFoundError, LLMGenerationError, VectorStoreError
from app.prompts.qualitative_prompt import QUALITATIVE_PROMPT
from app.utils.json_utils import safe_json_loads

logger = logging.getLogger(__name__)

_embedding_model = GoogleGenerativeAIEmbeddings(model=settings.GEMINI_EMBEDDING_MODEL)
_synthesis_llm = ChatGoogleGenerativeAI(
    model=settings.GEMINI_EXTRACTION_MODEL,
    temperature=settings.LLM_TEMPERATURE_EXTRACTION,
    timeout=settings.LLM_REQUEST_TIMEOUT_SECONDS,
    max_retries=settings.LLM_MAX_RETRIES,
)


def _load_transcripts() -> List[str]:
    """Load all PDF/TXT transcripts from the configured transcripts directory."""
    transcripts_dir = settings.TRANSCRIPTS_DIR
    if not os.path.exists(transcripts_dir):
        raise DataSourceNotFoundError(f"Transcript directory not found: '{transcripts_dir}'.")

    files = [
        f for f in os.listdir(transcripts_dir)
        if f.lower().endswith(".pdf") or f.lower().endswith(".txt")
    ]

    if not files:
        raise DataSourceNotFoundError(
            f"No transcripts found in '{transcripts_dir}'. Add 2-3 earnings call transcripts."
        )

    texts: List[str] = []
    for f in files:
        full_path = os.path.join(transcripts_dir, f)
        try:
            if f.lower().endswith(".pdf"):
                loader = PyPDFLoader(full_path)
            else:
                loader = TextLoader(full_path, encoding="utf-8")
            pages = loader.load()
            texts.append("\n\n".join(p.page_content for p in pages))
        except Exception as exc:
            logger.warning("Skipping unreadable transcript '%s': %s", f, exc)

    if not texts:
        raise DataSourceNotFoundError("Transcript files were found but none could be read.")

    logger.info("Loaded %d transcript document(s).", len(texts))
    return texts


def _build_vectorstore(force_rebuild: bool = False) -> Chroma:
    """Build (or load a cached) Chroma vector store over transcript chunks."""
    persist_dir = settings.VECTORSTORE_DIR

    if os.path.exists(persist_dir) and os.listdir(persist_dir) and not force_rebuild:
        try:
            logger.info("Loading existing Chroma vector store from '%s'.", persist_dir)
            return Chroma(
                collection_name=settings.CHROMA_COLLECTION_NAME,
                embedding_function=_embedding_model,
                persist_directory=persist_dir,
            )
        except Exception as exc:
            logger.warning("Failed to load existing vector store, rebuilding: %s", exc)

    os.makedirs(persist_dir, exist_ok=True)
    texts = _load_transcripts()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.RAG_CHUNK_SIZE,
        chunk_overlap=settings.RAG_CHUNK_OVERLAP,
    )

    chunks: List[str] = []
    for text in texts:
        chunks.extend(splitter.split_text(text))

    if not chunks:
        raise VectorStoreError("No text chunks were produced from the transcripts.")

    try:
        vectorstore = Chroma.from_texts(
            texts=chunks,
            embedding=_embedding_model,
            collection_name=settings.CHROMA_COLLECTION_NAME,
            persist_directory=persist_dir,
        )
    except Exception as exc:
        raise VectorStoreError(f"Failed to build the Chroma vector store: {exc}") from exc

    logger.info("Built new Chroma vector store with %d chunks.", len(chunks))
    return vectorstore


def run_rag_analysis(query: str = "summarize management commentary and outlook") -> Dict[str, Any]:
    """Retrieve transcript chunks relevant to `query` and synthesize structured insights."""
    vectorstore = _build_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": settings.RAG_TOP_K})

    try:
        docs = retriever.invoke(query)
    except Exception as exc:
        raise VectorStoreError(f"Retrieval from the vector store failed: {exc}") from exc

    context = "\n\n---\n\n".join(d.page_content for d in docs)
    if not context.strip():
        context = "(No relevant transcript excerpts were retrieved.)"

    messages = QUALITATIVE_PROMPT.format_messages(context=context)

    try:
        response = _synthesis_llm.invoke(messages)
    except Exception as exc:
        raise LLMGenerationError(f"LLM call failed during qualitative synthesis: {exc}") from exc

    raw = (response.content or "").strip()

    try:
        parsed = safe_json_loads(raw, expect="object")
    except (json.JSONDecodeError, ValueError) as exc:
        logger.error("Could not parse qualitative analysis JSON: %s", exc)
        parsed = {}

    parsed.setdefault("themes", [])
    parsed.setdefault("management_sentiment", {})
    parsed["management_sentiment"].setdefault("overall_tone", "neutral")
    parsed["management_sentiment"].setdefault("evidence", [])
    parsed.setdefault("forward_looking_statements", [])
    parsed.setdefault("opportunities", [])
    parsed.setdefault("risks", [])

    return parsed


@tool("QualitativeAnalysisTool")
def qualitative_analysis_tool() -> str:
    """
    Run semantic search + synthesis (RAG) over earnings call transcripts and
    return a JSON string with recurring themes, management sentiment,
    forward-looking statements, risks, and opportunities.
    """
    result = run_rag_analysis()
    return json.dumps(result, ensure_ascii=False)
