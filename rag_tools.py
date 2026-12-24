import asyncio
import logging
import os
from typing import List

import requests
from dotenv import load_dotenv
from livekit.agents.llm import function_tool

load_dotenv(".env")

logger = logging.getLogger("1f-backend")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL", "http://203.0.113.10:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "1f-kb")

_genai_client = None


def _get_genai_client():
    global _genai_client
    if _genai_client:
        return _genai_client
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is required for KB")
    import google.genai as genai

    _genai_client = genai.Client(api_key=GEMINI_API_KEY)
    return _genai_client


def _get_query_embedding(text: str) -> List[float]:
    client = _get_genai_client()
    result = client.models.embed_content(
        model="text-embedding-004",
        contents=text,
    )
    if isinstance(result, dict) and result.get("embedding"):
        return result["embedding"]
    embedding = getattr(result, "embedding", None)
    if embedding is not None:
        return embedding
    embeddings = getattr(result, "embeddings", None) or []
    if embeddings:
        first = embeddings[0]
        if isinstance(first, dict) and first.get("values"):
            return first["values"]
        if hasattr(first, "values"):
            return first.values
    raise RuntimeError("Gemini embed_content response missing embedding.")


async def kb_enrich(
    user_text: str,
    top_k: int = 5,
    min_tokens: int = 1,
    score_threshold: float = 0.5,
) -> str:
    if not user_text or len(user_text.split()) < min_tokens:
        return ""
    try:
        query_vec = await asyncio.to_thread(_get_query_embedding, user_text)
    except Exception as exc:
        logger.warning("[KB] Embedding failed: %s", exc)
        return ""

    search_url = f"{QDRANT_URL}/collections/{QDRANT_COLLECTION}/points/search"
    payload = {"vector": query_vec, "limit": top_k, "with_payload": True, "with_vector": False}
    try:
        response = await asyncio.to_thread(
            requests.post,
            search_url,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=15,
        )
    except Exception as exc:
        logger.warning("[KB] Qdrant request failed: %s", exc)
        return ""

    if response.status_code != 200:
        logger.warning("[KB] Qdrant error: %s", response.status_code)
        return ""
    results = response.json().get("result", [])
    if not results:
        return ""
    top_score = results[0].get("score")
    if top_score is None or top_score < score_threshold:
        return ""

    snippets: List[str] = []
    for item in results:
        payload = item.get("payload", {}) or {}
        title = (payload.get("title") or "").strip()
        desc = (payload.get("description") or "").strip()
        if title and desc:
            snippets.append(f"{title}\n\n{desc}")
        elif title:
            snippets.append(title)
        elif desc:
            snippets.append(desc)

    return "\n---\n".join(snippets[:top_k]) if snippets else ""


@function_tool()
async def search_knowledge_base(query: str) -> str:
    logger.info("[KB] start query=%s", query)
    if not GEMINI_API_KEY:
        logger.warning("[KB] Missing GEMINI_API_KEY")
        return "Knowledge base is not configured."
    result = await kb_enrich(query)
    if not result:
        logger.info("[KB] no result for query=%s", query)
        return "No relevant information found. Please try rephrasing your question."
    logger.info("[KB] result length=%s chars", len(result))
    return result
