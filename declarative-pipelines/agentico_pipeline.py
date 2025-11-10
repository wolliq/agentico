# Databricks notebook source
# MAGIC %md
# MAGIC # Agentico Full Agent Pipeline
# MAGIC
# MAGIC This notebook mirrors the Streamlit application's agentic workflow (minus
# MAGIC the UI) so it can run inside the Databricks declarative pipeline. For each
# MAGIC scheduled run it executes the multi-step LangGraph agent for three Antibes
# MAGIC questions and materializes the answers, plans, and citations in a Delta
# MAGIC Live Table named `agentico_cli_runs`.

# COMMAND ----------

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import dlt
import numpy as np
import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from langgraph.graph import END, StateGraph
from pydantic import BaseModel
from pyspark.sql import Row

try:  # pragma: no cover
    import faiss  # type: ignore
except Exception:  # noqa: BLE001
    faiss = None


# How to get your Databricks token: https://docs.databricks.com/en/dev-tools/auth/pat.html
DATABRICKS_TOKEN = os.environ.get('DATABRICKS_TOKEN')

# COMMAND ----------

def _fm_base_url() -> str:
    return spark.conf.get("agentico.fm_base", "https://foundation-models.api.databricks.com").rstrip("/")  # type: ignore[name-defined]


def _compose_fm_url(path: str, default_path: str) -> str:
    path = spark.conf.get(path, default_path)  # type: ignore[name-defined]
    if not path.startswith("/"):
        path = "/" + path
    return f"{_fm_base_url()}{path}"


FM_CHAT_URL = _compose_fm_url("agentico.fm_chat_path", "/api/2.0/llm/chat/completions")
FM_EMBED_URL = _compose_fm_url("agentico.fm_embed_path", "/api/2.0/llm/embeddings")


def _fm_headers() -> Dict[str, str]:
    token = (
        spark.conf.get("agentico.token", None)  # type: ignore[name-defined]
        or os.getenv("DATABRICKS_TOKEN")
        or os.getenv("DATABRICKS_API_TOKEN")
    )
    if not token:
        raise RuntimeError(
            "Provide an access token via Spark conf `agentico.token` or env var DATABRICKS_TOKEN."
        )
    return {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}


def databricks_chat(model: str, messages: List[Dict[str, str]], temperature: float = 0.2) -> str:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    max_tokens = spark.conf.get("agentico.max_tokens", None)  # type: ignore[name-defined]
    if max_tokens:
        payload["max_tokens"] = int(max_tokens)
    resp = requests.post(FM_CHAT_URL, headers=_fm_headers(), json=payload, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as exc:
        raise RuntimeError(f"Unexpected FM chat response: {data}") from exc


def databricks_embed(model: str, texts: List[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    payload = {"model": model, "input": texts}
    resp = requests.post(FM_EMBED_URL, headers=_fm_headers(), json=payload, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    vectors: List[np.ndarray] = []
    for item in data.get("data", []):
        vectors.append(np.array(item.get("embedding", []), dtype=np.float32))
    return np.vstack(vectors) if vectors else np.zeros((0, 0), dtype=np.float32)


def clean_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for s in soup(["script", "style", "noscript"]):
        s.decompose()
    text = soup.get_text(" ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> List[str]:
    words = text.split()
    chunks: List[str] = []
    i = 0
    step = max(1, chunk_size - overlap)
    while i < len(words):
        chunks.append(" ".join(words[i : i + chunk_size]))
        i += step
    return chunks


class DocChunk(BaseModel):
    url: str
    title: str
    chunk: str
    idx: int


class VectorIndex:
    def __init__(self, dim: int):
        self.dim = dim
        if faiss is not None:
            self.index = faiss.IndexFlatIP(dim)  # cosine via normalized IP
            self.matrix: Optional[np.ndarray] = None
        else:
            self.index = None
            self.matrix: Optional[np.ndarray] = None
        self.meta: List[DocChunk] = []

    def add(self, vecs: np.ndarray, metas: List[DocChunk]):
        if vecs.size == 0:
            return
        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
        vecs = vecs / norms
        if self.index is not None:
            self.index.add(vecs)
        else:
            self.matrix = vecs if self.matrix is None else np.vstack([self.matrix, vecs])
        self.meta.extend(metas)

    def search(self, q: np.ndarray, k: int = 5) -> List[Tuple[float, DocChunk]]:
        if q.size == 0 or not self.meta:
            return []
        q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)
        if self.index is not None:
            D, I = self.index.search(q, k)
            out: List[Tuple[float, DocChunk]] = []
            for score, idx in zip(D[0], I[0]):
                if idx == -1:
                    continue
                out.append((float(score), self.meta[int(idx)]))
            return out
        if self.matrix is None:
            return []
        sims = (self.matrix @ q.T).ravel()
        idxs = np.argsort(-sims)[:k]
        return [(float(sims[i]), self.meta[i]) for i in idxs]


class AgentState(BaseModel):
    question: str
    plan: List[str] = []
    results: List[Dict[str, Any]] = []
    pages: Dict[str, str] = {}
    chunks: List[DocChunk] = []
    citations: List[str] = []
    answer: str = ""
    iter: int = 0
    reflect_again: bool = False


class AgentResult(BaseModel):
    answer: str
    sources: List[str]
    plan: List[str]
    iterations: int


def node_plan(state: AgentState, model: str) -> AgentState:
    prompt = (
        "You are a research planner. Given the user's question, craft up to 3 web "
        "search queries that will likely lead to authoritative sources. "
        "Output as a JSON list of strings only.\n\n"
        f"Question: {state.question}\n"
    )
    content = databricks_chat(
        model,
        [
            {"role": "system", "content": "Be concise and return only JSON."},
            {"role": "user", "content": prompt},
        ],
    )
    try:
        queries = json.loads(content)
        if not isinstance(queries, list):
            queries = [state.question]
    except Exception:
        queries = [state.question]
    state.plan = [q for q in queries if isinstance(q, str) and q.strip()][:3]
    if not state.plan:
        state.plan = [state.question]
    return state


def node_search(state: AgentState) -> AgentState:
    hits: List[Dict[str, Any]] = []
    with DDGS() as ddgs:
        for q in state.plan:
            for r in ddgs.text(q, region="wt-wt", safesearch="moderate", max_results=5):
                hits.append(
                    {
                        "title": r.get("title", ""),
                        "href": r.get("href", ""),
                        "body": r.get("body", ""),
                    }
                )
    seen: set[str] = set()
    dedup: List[Dict[str, Any]] = []
    for r in hits:
        href = r.get("href")
        if href and href not in seen:
            seen.add(href)
            dedup.append(r)
    state.results = dedup[:12]
    return state


def node_fetch(state: AgentState, timeout: int = 15) -> AgentState:
    pages: Dict[str, str] = {}
    for r in state.results:
        url = r.get("href")
        if not url:
            continue
        try:
            resp = requests.get(
                url,
                timeout=timeout,
                headers={"User-Agent": "Mozilla/5.0 (RAG-Agent/1.0)"},
            )
            if resp.status_code == 200 and resp.text:
                pages[url] = clean_text(resp.text)[:300_000]
        except Exception:
            continue
    state.pages = pages
    return state


def node_chunk(state: AgentState) -> AgentState:
    chunks: List[DocChunk] = []
    for url, text in state.pages.items():
        title = next((r["title"] for r in state.results if r.get("href") == url), url)
        for i, ch in enumerate(chunk_text(text)):
            if ch:
                chunks.append(DocChunk(url=url, title=title, chunk=ch, idx=i))
    state.chunks = chunks
    return state


def node_answer(state: AgentState, model: str, embed_model: str, k: int = 6) -> AgentState:
    if not state.chunks:
        state.answer = "I couldn't find enough material to answer."
        return state
    texts = [c.chunk for c in state.chunks]
    vecs = databricks_embed(embed_model, texts)
    if vecs.size == 0:
        state.answer = "Embedding model returned no vectors; cannot retrieve."
        return state
    index = VectorIndex(vecs.shape[1])
    index.add(vecs, state.chunks)
    q_vec = databricks_embed(embed_model, [state.question])
    results = index.search(q_vec, k=k)
    context_blocks: List[str] = []
    citations: List[str] = []
    for score, doc in results:
        context_blocks.append(
            f"[Source: {doc.title} | {doc.url} | score={score:.3f}]\n{doc.chunk}"
        )
        if doc.url not in citations:
            citations.append(doc.url)
    context = "\n\n".join(context_blocks)
    prompt = f"""
You are a precise researcher. Using only the CONTEXT below, write a clear, concise answer (5-10 sentences). Include inline numeric citations like [1], [2] that map to the Sources list you will print at the end.
If the context is insufficient, say so explicitly.

QUESTION:\n{state.question}

CONTEXT:\n{context}

Return strictly in this format:
ANSWER: <your answer with [n] citations>
SOURCES:\n1. <url>\n2. <url>\n...
"""
    reply = databricks_chat(
        model,
        [
            {"role": "system", "content": "Be accurate. If unsure, say you are unsure."},
            {"role": "user", "content": prompt},
        ],
    )
    state.answer = reply
    state.citations = citations
    return state


def node_reflect(state: AgentState, model: str, max_iters: int) -> AgentState:
    state.iter += 1
    if state.iter >= max_iters:
        state.reflect_again = False
        return state
    prompt = f"""
Given the QUESTION and the DRAFT ANSWER below, determine if another search pass could significantly improve accuracy or add important missing angles. Answer exactly "YES" or "NO".

QUESTION: {state.question}
DRAFT ANSWER:\n{state.answer}
"""
    verdict = databricks_chat(
        model,
        [
            {"role": "system", "content": "Answer strictly YES or NO."},
            {"role": "user", "content": prompt},
        ],
    ).strip().upper()
    state.reflect_again = verdict.startswith("Y")
    return state


def build_graph(llm_model: str, embed_model: str, max_iters: int = 2):
    graph = StateGraph(AgentState)
    graph.add_node("plan", lambda s: node_plan(s, llm_model))
    graph.add_node("search", node_search)
    graph.add_node("fetch", node_fetch)
    graph.add_node("chunk", node_chunk)
    graph.add_node("answer", lambda s: node_answer(s, llm_model, embed_model))
    graph.add_node("reflect", lambda s: node_reflect(s, llm_model, max_iters))
    graph.set_entry_point("plan")
    graph.add_edge("plan", "search")
    graph.add_edge("search", "fetch")
    graph.add_edge("fetch", "chunk")
    graph.add_edge("chunk", "answer")
    graph.add_edge("answer", "reflect")

    def route_after_reflect(s: AgentState):
        if s.reflect_again and s.iter < max_iters:
            s.plan = [s.question]
            return "search"
        return END

    graph.add_conditional_edges("reflect", route_after_reflect, {"search": "search", END: END})
    return graph.compile()


def run_agent(
    question: str,
    model: str,
    embed_model: str,
    max_iters: int,
) -> AgentResult:
    app = build_graph(model, embed_model, max_iters=max_iters)
    state = AgentState(question=question.strip())
    final_snapshot: Optional[AgentState] = None
    initial_plan: List[str] = []
    for event in app.stream(state, stream_mode="values"):
        snap = AgentState(**event)
        if not initial_plan and snap.plan:
            initial_plan = snap.plan
        final_snapshot = snap
    if final_snapshot is None:
        raise RuntimeError("The agent produced no output.")
    plan = final_snapshot.plan or initial_plan
    answer = final_snapshot.answer or "No answer generated."
    sources = final_snapshot.citations or []
    iterations = max(1, final_snapshot.iter)
    return AgentResult(answer=answer, sources=sources, plan=plan, iterations=iterations)


QUESTIONS = [
    "best restaurants in Antibes",
    "best beaches in Antibes",
    "incoming events for the week in Antibes",
]

# COMMAND ----------


@dlt.table
def agentico_cli_runs():
    model = spark.conf.get("agentico.model", "meta-llama-3-1-70b-instruct")  # type: ignore[name-defined]
    embed_model = spark.conf.get("agentico.embed_model", "bge-large-en-v1.5")  # type: ignore[name-defined]
    max_iters = int(spark.conf.get("agentico.max_iters", "2"))  # type: ignore[name-defined]
    rows = []
    for question in QUESTIONS:
        result = run_agent(
            question=question,
            model=model,
            embed_model=embed_model,
            max_iters=max_iters,
        )
        rows.append(
            Row(
                question=question,
                answer=result.answer,
                plan=result.plan,
                sources=result.sources,
                iterations=result.iterations,
                executed_at=datetime.now(timezone.utc),
            )
        )
    return spark.createDataFrame(rows)  # type: ignore[name-defined]
