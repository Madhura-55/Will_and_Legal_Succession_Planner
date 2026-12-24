"""Local retrieval over the curated clause library and statute summaries.

A BM25 keyword index (rank-bm25) wrapped as a LangChain retriever. It needs no
embedding model or external service, so it runs free and fast on a small host.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from rank_bm25 import BM25Okapi

from .schema import WillData
from .validation import required_clause_ids

KNOWLEDGE_DIR = Path(__file__).parent / "knowledge"
_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> List[str]:
    return _TOKEN.findall(text.lower())


@lru_cache(maxsize=1)
def load_clauses() -> Dict[str, Dict]:
    return {c["id"]: c for c in json.loads((KNOWLEDGE_DIR / "clauses.json").read_text("utf-8"))}


@lru_cache(maxsize=1)
def load_statutes() -> Dict[str, Dict]:
    return {s["id"]: s for s in json.loads((KNOWLEDGE_DIR / "statutes.json").read_text("utf-8"))}


@lru_cache(maxsize=1)
def _documents() -> List[Document]:
    docs = []
    for c in load_clauses().values():
        docs.append(Document(
            page_content=f"{c['title']}. {c['template']} {c['topics']}",
            metadata={"id": c["id"], "kind": "clause", "title": c["title"], "text": c["template"],
                      "source": "InheritEase clause library", "basis": c["basis"]},
        ))
    for s in load_statutes().values():
        docs.append(Document(
            page_content=f"{s['title']}. {s['text']} {s['topics']}",
            metadata={"id": s["id"], "kind": "statute", "title": s["title"], "text": s["text"],
                      "source": f"{s['act']}, section {s['section']}"},
        ))
    return docs


class LegalRetriever(BaseRetriever):
    """BM25 retriever over clauses and statute sections."""

    k: int = 4

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun | None = None
    ) -> List[Document]:
        docs = _documents()
        scores = _bm25().get_scores(_tokens(query))
        ranked = sorted(zip(scores, range(len(docs))), reverse=True)
        return [docs[i] for score, i in ranked[: self.k] if score > 0]


@lru_cache(maxsize=1)
def _bm25() -> BM25Okapi:
    return BM25Okapi([_tokens(d.page_content) for d in _documents()])


def build_queries(w: WillData) -> List[str]:
    """Turn the facts of this will into retrieval queries."""
    queries = [
        "opening declaration testator sound mind free will capacity",
        "revoke earlier wills codicils",
        "appoint executor alternate executor administer estate",
        "residuary clause rest and residue of property",
        "signature attestation two witnesses",
        "hindu will testamentary succession dispose property",
    ]
    if w.family_type == "huf":
        queries.append("hindu undivided family karta coparcener undivided share coparcenary property")
    if w.family_type == "single_parent" or w.minor_beneficiaries:
        queries.append("guardian for minor children single parent testamentary guardian")
        queries.append("minor beneficiary share held until age 18")
    if w.family_type == "nuclear":
        queries.append("distribution of estate to spouse and children in shares")
    if w.specific_assets:
        queries.append("specific bequest of a particular asset to one named person")
    if w.general_assets:
        queries.append("general bequest distribution shares percentage beneficiaries")
    if w.special_wishes:
        queries.append("special wishes funeral last rites charity")
    if any(a.category == "jewellery" for a in w.assets):
        queries.append("jewellery stridhan woman absolute owner")
    return queries


def retrieve_for_will(w: WillData) -> List[Dict]:
    """Safeguard 1: gather the only material the drafting step may rely on.

    Runs one BM25 query per relevant topic, then follows each retrieved
    clause's statutory basis so every clause arrives with its supporting
    sections. Returns plain dicts so the result can live in graph state.
    """
    retriever = LegalRetriever()
    found: Dict[str, Dict] = {}

    def add(meta: Dict, query: str):
        found.setdefault(meta["id"], {**meta, "matched_query": query})

    for q in build_queries(w):
        for doc in retriever.invoke(q):
            add(doc.metadata, q)

    by_id = {d.metadata["id"]: d.metadata for d in _documents()}
    # Clauses this will structurally needs must be present even if keyword scoring missed one.
    for cid in required_clause_ids(w):
        add(by_id[cid], "required for this will")
    for meta in list(found.values()):
        for ref in meta.get("basis", []):
            add(by_id[ref], f"statutory basis of {meta['id']}")

    order = list(load_clauses()) + list(load_statutes())
    return sorted(found.values(), key=lambda m: order.index(m["id"]))
