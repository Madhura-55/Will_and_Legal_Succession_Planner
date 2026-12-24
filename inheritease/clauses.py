"""Clause extraction workflow: draft will clauses from retrieved library material.

The LLM adapts retrieved clause templates to the facts of the will. Its output
must pass schema validation and grounding checks (see `validation.check_clauses`).
`render_template_clauses` is the deterministic fallback that fills the same
templates in plain Python, so a will can always be produced.
"""
from __future__ import annotations

import json
from typing import Dict, List

from .retrieval import load_clauses
from .schema import ASSET_CATEGORY_LABELS, Asset, ClauseSet, DraftClause, WillData
from .validation import required_clause_ids

DRAFT_SYSTEM = """You are a careful legal drafting assistant for wills made by Hindus in India.
You draft clauses ONLY by adapting the library clause templates you are given, and you cite ONLY the
statute sections you are given. You never invent facts, people, assets, shares or legal provisions."""


def describe_asset(a: Asset) -> str:
    text = a.description
    if a.identifier:
        text += f" ({a.identifier})"
    return text


def _join(items: List[str]) -> str:
    items = [i for i in items if i]
    if len(items) <= 1:
        return "".join(items)
    return "; ".join(f"({chr(97 + i)}) {item}" for i, item in enumerate(items))


def _and(names: List[str]) -> str:
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def residuary_text(w: WillData) -> str:
    if w.residuary_beneficiary:
        return f"{w.residuary_beneficiary} absolutely"
    sharers = [b for b in w.beneficiaries if b.share_percent]
    if len(sharers) == 1:
        return f"{sharers[0].name} absolutely"
    if sharers:
        return "the following persons in the shares stated: " + _join(
            [f"{b.name} ({b.relationship}), {b.share_percent:g}%" for b in sharers]
        )
    return _and([b.name for b in w.beneficiaries]) + " in equal shares"


def template_context(w: WillData) -> Dict[str, str]:
    minors = w.minor_beneficiaries
    witnesses = [x.name for x in w.witnesses] + ["", ""]
    huf_assets = [describe_asset(a) for a in w.assets if a.ownership == "huf_share"]
    return {
        "testator_name": w.testator_name or "",
        "testator_age": str(w.testator_age or ""),
        "testator_address": w.testator_address or "",
        "religion": (w.religion or "").title(),
        "karta_status": "the Karta" if w.is_karta else "a coparcener",
        "huf_name_part": f" known as {w.huf_name}" if w.huf_name else " of which I am a member",
        "huf_assets": _join(huf_assets) or "my undivided share in all property of the said family",
        "executor_name": w.executor_name or "",
        "executor_relationship_part": f", my {w.executor_relationship}," if w.executor_relationship else "",
        "alternate_part": (
            f" If {w.executor_name} is unable or unwilling to act, I appoint "
            f"{w.alternate_executor_name} as Executor in their place."
            if w.alternate_executor_name else ""
        ),
        "specific_bequests": _join(
            [f"{describe_asset(a)} to {a.specific_beneficiary}" for a in w.specific_assets]
        ),
        "general_assets": _join([describe_asset(a) for a in w.general_assets]),
        "share_list": _join(
            [f"{b.name} ({b.relationship}), {b.share_percent:g}%" for b in w.beneficiaries if b.share_percent]
        ),
        "residuary_text": residuary_text(w),
        "minor_guardian": w.minor_guardian or "",
        "minor_children_word": "children" if len(minors) > 1 else "child",
        "minor_names": _and([b.name for b in minors]),
        "minor_verb": "are" if len(minors) > 1 else "is",
        "special_wishes": (w.special_wishes or "").rstrip(".") + ".",
        "witness_1": witnesses[0],
        "witness_2": witnesses[1],
    }


def render_template_clauses(w: WillData) -> ClauseSet:
    """Deterministic fallback: fill the library templates directly."""
    library = load_clauses()
    ctx = template_context(w)
    clauses = []
    for cid in required_clause_ids(w):
        c = library[cid]
        clauses.append(DraftClause(
            clause_id=cid, heading=c["title"], text=c["template"].format(**ctx), legal_basis=c["basis"],
        ))
    return ClauseSet(clauses=clauses)


def drafting_task(w: WillData, retrieved: List[Dict], previous_errors: List[str] | None = None) -> str:
    clause_docs = [
        {"clause_id": d["id"], "heading": d["title"], "template": d["text"], "statutory_basis": d["basis"]}
        for d in retrieved if d["kind"] == "clause"
    ]
    statute_docs = [
        {"id": d["id"], "source": d["source"], "summary": d["text"]}
        for d in retrieved if d["kind"] == "statute"
    ]
    facts = w.model_dump(exclude={"assets_done", "wishes_done", "family_done"})
    for a in facts["assets"]:
        a["category"] = ASSET_CATEGORY_LABELS.get(a["category"], a["category"])
    parts = [
        "FACTS OF THE WILL (the only facts you may use):",
        json.dumps(facts, indent=1, ensure_ascii=False),
        "\nRETRIEVED LIBRARY CLAUSES (the only clauses you may use):",
        json.dumps(clause_docs, indent=1, ensure_ascii=False),
        "\nRETRIEVED STATUTE SECTIONS (the only legal_basis IDs you may cite):",
        json.dumps(statute_docs, indent=1, ensure_ascii=False),
        "\nTASK: Return exactly one clause for each of these clause_ids, in this order: "
        + ", ".join(required_clause_ids(w)) + ".",
        "For each clause: keep the template's legal meaning, replace every {placeholder} with the facts, "
        "write in the first person, and leave no braces, brackets or blanks. "
        "Use every person's name exactly as given. "
        "In CL-GENERAL-BEQUEST write each beneficiary as their name followed by their share, "
        "for example 'Asha Rao (wife), 60%'. "
        "Assets with a specific_beneficiary belong only in CL-SPECIFIC-BEQUEST. "
        "If residuary_beneficiary is empty, the residue goes to the beneficiaries in their stated shares.",
    ]
    if previous_errors:
        parts.append("\nYour previous attempt was rejected. Fix these problems:\n"
                     + "\n".join(f"- {e}" for e in previous_errors))
    return "\n".join(parts)
