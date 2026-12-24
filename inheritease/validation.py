"""Deterministic legal and consistency checks.

These run in plain Python (no LLM) so they cannot be talked out of a rule.
Each function returns a list of human-readable problems; an empty list means
the data passed.
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List

from .schema import SUPPORTED_RELIGIONS, ClauseSet, WillData


def same_person(a: str | None, b: str | None) -> bool:
    return bool(a and b) and a.strip().casefold() == b.strip().casefold()


def _names(items: Iterable) -> List[str]:
    return [i.name for i in items]


def religion_in_scope(religion: str | None) -> bool:
    return bool(religion) and any(r in religion.casefold() for r in SUPPORTED_RELIGIONS)


# ---- per-stage checks ------------------------------------------------------

def check_personal(w: WillData) -> List[str]:
    issues = []
    if w.testator_age is not None and w.testator_age < 18:
        issues.append(
            "A person must be at least 18 to make a will (Indian Succession Act 1925, section 59)."
        )
    return issues


def check_family(w: WillData) -> List[str]:
    issues = []
    if w.family_type == "single_parent" and not any(
        m.relationship.casefold() in {"son", "daughter", "child"} or "child" in m.relationship.casefold()
        for m in w.family_members
    ):
        issues.append("For a single-parent family I need at least one child listed.")
    return issues


def check_assets(w: WillData) -> List[str]:
    return []


def check_beneficiaries(w: WillData) -> List[str]:
    issues = []
    names = [n.casefold() for n in _names(w.beneficiaries)]
    if len(names) != len(set(names)):
        issues.append("Two beneficiaries have the same name. Please make each name distinct.")
    for b in w.beneficiaries:
        if same_person(b.name, w.testator_name):
            issues.append("You cannot be a beneficiary of your own will.")
    for a in w.specific_assets:
        if not any(same_person(a.specific_beneficiary, b.name) for b in w.beneficiaries):
            issues.append(
                f"'{a.description}' is left to {a.specific_beneficiary}, who is not in the beneficiary list."
            )
    shares = [b.share_percent for b in w.beneficiaries]
    if w.beneficiaries and all(s is not None for s in shares):
        total = sum(shares)
        # If every asset goes to a named person, shares of 0% are acceptable.
        all_specific = bool(w.assets) and not w.general_assets
        if abs(total - 100) > 0.01 and not (all_specific and total == 0):
            issues.append(f"The shares add up to {total:g}%, but they must add up to exactly 100%.")
    return issues


def check_executor(w: WillData) -> List[str]:
    issues = []
    if same_person(w.executor_name, w.testator_name):
        issues.append("The executor acts after your death, so it must be someone other than you.")
    if w.executor_name and same_person(w.executor_name, w.alternate_executor_name):
        issues.append("The alternate executor must be a different person from the main executor.")
    for b in w.minor_beneficiaries:
        if same_person(b.name, w.executor_name):
            issues.append(f"{b.name} is a minor and cannot act as executor. Please name an adult.")
    return issues


def check_witnesses(w: WillData) -> List[str]:
    issues = []
    names = [n.casefold() for n in _names(w.witnesses)]
    if len(names) != len(set(names)):
        issues.append("The two witnesses must be different people.")
    for wit in w.witnesses:
        if any(same_person(wit.name, b.name) for b in w.beneficiaries):
            issues.append(
                f"{wit.name} is a beneficiary. Witnesses should have no interest in the will, "
                "otherwise it is open to challenge, so please choose someone else."
            )
        if same_person(wit.name, w.testator_name):
            issues.append("You cannot witness your own will.")
    return issues


def check_wishes(w: WillData) -> List[str]:
    issues = []
    for b in w.minor_beneficiaries:
        if same_person(b.name, w.minor_guardian):
            issues.append("The guardian must be an adult, not one of the minor beneficiaries.")
    return issues


STAGE_CHECKS = {
    "personal_details": check_personal,
    "family_details": check_family,
    "assets": check_assets,
    "beneficiaries": check_beneficiaries,
    "executor": check_executor,
    "witnesses": check_witnesses,
    "special_wishes": check_wishes,
}


def check_complete(w: WillData) -> List[str]:
    """Full validation used at the confirmation table (the user may have edited anything)."""
    issues: List[str] = []
    required = {
        "Your full name": w.testator_name,
        "Your age": w.testator_age,
        "Your address": w.testator_address,
        "Religion": w.religion,
        "Family type": w.family_type,
        "Executor": w.executor_name,
    }
    issues += [f"{label} is missing." for label, v in required.items() if v in (None, "")]
    if w.religion and not religion_in_scope(w.religion):
        issues.append("InheritEase currently supports Hindu, Buddhist, Jain and Sikh testators only.")
    if not w.assets:
        issues.append("At least one asset is required.")
    if not w.beneficiaries:
        issues.append("At least one beneficiary is required.")
    if any(b.share_percent is None for b in w.beneficiaries):
        issues.append("Every beneficiary needs a share percentage (use 0 if they only receive a specific asset).")
    if any(b.age is None for b in w.beneficiaries):
        issues.append("Every beneficiary needs an age, so that minors can be protected.")
    if len(w.witnesses) != 2:
        issues.append("Exactly two witnesses are required (Indian Succession Act 1925, section 63).")
    if w.minor_beneficiaries and not w.minor_guardian:
        issues.append("A guardian is required because at least one beneficiary is under 18.")
    for check in STAGE_CHECKS.values():
        issues += check(w)
    return list(dict.fromkeys(issues))


# ---- clause safeguards -------------------------------------------------------

PLACEHOLDER = re.compile(r"\{[a-z_]+\}|\[[A-Z][A-Za-z _]*\]|_{4,}")


def required_clause_ids(w: WillData) -> List[str]:
    ids = ["CL-DECLARATION", "CL-REVOCATION"]
    if w.family_type == "huf":
        ids.append("CL-HUF-SHARE")
    ids.append("CL-EXECUTOR")
    if w.specific_assets:
        ids.append("CL-SPECIFIC-BEQUEST")
    if w.general_assets:
        ids.append("CL-GENERAL-BEQUEST")
    ids.append("CL-RESIDUARY")
    if w.minor_beneficiaries:
        ids += ["CL-GUARDIAN", "CL-MINOR-TRUST"]
    if w.special_wishes:
        ids.append("CL-SPECIAL-WISHES")
    ids.append("CL-ATTESTATION")
    return ids


def check_clauses(clause_set: ClauseSet, w: WillData, retrieved: List[Dict]) -> List[str]:
    """Safeguard 1 (retrieval grounding) + factual checks on drafted clauses.

    Safeguard 2 (schema validation) has already happened when `clause_set`
    was parsed into the `ClauseSet` model.
    """
    issues: List[str] = []
    clause_ids = {d["id"] for d in retrieved if d["kind"] == "clause"}
    section_ids = {d["id"] for d in retrieved if d["kind"] == "statute"}

    seen = [c.clause_id for c in clause_set.clauses]
    for c in clause_set.clauses:
        if c.clause_id not in clause_ids:
            issues.append(f"Clause '{c.clause_id}' is not grounded in a retrieved library clause.")
        for ref in c.legal_basis:
            if ref not in section_ids:
                issues.append(f"Clause '{c.clause_id}' cites '{ref}', which was not retrieved.")
        if PLACEHOLDER.search(c.text):
            issues.append(f"Clause '{c.clause_id}' still contains an unfilled placeholder.")
    if len(seen) != len(set(seen)):
        issues.append("A clause ID is used more than once.")
    for rid in required_clause_ids(w):
        if rid not in seen:
            issues.append(f"Required clause '{rid}' is missing.")

    text = " ".join(c.text for c in clause_set.clauses).casefold()

    def mentioned(name: str | None) -> bool:
        return not name or name.casefold() in text

    must_appear = [w.testator_name, w.executor_name, w.minor_guardian if w.minor_beneficiaries else None]
    must_appear += [b.name for b in w.beneficiaries]
    for name in must_appear:
        if not mentioned(name):
            issues.append(f"The clauses never mention {name}.")
    by_id = {c.clause_id: c.text for c in clause_set.clauses}
    general = by_id.get("CL-GENERAL-BEQUEST", "")
    if w.general_assets and general:
        # Each beneficiary's share must directly follow their name, before the next beneficiary's name.
        low = general.casefold()
        starts = sorted(low.find(b.name.casefold()) for b in w.beneficiaries if b.name.casefold() in low)
        for b in w.beneficiaries:
            if not b.share_percent:
                continue
            at = low.find(b.name.casefold())
            nxt = min([i for i in starts if i > at], default=len(low))
            segment = low[at:nxt] if at >= 0 else ""
            if not re.search(rf"(?<![\d.]){re.escape(f'{b.share_percent:g}')}\s*(%|per ?cent)", segment):
                issues.append(f"The general bequest does not state {b.name}'s share of {b.share_percent:g}%.")
    return list(dict.fromkeys(issues))
