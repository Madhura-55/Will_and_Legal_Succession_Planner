"""The InheritEase LangGraph.

One node per interview stage. Every node reads the shared `WillState`, asks its
question through `interrupt()`, has the LLM extract the answer into that
stage's Pydantic schema, validates it, and writes a new state object. The
checkpointer keeps a snapshot of the state after every step, so the full
history of the conversation's state is inspectable.

    personal_details -> family_type -> family_nuclear | family_huf | family_single_parent
      -> assets -> beneficiaries -> executor -> witnesses -> special_wishes
      -> retrieve_clauses -> draft_clauses -> validate_clauses
      -> confirm (user confirmation table) -> generate_documents
"""
from __future__ import annotations

import json
import operator
import re
import time
from typing import Annotated, Any, Callable, Dict, List, Optional, Type, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, ValidationError

from . import documents
from .clauses import DRAFT_SYSTEM, drafting_task, render_template_clauses
from .llm import get_llm, raw_json_call, structured_call
from .retrieval import retrieve_for_will
from .schema import (
    FAMILY_TYPE_LABELS, AssetsExtract, BeneficiariesExtract, ClauseSet, ExecutorExtract,
    FamilyExtract, FamilyTypeExtract, PersonalExtract, WillData, WishesExtract, WitnessesExtract,
)
from .validation import STAGE_CHECKS, check_clauses, check_complete, religion_in_scope

MAX_DRAFT_ATTEMPTS = 2

# Stages as shown to the user (the three family nodes share one visible stage).
STAGE_LABELS = [
    ("personal_details", "Personal details"),
    ("family_type", "Family structure"),
    ("family_details", "Family members"),
    ("assets", "Assets"),
    ("beneficiaries", "Beneficiaries"),
    ("executor", "Executor"),
    ("witnesses", "Witnesses"),
    ("special_wishes", "Special wishes"),
    ("confirm", "Review and confirm"),
    ("documents", "Documents"),
]


class WillState(TypedDict, total=False):
    """The state object carried through every node of the graph."""

    stage: str                                        # current visible stage
    will: Dict[str, Any]                              # WillData, as plain JSON
    messages: Annotated[List[Dict[str, str]], operator.add]   # chat transcript
    issues: List[str]                                 # problems the user must fix
    ack: str                                          # what was understood from the last answer
    out_of_scope: bool
    retrieved: List[Dict[str, Any]]                   # grounding material (safeguard 1)
    draft_raw: Optional[Dict[str, Any]]               # unvalidated LLM clause output
    draft_attempts: int
    clause_errors: List[str]
    clauses: List[Dict[str, Any]]                     # validated clauses (safeguard 2)
    clause_source: str                                # "llm" or "template"
    confirmed: bool
    redrafted: bool                                   # user edited the table, clauses were re-drafted
    documents: Dict[str, bytes]
    generation_seconds: float


EXTRACT_SYSTEM = """You extract facts from one chat answer given by a person in India who is making a will.
Extract only what the user actually states. Use null for anything not stated. Never guess or invent.
Write names in normal capitalisation. Ages are whole numbers of years. Money is in Indian rupees as a
plain number (1 lakh = 100000, 1 crore = 10000000). If the user corrects earlier data, apply the correction."""

_NO = re.compile(r"^\s*(no|nope|nah|none|nothing|no more|that'?s all|that is all|done|nothing else|no thanks?)\b[\s.!]*$", re.I)


def _missing_personal(w: WillData) -> List[str]:
    fields = {"your full name": w.testator_name, "your age": w.testator_age,
              "your residential address": w.testator_address, "your religion": w.religion}
    return [k for k, v in fields.items() if v in (None, "")]


def _missing_family(w: WillData) -> List[str]:
    missing = []
    if w.family_type == "huf" and w.is_karta is None:
        missing.append("whether you are the Karta or a coparcener of the HUF")
    if w.family_type == "single_parent":
        children = [m for m in w.family_members if m.relationship.casefold() in ("son", "daughter", "child")]
        if not children:
            missing.append("the names and ages of your children")
        elif any(m.age is None for m in children):
            missing.append("the age of each child")
    elif not w.family_members and not w.family_done:
        missing.append("your spouse and children (or say you have none)")
    return missing


def _missing_assets(w: WillData) -> List[str]:
    if not w.assets:
        return ["at least one asset"]
    return [] if w.assets_done else ["confirmation that the asset list is complete"]


def _missing_beneficiaries(w: WillData) -> List[str]:
    if not w.beneficiaries:
        return ["who should inherit"]
    missing = []
    no_age = [b.name for b in w.beneficiaries if b.age is None]
    no_share = [b.name for b in w.beneficiaries if b.share_percent is None]
    if no_age:
        missing.append("the age of " + ", ".join(no_age))
    if no_share:
        missing.append("the percentage share of " + ", ".join(no_share))
    return missing


def _missing_executor(w: WillData) -> List[str]:
    return [] if w.executor_name else ["the name of your executor"]


def _missing_witnesses(w: WillData) -> List[str]:
    n = len(w.witnesses)
    if n == 2:
        return []
    return ["the names of two adult witnesses"] if n == 0 else (
        ["one more witness"] if n == 1 else ["exactly two witnesses (you gave more than two)"])


def _missing_wishes(w: WillData) -> List[str]:
    missing = []
    if w.minor_beneficiaries and not w.minor_guardian:
        names = ", ".join(b.name for b in w.minor_beneficiaries)
        missing.append(f"an adult guardian for {names}, who is under 18")
    if not w.wishes_done:
        missing.append("your answer on the residue and any special wishes")
    return missing


# ---- questions ---------------------------------------------------------------

def _q_personal(w: WillData) -> str:
    return ("To begin, please tell me your **full name, age, residential address and religion**. "
            "You can answer in one message.")


def _q_family_type(w: WillData) -> str:
    return ("Which of these best describes your family?\n\n"
            "1. **Nuclear family** - you, your spouse and your children\n"
            "2. **Hindu Undivided Family (HUF)** - a joint family with ancestral property, a Karta and coparceners\n"
            "3. **Single-parent family** - you are raising your children on your own\n\n"
            "Reply with 1, 2 or 3, or describe it in your own words.")


def _q_family_nuclear(w: WillData) -> str:
    return ("Please tell me about your immediate family: your **spouse's name**, and the "
            "**names and ages of your children**. If you have none, just say so.")


def _q_family_huf(w: WillData) -> str:
    return ("About your HUF: are you the **Karta** or a **coparcener**? What is the HUF's name, if it has one? "
            "Please also give your **spouse's name** and the **names and ages of your children**.")


def _q_family_single(w: WillData) -> str:
    return "Please give me the **names and ages of your children**."


def _q_assets(w: WillData) -> str:
    if w.assets:
        return "Is there **anything to add or correct** in your assets? Reply **no** to continue."
    extra = (" Because you are part of an HUF, please also say for each item whether it is "
             "**self-acquired** or your **share of HUF property**.") if w.family_type == "huf" else ""
    return ("Now your assets. Please list what you own: property, bank accounts, investments, jewellery, "
            "vehicles and so on. For each, a short description, any identifying number, and an approximate "
            "value help." + extra)


def _q_beneficiaries(w: WillData) -> str:
    family = ", ".join(f"{m.name} ({m.relationship})" for m in w.family_members)
    hint = f" Your family so far: {family}." if family else ""
    return ("Who should inherit? For each person give their **name, relationship to you, age and percentage "
            "share**. The shares must add up to 100%. If one particular asset should go entirely to one "
            "person, tell me that too." + hint)


def _q_executor(w: WillData) -> str:
    return ("Who should be your **executor**, the adult who carries out the will? Please give their name and "
            "relationship to you. You may also name an alternate in case they cannot act.")


def _q_witnesses(w: WillData) -> str:
    return ("Please name **two adult witnesses** who will watch you sign. They should not be beneficiaries "
            "under this will.")


def _q_wishes(w: WillData) -> str:
    parts = []
    if w.minor_beneficiaries and not w.minor_guardian:
        names = ", ".join(b.name for b in w.minor_beneficiaries)
        parts.append(f"Because {names} is under 18, who should be the **guardian** (an adult)?")
    if not w.wishes_done:
        parts.append("Should anything not mentioned in the will (the residue) go to **one particular person**? "
                     "If you skip this, it follows the same shares.")
        parts.append("Do you have any **special wishes** to record, such as funeral wishes or a donation? "
                     "Reply **no** if there is nothing more.")
    return " ".join(parts)


# ---- acknowledgements ----------------------------------------------------------

def _money(v: Optional[float]) -> str:
    return f", about Rs {v:,.0f}" if v else ""


def _ack_personal(w: WillData) -> str:
    return f"{w.testator_name}, {w.testator_age}, {w.religion}, of {w.testator_address}"


def _ack_family_type(w: WillData) -> str:
    return FAMILY_TYPE_LABELS.get(w.family_type or "", "")


def _ack_family(w: WillData) -> str:
    people = "; ".join(f"{m.name} ({m.relationship}{', ' + str(m.age) if m.age is not None else ''})"
                       for m in w.family_members) or "no spouse or children"
    if w.family_type == "huf":
        people = ("Karta" if w.is_karta else "coparcener") + (f" of {w.huf_name}" if w.huf_name else "") + "; " + people
    return people


def _ack_assets(w: WillData) -> str:
    return "; ".join(
        a.description + _money(a.estimated_value) + (" [HUF share]" if a.ownership == "huf_share" else "")
        for a in w.assets)


def _ack_beneficiaries(w: WillData) -> str:
    text = "; ".join(f"{b.name} ({b.relationship}) {b.share_percent:g}%" if b.share_percent is not None
                     else f"{b.name} ({b.relationship})" for b in w.beneficiaries)
    specific = "; ".join(f"{a.description} to {a.specific_beneficiary}" for a in w.specific_assets)
    return text + (f". Specific gifts: {specific}" if specific else "")


def _ack_executor(w: WillData) -> str:
    return f"executor {w.executor_name}" + (
        f", alternate {w.alternate_executor_name}" if w.alternate_executor_name else "")


def _ack_witnesses(w: WillData) -> str:
    return "witnesses " + " and ".join(x.name for x in w.witnesses)


def _ack_wishes(w: WillData) -> str:
    parts = []
    if w.minor_guardian:
        parts.append(f"guardian {w.minor_guardian}")
    if w.residuary_beneficiary:
        parts.append(f"residue to {w.residuary_beneficiary}")
    if w.special_wishes:
        parts.append(f"wishes: {w.special_wishes}")
    return "; ".join(parts) or "no special wishes"


# ---- merging -----------------------------------------------------------------

def _merge(w: WillData, extract: BaseModel) -> WillData:
    data = w.model_dump()
    for key, value in extract.model_dump().items():
        if key not in data or value is None or value == []:
            continue
        data[key] = value
    return WillData.model_validate(data)


class Stage:
    def __init__(self, node: str, stage: str, schema: Type[BaseModel], question: Callable,
                 missing: Callable, ack: Callable, focus: str, context_fields: List[str]):
        self.node, self.stage, self.schema = node, stage, schema
        self.question, self.missing, self.ack = question, missing, ack
        self.focus, self.context_fields = focus, context_fields


STAGES: Dict[str, Stage] = {s.node: s for s in [
    Stage("personal_details", "personal_details", PersonalExtract, _q_personal, _missing_personal, _ack_personal,
          "the person's own name, age, address and religion",
          ["testator_name", "testator_age", "testator_address", "religion"]),
    Stage("family_type", "family_type", FamilyTypeExtract, _q_family_type,
          lambda w: [] if w.family_type else ["your family type"], _ack_family_type,
          "the family type: 'nuclear' (self, spouse, children), 'huf' (Hindu Undivided Family / joint family "
          "with ancestral property) or 'single_parent' (raising children alone: widowed, divorced, separated "
          "or unmarried parent)", ["family_type"]),
    Stage("family_nuclear", "family_details", FamilyExtract, _q_family_nuclear, _missing_family, _ack_family,
          "the spouse and children. relationship must be 'spouse', 'son', 'daughter' or another plain word",
          ["family_members"]),
    Stage("family_huf", "family_details", FamilyExtract, _q_family_huf, _missing_family, _ack_family,
          "whether the user is the Karta (is_karta true) or only a coparcener (is_karta false), the HUF name, "
          "and family members. relationship must be 'spouse', 'son', 'daughter', 'coparcener' or another plain word",
          ["family_members", "is_karta", "huf_name"]),
    Stage("family_single_parent", "family_details", FamilyExtract, _q_family_single, _missing_family, _ack_family,
          "the user's children with ages. relationship must be 'son', 'daughter' or 'child'",
          ["family_members"]),
    Stage("assets", "assets", AssetsExtract, _q_assets, _missing_assets, _ack_assets,
          "the assets the user owns. Return the COMPLETE updated asset list (existing assets plus changes). "
          "ownership is 'huf_share' only for the user's share of HUF, joint-family or ancestral property, "
          "otherwise 'self_acquired'. Set no_more_assets true only if the user says the list is complete",
          ["assets", "family_type"]),
    Stage("beneficiaries", "beneficiaries", BeneficiariesExtract, _q_beneficiaries, _missing_beneficiaries,
          _ack_beneficiaries,
          "who inherits. Return the COMPLETE updated beneficiary list with name, relationship, age and "
          "share_percent. Take ages and relationships from the known family members when the user names them. "
          "'Equally' means equal percentages adding to 100. If the user gives one whole asset to one person, "
          "also return the COMPLETE asset list with that asset's specific_beneficiary set to that person's "
          "name; otherwise leave assets null",
          ["beneficiaries", "assets", "family_members"]),
    Stage("executor", "executor", ExecutorExtract, _q_executor, _missing_executor, _ack_executor,
          "the executor's name and relationship, and any alternate executor",
          ["executor_name", "executor_relationship", "alternate_executor_name", "family_members"]),
    Stage("witnesses", "witnesses", WitnessesExtract, _q_witnesses, _missing_witnesses, _ack_witnesses,
          "the two witnesses. Return the COMPLETE updated witness list", ["witnesses"]),
    Stage("special_wishes", "special_wishes", WishesExtract, _q_wishes, _missing_wishes, _ack_wishes,
          "the guardian for minor beneficiaries (minor_guardian), one person who takes the residue "
          "(residuary_beneficiary, null if not stated), and any special wishes in the user's words "
          "(special_wishes, null if none)",
          ["minor_guardian", "residuary_beneficiary", "special_wishes", "beneficiaries", "family_members"]),
]}

_FAMILY_NODE = {"nuclear": "family_nuclear", "huf": "family_huf", "single_parent": "family_single_parent"}
_ORDER = ["assets", "beneficiaries", "executor", "witnesses", "special_wishes", "retrieve_clauses"]


def _shortcut(stage: Stage, answer: str, w: WillData) -> Optional[BaseModel]:
    """Answers that need no LLM call."""
    text = answer.strip()
    if stage.node == "family_type" and text in ("1", "2", "3"):
        return FamilyTypeExtract(family_type=["nuclear", "huf", "single_parent"][int(text) - 1])
    if stage.node == "assets" and w.assets and _NO.match(text):
        return AssetsExtract(no_more_assets=True)
    if stage.node == "special_wishes" and _NO.match(text):
        return WishesExtract(nothing_more=True)
    return None


def _extract(llm: BaseChatModel, stage: Stage, question: str, answer: str, w: WillData) -> BaseModel:
    known = json.dumps(w.model_dump(include=set(stage.context_fields)), ensure_ascii=False)
    task = (
        f"This step collects: {stage.focus}.\n\n"
        f"Already known:\n{known}\n\n"
        f"Question asked:\n{question}\n\n"
        f"User's answer:\n\"\"\"{answer}\"\"\""
    )
    return structured_call(llm, stage.schema, EXTRACT_SYSTEM, task)


def build_graph(llm: Optional[BaseChatModel] = None, checkpointer=None):
    """Compile the InheritEase graph. `llm` can be injected for tests."""

    def model() -> BaseChatModel:
        return llm or get_llm()

    def make_stage_node(stage: Stage):
        def node(state: WillState) -> Dict[str, Any]:
            w = WillData.model_validate(state.get("will") or {})
            preface = []
            if state.get("issues"):
                preface.append("\n".join(f"⚠️ {i}" for i in state["issues"]))
            elif state.get("ack"):
                preface.append(f"Noted: {state['ack']}.")
            missing = stage.missing(w)
            reasking = state.get("stage") == stage.stage
            if reasking and stage.node not in ("assets", "special_wishes"):
                body = ("I still need " + "; ".join(missing) + ".") if missing \
                    else "Please send the corrected details."
            else:
                body = stage.question(w)
            question = "\n\n".join(preface + [body])

            answer = str(interrupt({"stage": stage.stage, "question": question})).strip()

            update: Dict[str, Any] = {
                "stage": stage.stage,
                "messages": [{"role": "assistant", "content": question}, {"role": "user", "content": answer}],
                "issues": [], "ack": "",
            }
            try:
                extract = _shortcut(stage, answer, w) or _extract(model(), stage, body, answer, w)
            except Exception as exc:  # model unreachable or unusable output: ask again, lose nothing
                update["issues"] = [f"I could not process that answer ({type(exc).__name__}). Please send it again."]
                return update

            new = _merge(w, extract)
            if isinstance(extract, AssetsExtract) and extract.no_more_assets and new.assets:
                new.assets_done = True
            if isinstance(extract, FamilyExtract) and (extract.no_family_members or new.family_members):
                new.family_done = True
            if isinstance(extract, WishesExtract):
                new.wishes_done = True
            issues = STAGE_CHECKS[stage.stage](new) if stage.stage in STAGE_CHECKS else []
            if stage.node == "witnesses" and len(new.witnesses) > 2:
                new.witnesses = new.witnesses[:2]
            update["will"] = new.model_dump()
            update["issues"] = issues
            update["out_of_scope"] = bool(new.religion) and not religion_in_scope(new.religion)
            if stage.node == "assets":
                if not issues and new.assets != w.assets:
                    update["ack"] = stage.ack(new)
            elif not issues and not stage.missing(new):
                update["ack"] = stage.ack(new)
            return update
        return node

    def route_after(stage: Stage, next_node: str):
        def route(state: WillState) -> str:
            w = WillData.model_validate(state.get("will") or {})
            if stage.node == "personal_details" and state.get("out_of_scope") and w.religion:
                return "out_of_scope"
            if state.get("issues") or stage.missing(w):
                return stage.node
            if stage.node == "family_type":
                return _FAMILY_NODE[w.family_type]
            return next_node
        return route

    def out_of_scope(state: WillState) -> Dict[str, Any]:
        w = WillData.model_validate(state["will"])
        return {"stage": "out_of_scope", "messages": [{"role": "assistant", "content": (
            f"Thank you. InheritEase currently prepares wills only for Hindu, Buddhist, Jain and Sikh "
            f"testators, because succession for {w.religion} families follows different personal law. "
            "Please consult an advocate who practises in that area. You can start over if this was entered by mistake."
        )}]}

    def retrieve_clauses(state: WillState) -> Dict[str, Any]:
        w = WillData.model_validate(state["will"])
        return {"stage": "confirm", "retrieved": retrieve_for_will(w), "draft_attempts": 0,
                "clause_errors": [], "draft_raw": None, "confirmed": False}

    def draft_clauses(state: WillState) -> Dict[str, Any]:
        w = WillData.model_validate(state["will"])
        attempts = state.get("draft_attempts", 0) + 1
        try:
            raw = raw_json_call(model(), ClauseSet, DRAFT_SYSTEM,
                                drafting_task(w, state["retrieved"], state.get("clause_errors")))
            return {"draft_raw": raw, "draft_attempts": attempts}
        except Exception as exc:
            return {"draft_raw": None, "draft_attempts": attempts,
                    "clause_errors": [f"No usable JSON from the model ({type(exc).__name__})."]}

    def validate_clauses(state: WillState) -> Dict[str, Any]:
        w = WillData.model_validate(state["will"])
        if state.get("draft_raw") is None:
            errors = list(state.get("clause_errors") or ["The model returned nothing usable."])
        else:
            try:
                clause_set = ClauseSet.model_validate(state["draft_raw"])          # safeguard 2: schema
                errors = check_clauses(clause_set, w, state["retrieved"])          # safeguard 1: grounding
            except ValidationError as exc:
                errors = [f"Schema validation failed at {e['loc']}: {e['msg']}" for e in exc.errors()[:8]]
            if not errors:
                return {"clauses": [c.model_dump() for c in clause_set.clauses], "clause_source": "llm",
                        "clause_errors": []}
        if state.get("draft_attempts", 0) < MAX_DRAFT_ATTEMPTS:
            return {"clause_errors": errors, "clauses": []}
        fallback = render_template_clauses(w)
        return {"clauses": [c.model_dump() for c in fallback.clauses], "clause_source": "template",
                "clause_errors": errors}

    def route_after_validation(state: WillState) -> str:
        return "confirm" if state.get("clauses") else "draft_clauses"

    def confirm(state: WillState) -> Dict[str, Any]:
        current = WillData.model_validate(state["will"])
        decision = interrupt({"stage": "confirm", "question": "Please review the table and confirm."})
        try:
            edited = WillData.model_validate({**state["will"], **(decision.get("will") or {})})
        except ValidationError as exc:
            return {"confirmed": False,
                    "issues": [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:8]]}
        issues = check_complete(edited)
        if issues:
            return {"will": edited.model_dump(), "issues": issues, "confirmed": False}
        if edited != current:
            return {"will": edited.model_dump(), "issues": [], "confirmed": False, "clauses": [],
                    "redrafted": True}
        return {"issues": [], "confirmed": True}

    def route_after_confirm(state: WillState) -> str:
        if state.get("confirmed"):
            return "generate_documents"
        return "confirm" if state.get("issues") else "retrieve_clauses"

    def generate_documents(state: WillState) -> Dict[str, Any]:
        started = time.perf_counter()
        w = WillData.model_validate(state["will"])
        clause_set = ClauseSet.model_validate({"clauses": state["clauses"]})
        files = documents.build_all(w, clause_set, state["retrieved"])
        return {"stage": "documents", "documents": files,
                "generation_seconds": round(time.perf_counter() - started, 3)}

    g = StateGraph(WillState)
    for name, stage in STAGES.items():
        g.add_node(name, make_stage_node(stage))
    g.add_node("out_of_scope", out_of_scope)
    g.add_node("retrieve_clauses", retrieve_clauses)
    g.add_node("draft_clauses", draft_clauses)
    g.add_node("validate_clauses", validate_clauses)
    g.add_node("confirm", confirm)
    g.add_node("generate_documents", generate_documents)

    g.add_edge(START, "personal_details")
    g.add_conditional_edges("personal_details", route_after(STAGES["personal_details"], "family_type"),
                            ["personal_details", "out_of_scope", "family_type"])
    g.add_conditional_edges("family_type", route_after(STAGES["family_type"], ""),
                            ["family_type", *_FAMILY_NODE.values()])
    for node in _FAMILY_NODE.values():
        g.add_conditional_edges(node, route_after(STAGES[node], "assets"), [node, "assets"])
    for node, nxt in zip(_ORDER, _ORDER[1:]):
        g.add_conditional_edges(node, route_after(STAGES[node], nxt), [node, nxt])
    g.add_edge("out_of_scope", END)
    g.add_edge("retrieve_clauses", "draft_clauses")
    g.add_edge("draft_clauses", "validate_clauses")
    g.add_conditional_edges("validate_clauses", route_after_validation, ["confirm", "draft_clauses"])
    g.add_conditional_edges("confirm", route_after_confirm,
                            ["confirm", "retrieve_clauses", "generate_documents"])
    g.add_edge("generate_documents", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())
