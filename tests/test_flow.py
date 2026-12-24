"""End-to-end tests of the graph with a scripted (fake) LLM, so no API key is needed."""
import io
import json
import time

import pytest
from docx import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.types import Command

from inheritease.clauses import render_template_clauses
from inheritease.graph import build_graph
from inheritease.retrieval import LegalRetriever, retrieve_for_will
from inheritease.schema import Asset, Beneficiary, ClauseSet, WillData, Witness
from inheritease.validation import check_clauses, check_complete, required_clause_ids

CONFIG = {"configurable": {"thread_id": "t"}}


def J(**kw):
    return json.dumps(kw)


NUCLEAR_SCRIPT = [
    J(testator_name="Ramesh Kulkarni", testator_age=62, testator_address="12 MG Road, Pune", religion="Hindu"),
    # family type answered with "1" -> no LLM call
    J(family_members=[{"name": "Asha Kulkarni", "relationship": "spouse", "age": 58},
                      {"name": "Rohan Kulkarni", "relationship": "son", "age": 12}]),
    J(assets=[{"category": "immovable_property", "description": "Flat in Kothrud, Pune", "estimated_value": 9000000},
              {"category": "bank_account", "description": "SBI savings account", "identifier": "1234",
               "estimated_value": 500000}]),
    # "no" -> no LLM call
    J(beneficiaries=[{"name": "Asha Kulkarni", "relationship": "wife", "age": 58, "share_percent": 60},
                     {"name": "Rohan Kulkarni", "relationship": "son", "age": 12, "share_percent": 30}]),
    J(beneficiaries=[{"name": "Asha Kulkarni", "relationship": "wife", "age": 58, "share_percent": 60},
                     {"name": "Rohan Kulkarni", "relationship": "son", "age": 12, "share_percent": 40}]),
    J(executor_name="Vijay Joshi", executor_relationship="brother"),
    J(witnesses=[{"name": "Asha Kulkarni"}, {"name": "Meera Patil"}]),
    J(witnesses=[{"name": "Sunil Rao"}, {"name": "Meera Patil"}]),
    J(minor_guardian="Asha Kulkarni", special_wishes="Donate my books to the city library"),
    "not json at all",          # clause draft attempt 1 -> rejected
    J(clauses=[{"clause_id": "CL-MADE-UP", "heading": "x", "text": "An invented clause with no grounding."}]),
]
NUCLEAR_ANSWERS = [
    "I am Ramesh Kulkarni, 62, 12 MG Road Pune, Hindu", "1", "Wife Asha 58, son Rohan 12",
    "A flat in Kothrud worth 90 lakh and an SBI account 1234 with 5 lakh", "no",
    "Asha 60 and Rohan 30", "ok Rohan 40", "My brother Vijay Joshi",
    "Asha Kulkarni and Meera Patil", "Sunil Rao and Meera Patil", "Asha is guardian. Donate my books.",
]


def run(graph, answers):
    result = graph.invoke({"will": {}, "messages": []}, CONFIG)
    questions = [result["__interrupt__"][0].value["question"]]
    for answer in answers:
        result = graph.invoke(Command(resume=answer), CONFIG)
        if "__interrupt__" in result:
            questions.append(result["__interrupt__"][0].value["question"])
    return result, questions


def test_full_nuclear_flow_with_fallback_and_documents():
    graph = build_graph(llm=FakeListChatModel(responses=NUCLEAR_SCRIPT))
    result, questions = run(graph, NUCLEAR_ANSWERS)

    assert any("add up to 90%" in q for q in questions)            # share validation looped the stage
    assert any("Asha Kulkarni is a beneficiary" in q for q in questions)   # witness rule looped the stage
    assert result["__interrupt__"][0].value["stage"] == "confirm"
    assert result["clause_source"] == "template"                    # both LLM drafts failed the safeguards
    assert result["draft_attempts"] == 2
    will = WillData.model_validate(result["will"])
    assert check_complete(will) == []

    # Editing the table sends the flow back through retrieval and drafting.
    edited = {**result["will"], "executor_relationship": "elder brother"}
    result = graph.invoke(Command(resume={"will": edited}), CONFIG)
    assert result["__interrupt__"][0].value["stage"] == "confirm" and result["redrafted"]

    started = time.perf_counter()
    result = graph.invoke(Command(resume={"will": result["will"]}), CONFIG)
    assert time.perf_counter() - started < 5
    assert result["generation_seconds"] < 5
    assert len(result["documents"]) == 3
    text = "\n".join(p.text for p in Document(io.BytesIO(next(iter(result["documents"].values())))).paragraphs)
    for expected in ("Ramesh Kulkarni", "Vijay Joshi", "elder brother", "60%", "40%", "Sunil Rao"):
        assert expected in text
    assert "{" not in text

    # A state object exists for every step of the conversation.
    history = list(graph.get_state_history(CONFIG))
    assert len(history) > len(NUCLEAR_ANSWERS)
    assert {"personal_details", "assets", "confirm", "documents"} <= {h.values.get("stage") for h in history}


def huf_will():
    return WillData(
        testator_name="Suresh Iyer", testator_age=70, testator_address="4 Temple Street, Chennai",
        religion="Hindu", family_type="huf", is_karta=True, huf_name="Suresh Iyer HUF",
        assets=[Asset(description="Ancestral house at Kumbakonam", ownership="huf_share"),
                Asset(description="Gold jewellery", category="jewellery", specific_beneficiary="Lakshmi Iyer")],
        beneficiaries=[Beneficiary(name="Lakshmi Iyer", relationship="daughter", age=40, share_percent=50),
                       Beneficiary(name="Karthik Iyer", relationship="son", age=38, share_percent=50)],
        executor_name="Karthik Iyer", witnesses=[Witness(name="P Raman"), Witness(name="S Mani")],
        assets_done=True, wishes_done=True, family_done=True,
    )


def test_llm_clauses_accepted_when_grounded_and_valid():
    will = huf_will()
    good = render_template_clauses(will).model_dump_json()
    graph = build_graph(llm=FakeListChatModel(responses=[good]))
    state = {"will": will.model_dump(), "messages": [], "stage": "special_wishes"}
    graph.update_state(CONFIG, state, as_node="special_wishes")
    result = graph.invoke(None, CONFIG)
    assert result["clause_source"] == "llm" and result["draft_attempts"] == 1
    assert "CL-HUF-SHARE" in [c["clause_id"] for c in result["clauses"]]


def test_family_structures_get_different_clauses():
    huf = required_clause_ids(huf_will())
    assert "CL-HUF-SHARE" in huf and "CL-GUARDIAN" not in huf
    single = huf_will().model_copy(update={
        "family_type": "single_parent", "minor_guardian": "P Raman",
        "beneficiaries": [Beneficiary(name="Anu Iyer", relationship="daughter", age=9, share_percent=100)]})
    ids = required_clause_ids(single)
    assert "CL-GUARDIAN" in ids and "CL-HUF-SHARE" not in ids


def test_grounding_and_fact_checks_reject_bad_clauses():
    will = huf_will()
    retrieved = retrieve_for_will(will)
    good = render_template_clauses(will)
    assert check_clauses(good, will, retrieved) == []
    bad = ClauseSet.model_validate(json.loads(good.model_dump_json().replace("ISA-63", "ISA-999")
                                              .replace("Karthik Iyer (son), 50%", "Karthik Iyer (son), 80%")))
    problems = " ".join(check_clauses(bad, will, retrieved))
    assert "ISA-999" in problems and "50%" in problems


def test_retriever_finds_relevant_material():
    ids = [d.metadata["id"] for d in LegalRetriever(k=3).invoke("guardian for my minor child")]
    assert "CL-GUARDIAN" in ids or "HMGA-9" in ids
    ids = [d.metadata["id"] for d in LegalRetriever(k=4).invoke("karta coparcener undivided share")]
    assert "CL-HUF-SHARE" in ids


@pytest.mark.parametrize("religion,expected", [("Christian", True), ("Sikh", False)])
def test_out_of_scope_religion(religion, expected):
    llm = FakeListChatModel(responses=[J(testator_name="A B", testator_age=40, testator_address="Goa",
                                         religion=religion)])
    graph = build_graph(llm=llm)
    graph.invoke({"will": {}, "messages": []}, CONFIG)
    result = graph.invoke(Command(resume="..."), CONFIG)
    assert (result.get("stage") == "out_of_scope") is expected
