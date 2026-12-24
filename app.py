"""InheritEase - Streamlit interface."""
from __future__ import annotations

import os
import uuid

import pandas as pd
import streamlit as st
from langgraph.types import Command

from inheritease import APP_NAME, DISCLAIMER
from inheritease.documents import DOCX_MIME, zip_documents
from inheritease.graph import STAGE_LABELS, build_graph
from inheritease.llm import DEFAULT_MODEL
from inheritease.schema import ASSET_CATEGORY_LABELS, FAMILY_TYPE_LABELS, WillData

st.set_page_config(page_title=f"{APP_NAME} | Will and Succession Planning", page_icon="⚖️", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@500;600;700&family=Source+Serif+4:wght@400;600&display=swap');
html, body, [class*="css"], .stMarkdown, p, li, label, input, textarea { font-family: 'Source Serif 4', Georgia, serif; }
h1, h2, h3, h4 { font-family: 'Cormorant Garamond', Georgia, serif !important; color: #1B2A41; letter-spacing: .2px; }
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { visibility: hidden; height: 0; }
.block-container { padding-top: 1.2rem; max-width: 1250px; }
.ie-header { background: linear-gradient(135deg, #1B2A41 0%, #24385A 100%); color: #F6F1E7; border-radius: 6px;
  padding: 26px 34px; border-bottom: 4px solid #B08D57; margin-bottom: 20px; }
.ie-header .brand { font-family: 'Cormorant Garamond', Georgia, serif; font-size: 2.5rem; font-weight: 700; line-height: 1.3; }
.ie-header .brand span { color: #D4B77A; }
.ie-header .tag { font-size: 1.02rem; opacity: .9; margin-top: 4px; }
.ie-header .acts { font-size: .8rem; letter-spacing: 1.6px; text-transform: uppercase; color: #D4B77A; margin-top: 12px; }
.ie-card { background: #FFFFFF; border: 1px solid #E3DCCD; border-top: 3px solid #B08D57; border-radius: 4px;
  padding: 16px 18px; height: 100%; }
.ie-card h4 { margin: 0 0 6px 0; font-size: 1.25rem; }
.ie-card p { margin: 0; font-size: .93rem; color: #4A5568; }
.ie-panel { background: #FFFFFF; border: 1px solid #E3DCCD; border-radius: 4px; padding: 14px 18px; margin-bottom: 12px; }
.ie-panel h5 { font-family: 'Cormorant Garamond', Georgia, serif; font-size: 1.15rem; margin: 0 0 6px 0; color: #1B2A41;
  border-bottom: 1px solid #E9E2D3; padding-bottom: 4px; }
.ie-panel .row { font-size: .92rem; margin: 3px 0; color: #2D3748; }
.ie-panel .muted { color: #9AA0AA; font-style: italic; }
.ie-step { display: flex; align-items: center; gap: 10px; padding: 5px 0; font-size: .95rem; color: #8A8F99; }
.ie-step .dot { width: 24px; height: 24px; border-radius: 50%; border: 1.5px solid #C9C2B2; display: flex;
  align-items: center; justify-content: center; font-size: .75rem; flex: none; }
.ie-step.done { color: #1B2A41; } .ie-step.done .dot { background: #1B2A41; border-color: #1B2A41; color: #fff; }
.ie-step.now { color: #1B2A41; font-weight: 600; } .ie-step.now .dot { background: #B08D57; border-color: #B08D57; color: #fff; }
.ie-clause { background: #fff; border-left: 3px solid #B08D57; padding: 10px 16px; margin-bottom: 10px; border-radius: 2px; }
.ie-clause .h { font-family: 'Cormorant Garamond', Georgia, serif; font-weight: 700; font-size: 1.1rem; }
.ie-clause .b { font-size: .78rem; color: #7A6A45; margin-top: 6px; }
.ie-badge { display: inline-block; background: #EFE7D6; color: #6B5526; border-radius: 3px; padding: 1px 8px;
  font-size: .75rem; margin-right: 6px; }
.ie-disclaimer { font-size: .8rem; color: #6B7280; border-top: 1px solid #E3DCCD; margin-top: 28px; padding-top: 10px; text-align: center; }
[data-testid="stSidebar"] { background: #F1ECE2; border-right: 1px solid #E3DCCD; }
[data-testid="stChatMessage"] { background: #fff; border: 1px solid #E9E2D3; border-radius: 4px; }
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] { background: #1B2A41; border-color: #1B2A41; color: #fff; }
.stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover { background: #B08D57; border-color: #B08D57; }
</style>
"""

WELCOME = (
    f"Namaste, and welcome to **{APP_NAME}**. I will ask you a few plain questions, one topic at a time, "
    "and then prepare a draft will, an asset distribution summary and a signing checklist for you to review."
)


def load_api_key() -> bool:
    if os.environ.get("OPENROUTER_API_KEY", "").strip():
        return True
    try:
        for name in ("OPENROUTER_API_KEY", "OPENROUTER_MODEL"):
            if name in st.secrets:
                os.environ[name] = str(st.secrets[name])
    except Exception:
        pass
    return bool(os.environ.get("OPENROUTER_API_KEY", "").strip())


def start_session():
    st.session_state.graph = build_graph()
    st.session_state.config = {"configurable": {"thread_id": uuid.uuid4().hex}}
    st.session_state.editor_version = 0
    st.session_state.graph.invoke({"will": {}, "messages": []}, st.session_state.config)


def resume(value, label="Working on it..."):
    with st.spinner(label):
        st.session_state.graph.invoke(Command(resume=value), st.session_state.config)
    st.rerun()


def esc(value) -> str:
    return (str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def header():
    st.markdown(
        f"""<div class="ie-header"><div class="brand">Inherit<span>Ease</span></div>
        <div class="tag">Will and succession planning for Indian families, guided step by step.</div>
        <div class="acts">Indian Succession Act 1925 &nbsp;·&nbsp; Hindu Succession Act 1956</div></div>""",
        unsafe_allow_html=True,
    )


def sidebar(values: dict, snapshot):
    stage = values.get("stage") or "personal_details"
    order = [key for key, _ in STAGE_LABELS]
    current = order.index(stage) if stage in order else 0
    pending = snapshot.tasks[0].interrupts[0].value["stage"] if snapshot.tasks and snapshot.tasks[0].interrupts else None
    if pending in order:
        current = order.index(pending)
    with st.sidebar:
        st.markdown("### Your progress")
        html = ""
        for i, (key, label) in enumerate(STAGE_LABELS):
            finished = stage == "documents" or i < current
            cls = "done" if finished else ("now" if i == current else "")
            html += f'<div class="ie-step {cls}"><div class="dot">{"✓" if finished else i + 1}</div>{label}</div>'
        st.markdown(html, unsafe_allow_html=True)
        st.divider()
        if st.button("Start over", width="stretch"):
            start_session()
            st.rerun()
        with st.expander("How it works"):
            st.caption(
                "Each step is a node in a LangGraph state machine. Your answer is read by the language model, "
                "checked against a strict schema and legal rules, and saved as a new state object. Clauses are "
                "drafted only from a curated clause library and statute sections retrieved for your situation."
            )
        with st.expander("LangGraph state"):
            history = list(st.session_state.graph.get_state_history(st.session_state.config))
            st.caption(f"{len(history)} state snapshots saved in this session. Next node: "
                       f"`{', '.join(snapshot.next) or 'end'}`")
            shown = {k: v for k, v in values.items() if k not in ("documents", "messages", "retrieved")}
            shown["messages"] = f"{len(values.get('messages', []))} messages"
            shown["retrieved"] = [d["id"] for d in values.get("retrieved", [])]
            st.json(shown, expanded=False)
        st.caption(f"Model: `{os.environ.get('OPENROUTER_MODEL') or DEFAULT_MODEL}` via OpenRouter")


def summary_panel(w: WillData):
    def panel(title, rows):
        body = "".join(f'<div class="row">{r}</div>' for r in rows) or '<div class="row muted">Not yet provided</div>'
        st.markdown(f'<div class="ie-panel"><h5>{title}</h5>{body}</div>', unsafe_allow_html=True)

    st.markdown("#### Your will so far")
    rows = []
    if w.testator_name:
        rows.append(f"<b>{esc(w.testator_name)}</b>" + (f", {w.testator_age}" if w.testator_age else ""))
    if w.testator_address:
        rows.append(esc(w.testator_address))
    if w.religion:
        rows.append(esc(w.religion.title()))
    if w.family_type:
        rows.append(FAMILY_TYPE_LABELS[w.family_type])
    panel("Testator", rows)
    panel("Family", [f"{esc(m.name)} <span class='muted'>({esc(m.relationship)}"
                     f"{', ' + str(m.age) if m.age is not None else ''})</span>" for m in w.family_members])
    panel("Assets", [esc(a.description) + (f" <span class='muted'>to {esc(a.specific_beneficiary)}</span>"
                                           if a.specific_beneficiary else "") for a in w.assets])
    panel("Beneficiaries", [f"{esc(b.name)} <span class='muted'>({esc(b.relationship)})</span>"
                            + (f" <b>{b.share_percent:g}%</b>" if b.share_percent is not None else "")
                            for b in w.beneficiaries])
    rows = []
    if w.executor_name:
        rows.append(f"Executor: {esc(w.executor_name)}")
    if w.witnesses:
        rows.append("Witnesses: " + esc(", ".join(x.name for x in w.witnesses)))
    if w.minor_guardian:
        rows.append(f"Guardian: {esc(w.minor_guardian)}")
    panel("Appointments", rows)


def interview_view(values: dict, pending: dict, has_key: bool):
    messages = values.get("messages", [])
    if not messages:
        cols = st.columns(3)
        cards = [
            ("Guided interview", "Plain questions, one topic at a time, adapted to nuclear, HUF and single-parent families."),
            ("Grounded clauses", "Every clause comes from a curated library and is tied to the statute sections it rests on."),
            ("Ready-to-review documents", "A will draft, an asset distribution summary and an execution checklist in Word format."),
        ]
        for col, (title, text) in zip(cols, cards):
            col.markdown(f'<div class="ie-card"><h4>{title}</h4><p>{text}</p></div>', unsafe_allow_html=True)
        st.write("")
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("#### Consultation")
        with st.chat_message("assistant", avatar="⚖️"):
            st.markdown(WELCOME)
        for m in messages:
            with st.chat_message(m["role"], avatar="⚖️" if m["role"] == "assistant" else "👤"):
                st.markdown(m["content"])
        with st.chat_message("assistant", avatar="⚖️"):
            st.markdown(pending["question"])
        if not has_key:
            st.error(
                "The assistant is not connected to a language model yet. Set the `OPENROUTER_API_KEY` "
                "environment variable (see the README) and reload the page."
            )
        answer = st.chat_input("Type your answer here", disabled=not has_key)
        if answer:
            resume(answer, "Reading your answer...")
    with right:
        summary_panel(WillData.model_validate(values.get("will") or {}))


def clean_records(df: pd.DataFrame, required: str) -> list:
    records = []
    for row in df.to_dict("records"):
        row = {k: (None if pd.isna(v) or (isinstance(v, str) and not v.strip()) else v) for k, v in row.items()}
        if row.get(required):
            records.append(row)
    return records


def clauses_preview(values: dict):
    sources = {d["id"]: d for d in values.get("retrieved", [])}
    for i, c in enumerate(values.get("clauses", []), 1):
        basis = "".join(
            f'<span class="ie-badge" title="{esc(sources[b]["text"])}">{esc(sources[b]["source"])}</span>'
            for b in c["legal_basis"] if b in sources)
        st.markdown(
            f'<div class="ie-clause"><div class="h">{i}. {esc(c["heading"])}</div>{esc(c["text"])}'
            f'<div class="b"><span class="ie-badge">Library clause {esc(c["clause_id"])}</span>{basis}</div></div>',
            unsafe_allow_html=True)


def confirm_view(values: dict):
    w = WillData.model_validate(values["will"])
    v = st.session_state.editor_version
    st.markdown("### Review and confirm")
    st.write("Please check every detail below. You can edit any cell. Nothing is drafted into documents until you confirm.")
    if values.get("redrafted") and not values.get("issues"):
        st.info("You changed some details, so the clauses were drafted again. Please review them and confirm once more.")
    for issue in values.get("issues") or []:
        st.error(issue)

    st.markdown("##### Testator")
    c1, c2, c3, c4 = st.columns([3, 1, 2, 2])
    name = c1.text_input("Full name", w.testator_name or "", key=f"n{v}")
    age = c2.number_input("Age", 0, 120, int(w.testator_age or 0), key=f"a{v}")
    religion = c3.text_input("Religion", w.religion or "", key=f"r{v}")
    types = list(FAMILY_TYPE_LABELS)
    family_type = c4.selectbox("Family type", types, index=types.index(w.family_type) if w.family_type else 0,
                               format_func=FAMILY_TYPE_LABELS.get, key=f"f{v}")
    address = st.text_input("Residential address", w.testator_address or "", key=f"ad{v}")

    st.markdown("##### Assets")
    assets_df = pd.DataFrame(
        [a.model_dump() for a in w.assets],
        columns=["description", "category", "identifier", "estimated_value", "ownership", "specific_beneficiary"])
    assets = st.data_editor(assets_df, num_rows="dynamic", width="stretch", hide_index=True, key=f"as{v}",
        column_config={
            "description": st.column_config.TextColumn("Asset", required=True, width="large"),
            "category": st.column_config.SelectboxColumn("Type", options=list(ASSET_CATEGORY_LABELS), default="other"),
            "identifier": st.column_config.TextColumn("Identifier"),
            "estimated_value": st.column_config.NumberColumn("Value (Rs)", min_value=0, format="%d"),
            "ownership": st.column_config.SelectboxColumn("Ownership", options=["self_acquired", "huf_share"],
                                                          default="self_acquired"),
            "specific_beneficiary": st.column_config.TextColumn("Goes wholly to (optional)"),
        })

    st.markdown("##### Beneficiaries")
    ben_df = pd.DataFrame([b.model_dump() for b in w.beneficiaries],
                          columns=["name", "relationship", "age", "share_percent"])
    beneficiaries = st.data_editor(ben_df, num_rows="dynamic", width="stretch", hide_index=True, key=f"be{v}",
        column_config={
            "name": st.column_config.TextColumn("Name", required=True),
            "relationship": st.column_config.TextColumn("Relationship", required=True),
            "age": st.column_config.NumberColumn("Age", min_value=0, max_value=120, format="%d"),
            "share_percent": st.column_config.NumberColumn("Share of general estate (%)", min_value=0, max_value=100),
        })
    total = pd.to_numeric(beneficiaries["share_percent"], errors="coerce").fillna(0).sum()
    st.caption(f"Shares total: **{total:g}%**")

    st.markdown("##### Appointments")
    c1, c2, c3 = st.columns(3)
    executor = c1.text_input("Executor", w.executor_name or "", key=f"ex{v}")
    executor_rel = c2.text_input("Executor's relationship to you", w.executor_relationship or "", key=f"er{v}")
    alternate = c3.text_input("Alternate executor (optional)", w.alternate_executor_name or "", key=f"al{v}")
    c1, c2 = st.columns(2)
    guardian = c1.text_input("Guardian for minor beneficiaries", w.minor_guardian or "", key=f"g{v}")
    residuary = c2.text_input("Residue goes to (blank = same shares)", w.residuary_beneficiary or "", key=f"rs{v}")
    wit_df = pd.DataFrame([x.model_dump() for x in w.witnesses], columns=["name", "address"])
    st.markdown("##### Witnesses")
    witnesses = st.data_editor(wit_df, num_rows="dynamic", width="stretch", hide_index=True, key=f"w{v}",
        column_config={"name": st.column_config.TextColumn("Name", required=True),
                       "address": st.column_config.TextColumn("Address (optional)", width="large")})
    wishes = st.text_area("Special wishes (optional)", w.special_wishes or "", key=f"sw{v}")

    st.markdown("##### Clauses that will go into your will")
    if values.get("clause_source") == "llm":
        st.caption("Drafted by the language model from retrieved library clauses. Passed schema validation and grounding checks.")
    else:
        st.caption("The language model's draft did not pass the safeguards, so the vetted library clauses were "
                   "filled in directly with your details.")
    clauses_preview(values)
    with st.expander(f"Retrieved legal sources ({len(values.get('retrieved', []))})"):
        for d in values.get("retrieved", []):
            st.markdown(f"**{d['id']} · {d['title']}** ({d['source']})  \n{d['text']}")

    st.write("")
    if st.button("Confirm and generate documents", type="primary"):
        edited = {
            **values["will"],
            "testator_name": name, "testator_age": int(age) or None, "testator_address": address,
            "religion": religion, "family_type": family_type,
            "assets": clean_records(assets, "description"),
            "beneficiaries": clean_records(beneficiaries, "name"),
            "executor_name": executor, "executor_relationship": executor_rel,
            "alternate_executor_name": alternate, "minor_guardian": guardian,
            "residuary_beneficiary": residuary, "witnesses": clean_records(witnesses, "name"),
            "special_wishes": wishes,
        }
        st.session_state.editor_version += 1
        resume({"will": edited}, "Checking your details...")
    st.caption("If you changed anything, the clauses are drafted again and you will be asked to confirm once more.")


def documents_view(values: dict):
    files = values["documents"]
    st.markdown("### Your documents are ready")
    st.success(f"Three documents generated in {values['generation_seconds']:.2f} seconds.")
    labels = ["Will draft", "Asset distribution summary", "Execution checklist"]
    notes = ["The full draft will with all clauses, the schedule of assets and signature blocks.",
             "A table of who receives what, with estimated amounts and key appointments.",
             "The steps to sign, witness and store the will correctly."]
    for col, (filename, data), label, note in zip(st.columns(3), files.items(), labels, notes):
        col.markdown(f'<div class="ie-card"><h4>{label}</h4><p>{note}</p></div>', unsafe_allow_html=True)
        col.write("")
        col.download_button(f"Download {label.lower()}", data, file_name=filename, mime=DOCX_MIME,
                            type="primary", width="stretch", key=filename)
    st.write("")
    st.download_button("Download all three as a ZIP", zip_documents(files), file_name="InheritEase_documents.zip",
                       mime="application/zip")
    st.warning("These are drafts. A will takes effect only when it is signed by you and attested by two "
               "witnesses. Please have an advocate review it before signing.")
    with st.expander("Preview the clauses"):
        clauses_preview(values)


def main():
    st.markdown(CSS, unsafe_allow_html=True)
    has_key = load_api_key()
    if "graph" not in st.session_state:
        start_session()
    snapshot = st.session_state.graph.get_state(st.session_state.config)
    values = snapshot.values
    header()
    sidebar(values, snapshot)

    interrupts = [i for task in snapshot.tasks for i in task.interrupts]
    pending = interrupts[0].value if interrupts else None
    if values.get("stage") == "documents":
        documents_view(values)
    elif values.get("stage") == "out_of_scope":
        st.info(values["messages"][-1]["content"])
        if st.button("Start over", type="primary", key="restart"):
            start_session()
            st.rerun()
    elif pending and pending["stage"] == "confirm":
        confirm_view(values)
    elif pending:
        interview_view(values, pending, has_key)
    else:
        st.error("The session ended unexpectedly. Please start over.")
    st.markdown(f'<div class="ie-disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)


main()
