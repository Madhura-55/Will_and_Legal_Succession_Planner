# InheritEase

An AI will-planning assistant for Hindu families in India. It interviews the user in a chat, structures
the family, assets and beneficiaries, drafts grounded legal clauses, asks the user to confirm everything
in a table, and then produces three Word documents: a will draft, an asset distribution summary and an
execution checklist.

> InheritEase prepares a draft for discussion. It is not legal advice and does not replace review by a
> qualified advocate before signing.

## How it works

```
personal_details -> family_type -> family_nuclear | family_huf | family_single_parent
  -> assets -> beneficiaries -> executor -> witnesses -> special_wishes
  -> retrieve_clauses -> draft_clauses <-> validate_clauses
  -> confirm (user confirmation table) -> generate_documents
```

- **LangGraph state flow.** Every stage is a node in a `StateGraph` (`inheritease/graph.py`). A node asks
  its question with `interrupt()`, extracts the answer, validates it and writes a new `WillState`. The
  checkpointer keeps a snapshot of the state after every step. A stage repeats until its data is complete
  and passes the rules.
- **Family structures.** After the family-type stage the graph branches to a nuclear, HUF or single-parent
  node. The family type also changes later questions and which clauses the will needs (for example the
  HUF undivided-share clause, or guardian clauses when a beneficiary is a minor).
- **LangChain + LLM.** A LangChain chain (prompt, OpenRouter chat model, parser) turns each free-text
  answer into that stage's Pydantic schema (`inheritease/llm.py`, `inheritease/schema.py`).
- **Clause extraction with two safeguards.**
  1. *Retrieval grounding*: a BM25 retriever (`inheritease/retrieval.py`) pulls clauses from a curated
     library and summaries of sections of the Indian Succession Act 1925, the Hindu Succession Act 1956
     and two related Acts (`inheritease/knowledge/`). The model may only adapt retrieved clauses and cite
     retrieved sections.
  2. *Schema validation*: the model's output must parse into the `ClauseSet` schema and pass factual
     checks (every required clause present, no placeholders, every person and share stated correctly).
  If a draft fails, the model gets the errors and one more attempt. If it fails again, the vetted library
  clauses are filled in directly, so a will is always produced.
- **Confirmation table.** Before any document is drafted the user reviews and can edit every field. Edits
  are re-validated and the clauses are drafted again.
- **Documents.** `inheritease/documents.py` builds the three `.docx` files with python-docx. No model call
  happens at this step, so it takes well under a second.

## Scope

Hindu, Buddhist, Jain and Sikh testators (Hindu Succession Act 1956, section 2), with nuclear, HUF and
single-parent families. Other religions follow different personal law and are politely declined.
The statute texts in `inheritease/knowledge/statutes.json` are plain-language summaries, not the official
wording.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export OPENROUTER_API_KEY=sk-or-...                     # Windows: set OPENROUTER_API_KEY=sk-or-...
streamlit run app.py
```

Get a key at https://openrouter.ai/keys. `OPENROUTER_MODEL` is optional and defaults to `openrouter/free`,
which routes to a free model. Free models are rate limited; set a specific model ID for steadier results.

Run the tests (no API key needed, they use a scripted fake model):

```bash
pip install pytest && pytest
```

## Deploy on Render

1. Push this repository to GitHub.
2. In Render choose **New > Blueprint** and select the repository. Render reads `render.yaml`.
3. When asked, paste your `OPENROUTER_API_KEY`. It is stored only in Render.
4. Deploy. The free plan sleeps after a period without visitors, so the first visit after a pause is slow.

Nothing the user types is stored after their browser session ends.
