"""LLM access (OpenRouter through LangChain) and a schema-validated JSON chain."""
from __future__ import annotations

import json
import os
import re
from typing import Type, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = "openrouter/free"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class LLMNotConfigured(RuntimeError):
    pass


class LLMOutputError(RuntimeError):
    """The model answered, but not with JSON matching the schema."""


def get_llm() -> BaseChatModel:
    """Chat model served by OpenRouter. Configure with OPENROUTER_API_KEY and OPENROUTER_MODEL."""
    from langchain_openai import ChatOpenAI

    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise LLMNotConfigured("OPENROUTER_API_KEY is not set.")
    return ChatOpenAI(
        model=os.environ.get("OPENROUTER_MODEL", "").strip() or DEFAULT_MODEL,
        api_key=key,
        base_url=os.environ.get("OPENROUTER_BASE_URL", "").strip() or OPENROUTER_BASE_URL,
        temperature=0,
        timeout=45,
        max_retries=2,
        default_headers={"X-Title": "InheritEase"},
    )


_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "{system}\n\nReply with ONE JSON object only. No markdown, no commentary.\n"
               "The JSON must match this JSON Schema:\n{schema}"),
    ("human", "{task}"),
])
_RETRY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "{system}\n\nReply with ONE JSON object only. No markdown, no commentary.\n"
               "The JSON must match this JSON Schema:\n{schema}"),
    ("human", "{task}"),
    ("ai", "{previous}"),
    ("human", "That reply was rejected for these reasons:\n{errors}\n\nSend the corrected JSON object only."),
])


def parse_json_object(text: str) -> dict:
    """Pull the first JSON object out of a model reply, tolerating code fences and stray prose."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    start = text.find("{")
    if start == -1:
        raise ValueError("no JSON object found")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(obj, dict):
        raise ValueError("JSON value is not an object")
    return obj


def structured_call(llm: BaseChatModel, model_cls: Type[T], system: str, task: str,
                    extra_check=None, retries: int = 1) -> T:
    """Ask the LLM for JSON and validate it against `model_cls` (schema validation safeguard).

    `extra_check(parsed) -> list[str]` can add further problems (for example
    grounding checks). On failure the model gets the errors and one more try.
    """
    variables = {
        "system": system,
        "schema": json.dumps(model_cls.model_json_schema()),
        "task": task,
    }
    chain = _PROMPT | llm | StrOutputParser()
    raw = chain.invoke(variables)
    errors = ""
    for attempt in range(retries + 1):
        try:
            parsed = model_cls.model_validate(parse_json_object(raw))
            problems = extra_check(parsed) if extra_check else []
            if not problems:
                return parsed
            errors = "\n".join(f"- {p}" for p in problems)
        except (ValueError, ValidationError) as exc:
            errors = str(exc)[:1500]
        if attempt < retries:
            raw = (_RETRY_PROMPT | llm | StrOutputParser()).invoke(
                {**variables, "previous": raw[:6000], "errors": errors}
            )
    raise LLMOutputError(errors)


def raw_json_call(llm: BaseChatModel, model_cls: Type[BaseModel], system: str, task: str) -> dict:
    """Ask for JSON shaped like `model_cls` but return it unvalidated, for a separate validation step."""
    raw = (_PROMPT | llm | StrOutputParser()).invoke(
        {"system": system, "schema": json.dumps(model_cls.model_json_schema()), "task": task}
    )
    return parse_json_object(raw)
