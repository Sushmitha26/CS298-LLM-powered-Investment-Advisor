import os
from typing import Optional

from openai import OpenAI


DEFAULT_LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")


def call_llm_text(
    prompt: str,
    *,
    system_prompt: str = "You are a grounded financial assistant.",
    model: Optional[str] = None,
    temperature: float = 0.0,
) -> str:
    """
    Small reusable LLM text-call helper.
    API key is resolved from environment via the OpenAI SDK.
    """
    client = OpenAI()
    response = client.chat.completions.create(
        model=model or DEFAULT_LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
    )
    return (response.choices[0].message.content or "").strip()
