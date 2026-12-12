"""Single entry point for LLM calls. Swap providers here only."""
from openai import OpenAI
from src.config import MODEL, API_KEY

_client = OpenAI(api_key=API_KEY)


def call_llm(prompt: str, system: str = "", max_tokens: int = 1500) -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    resp = _client.chat.completions.create(
        model=MODEL,
        messages=messages,
        max_tokens=max_tokens,
        temperature=0,
    )
    return resp.choices[0].message.content
