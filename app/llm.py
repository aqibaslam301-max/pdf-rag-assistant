"""Optional LLM answer generation on top of the retrieved passages.

The app is fully functional without an API key (extractive answers).
If OPENAI_API_KEY is set in the environment, the retrieved chunks are
sent to an OpenAI-compatible chat API and the model writes a fluent,
grounded answer. Any failure returns None and the caller falls back
to the extractive answer, so the user never sees an error because of
the optional layer.
"""

import json
import os
import urllib.error
import urllib.request

from .retrieval import SearchResult


def llm_answer(question: str, results: list[SearchResult]) -> str | None:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key or not results:
        return None

    context = "\n\n".join(
        f"[page {r.chunk.page}] {r.chunk.text}" for r in results
    )
    payload = {
        "model": os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        "messages": [
            {
                "role": "system",
                "content": (
                    "Answer the question using only the document passages "
                    "provided. Cite the page like [page 3] for each fact. "
                    "If the passages do not contain the answer, say so "
                    "plainly instead of guessing."
                ),
            },
            {
                "role": "user",
                "content": f"Passages:\n{context}\n\nQuestion: {question}",
            },
        ],
        "temperature": 0.2,
    }
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            data = json.loads(response.read())
        answer = data["choices"][0]["message"]["content"].strip()
        return answer or None
    except (urllib.error.URLError, KeyError, IndexError, ValueError, TimeoutError):
        return None
