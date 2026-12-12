"""Build a token-budgeted prompt context from graph edges and source chunks."""

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import tiktoken

from src.config import TOKEN_BUDGET
from src.graph import KnowledgeGraph

_ENCODING = tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str) -> int:
    return len(_ENCODING.encode(text))


def count(text: str) -> int:
    """Count tokens using the context encoder."""
    return _count_tokens(text)


def build_context(
    edges: Sequence[Mapping[str, Any]],
    chunks_path: str | Path = "outputs/chunks.json",
    budget: int = TOKEN_BUDGET,
    expand: bool = True,
    kg: KnowledgeGraph | None = None,
) -> tuple[str, int]:
    """Render nearby graph facts and optionally expand their source chunks."""
    if budget < 1:
        raise ValueError("budget must be greater than zero")

    with Path(chunks_path).open(encoding="utf-8") as chunks_file:
        chunks: Any = json.load(chunks_file)
    if not isinstance(chunks, dict) or not all(
        isinstance(chunk_id, str) and isinstance(text, str)
        for chunk_id, text in chunks.items()
    ):
        raise ValueError("chunks file must contain a JSON object of string IDs to text")

    ordered_edges = sorted(edges, key=lambda edge: edge["hop"])
    context = "FACTS:"
    selected_edges: list[Mapping[str, Any]] = []
    edge_budget = budget // 2
    for edge in ordered_edges:
        line = f'{edge["s"]} --{edge["r"]}--> {edge["o"]}'
        candidate = f"{context}\n{line}"
        if _count_tokens(candidate) > edge_budget:
            continue
        context = candidate
        selected_edges.append(edge)

    if expand:
        source_counts = Counter(
            edge["chunk"] for edge in selected_edges if edge.get("chunk")
        )
        source_chunks = list(source_counts.items())

        def chunk_priority(item: tuple[str, int]) -> tuple[int, int, int, str]:
            chunk_id, frequency = item
            turn_match = re.fullmatch(r"turn_(\d+)", chunk_id)
            if turn_match:
                return (0, -int(turn_match.group(1)), -frequency, chunk_id)
            return (1, 0, -frequency, chunk_id)

        source_chunks.sort(key=chunk_priority)
        selected_source_chunks = source_chunks[:3]
        turn_numbers = [
            int(match.group(1))
            for chunk_id, _ in selected_source_chunks
            if (match := re.fullmatch(r"turn_(\d+)", chunk_id))
        ]
        latest_turn = max(turn_numbers, default=None)
        for chunk_id, _ in selected_source_chunks:
            if chunk_id not in chunks:
                raise KeyError(f"source chunk {chunk_id!r} is missing from chunks file")
            turn_match = re.fullmatch(r"turn_(\d+)", chunk_id)
            if turn_match and int(turn_match.group(1)) == latest_turn:
                label = "LATER UPDATE (overrides older sources)"
                is_update = True
            elif turn_match:
                label = "EARLIER CONVERSATION TURN"
                is_update = False
            else:
                label = "SOURCE SECTION"
                is_update = False
            block = f"\n\n{label} [{chunk_id}]:\n{chunks[chunk_id]}"
            candidate = context + block
            if _count_tokens(candidate) <= budget:
                context = candidate
            elif is_update:
                break

    if kg is not None:
        kg.mark_retrieved([dict(edge) for edge in selected_edges])

    return context, _count_tokens(context)
