"""Compare full-text, graph-only, and graph-plus-source-chunk answers."""

import json
from pathlib import Path
from typing import Any

from src.config import GRAPH_PATH
from src.context import build_context, count
from src.graph import KnowledgeGraph
from src.llm import call_llm
from src.retrieve import get_subgraph, match_nodes, query_entities

ASK = "Answer using only this context.\n\n{ctx}\n\nQuestion: {q}"


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    graph_path = Path(GRAPH_PATH)
    if not graph_path.is_absolute():
        graph_path = project_root / graph_path
    chunks_path = graph_path.with_name("chunks.json")
    questions_path = project_root / "data" / "questions.json"
    sample_path = project_root / "data" / "sample.txt"
    output_path = graph_path.with_name("comparison.json")

    kg = KnowledgeGraph.load(graph_path)
    full_text = sample_path.read_text(encoding="utf-8")
    questions: Any = json.loads(questions_path.read_text(encoding="utf-8"))
    if not isinstance(questions, list) or not all(
        isinstance(question, str) for question in questions
    ):
        raise ValueError("data/questions.json must contain a JSON array of strings")

    results: list[dict[str, Any]] = []
    for question in questions:
        entities = query_entities(question)
        seeds = match_nodes(entities, kg)
        edges = get_subgraph(seeds, kg)
        graph_only_context, graph_only_tokens = build_context(
            edges, chunks_path=chunks_path, expand=False
        )
        graph_chunk_context, graph_chunk_tokens = build_context(
            edges, chunks_path=chunks_path, expand=True
        )

        row = {
            "question": question,
            "full_text": {
                "tokens": count(full_text),
                "answer": call_llm(ASK.format(ctx=full_text, q=question)),
            },
            "graph+chunks": {
                "tokens": graph_chunk_tokens,
                "answer": call_llm(ASK.format(ctx=graph_chunk_context, q=question)),
            },
            "graph_only": {
                "tokens": graph_only_tokens,
                "answer": call_llm(ASK.format(ctx=graph_only_context, q=question)),
            },
        }
        results.append(row)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(results, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        print(f"\nQ: {question}")
        for condition in ("full_text", "graph+chunks", "graph_only"):
            result = row[condition]
            print(
                f"  [{condition:12}] {result['tokens']:>5} tok | "
                f"{result['answer'][:150]!r}"
            )

    print(f"\nsaved comparison results to {output_path}")


if __name__ == "__main__":
    main()
