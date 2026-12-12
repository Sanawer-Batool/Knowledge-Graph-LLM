"""Inspect retrieval stages and answer one question using graph-backed context."""

import sys
from pathlib import Path

from src.config import GRAPH_PATH
from src.context import build_context
from src.graph import KnowledgeGraph
from src.llm import call_llm
from src.retrieve import get_subgraph, match_nodes, query_entities


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit('Usage: python -m scripts.ask "your question"')

    project_root = Path(__file__).resolve().parents[1]
    graph_path = Path(GRAPH_PATH)
    if not graph_path.is_absolute():
        graph_path = project_root / graph_path
    chunks_path = graph_path.with_name("chunks.json")

    question = " ".join(sys.argv[1:])
    kg = KnowledgeGraph.load(graph_path)

    entities = query_entities(question)
    print("entities:", entities)
    seeds = match_nodes(entities, kg)
    print("matched nodes:", sorted(seeds))
    if not seeds:
        raise ValueError("No graph nodes matched the question entities")

    edges = get_subgraph(seeds, kg)
    print("edges retrieved:", len(edges))
    context, tokens = build_context(edges, chunks_path=chunks_path, kg=kg)
    kg.save(graph_path)
    print("context tokens:", tokens, "\n")

    answer = call_llm(
        f"Answer using only this context. If the context does not contain the answer, "
        f"say what is missing.\n\n{context}\n\nQuestion: {question}"
    )
    print("ANSWER:", answer)


if __name__ == "__main__":
    main()
