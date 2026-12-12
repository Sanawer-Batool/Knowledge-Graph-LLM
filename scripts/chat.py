"""Interactive chat loop backed by graph retrieval and persistent memory updates."""

import json
import re
from pathlib import Path

from src.config import GRAPH_PATH
from src.context import build_context
from src.graph import KnowledgeGraph
from src.llm import call_llm
from src.memory import update_from_turn
from src.retrieve import get_subgraph, match_nodes, query_entities


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    graph_path = Path(GRAPH_PATH)
    if not graph_path.is_absolute():
        graph_path = project_root / graph_path
    chunks_path = graph_path.with_name("chunks.json")

    kg = KnowledgeGraph.load(graph_path)
    history: list[str] = []
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    if not isinstance(chunks, dict):
        raise ValueError("chunks file must contain a JSON object")
    existing_turns = [
        int(match.group(1))
        for chunk_id in chunks
        if isinstance(chunk_id, str)
        if (match := re.fullmatch(r"turn_(\d+)", chunk_id))
    ]
    turn = max(existing_turns, default=0)
    print("Chat with graph memory. Type 'quit' to exit.")

    while True:
        try:
            question = input("\nyou> ").strip()
        except EOFError:
            break
        if question.lower() in ("quit", "exit"):
            break
        if not question:
            continue

        turn += 1
        entities = query_entities(question)
        seeds = match_nodes(entities, kg)
        edges = get_subgraph(seeds, kg)
        context, tokens = build_context(edges, chunks_path=chunks_path, kg=kg)
        kg.save(graph_path)
        recent_history = "\n".join(history[-4:])
        answer = call_llm(
            f"Context:\n{context}\n\nRecent chat:\n{recent_history}\n\nUser: {question}"
        )
        print(f"\nbot> {answer}\n[{tokens} context tokens]")

        history.extend((f"User: {question}", f"Assistant: {answer}"))
        added = update_from_turn(
            question,
            answer,
            kg,
            turn,
            chunks_path=chunks_path,
        )
        print(f"[memory: +{len(added)} triples | {kg.stats()}]")
        kg.save(graph_path)


if __name__ == "__main__":
    main()
