"""Extract triples from data/sample.txt, build and save the graph, and render HTML."""

import json
from pathlib import Path

import networkx as nx

from src.config import GRAPH_PATH
from src.extract import chunk_markdown, extract_triples
from src.graph import KnowledgeGraph
from src.visualize import to_html


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    sample_path = project_root / "data" / "sample.txt"
    graph_path = Path(GRAPH_PATH)
    if not graph_path.is_absolute():
        graph_path = project_root / graph_path

    text = sample_path.read_text(encoding="utf-8")
    triples = extract_triples(text)
    chunks = {
        f"{index}:{chunk['heading']}": chunk["text"]
        for index, chunk in enumerate(chunk_markdown(text))
    }

    print("\n--- first 30 triples ---")
    for triple in triples[:30]:
        print(
            f'{triple["subject"]} --{triple["relation"]}--> {triple["object"]}'
        )

    kg = KnowledgeGraph()
    kg.add_triples(triples)
    print("\n", kg.stats())
    components = sorted(
        (len(component) for component in nx.weakly_connected_components(kg.g)),
        reverse=True,
    )
    print(f"components: {len(components)}, largest 5: {components[:5]}")
    generic = {"task", "review", "work", "trials", "finding", "session", "item", "it"}
    print("generic nodes still present:", [node for node in kg.g.nodes if node in generic])

    kg.save(graph_path)
    chunks_path = graph_path.with_name("chunks.json")
    with chunks_path.open("w", encoding="utf-8") as chunks_file:
        json.dump(chunks, chunks_file, indent=2, ensure_ascii=False)
    html_path = graph_path.with_name("graph.html")
    to_html(kg, html_path)
    print(
        f"saved {graph_path.name}, {chunks_path.name}, and {html_path.name} "
        f"in {graph_path.parent}/"
    )


if __name__ == "__main__":
    main()
