"""Render a knowledge graph as an interactive HTML file."""

from pathlib import Path

from pyvis.network import Network

from src.graph import KnowledgeGraph


def to_html(kg: KnowledgeGraph, path: str | Path = "outputs/graph.html") -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    network = Network(height="800px", width="100%", directed=True)
    for node in kg.g.nodes:
        network.add_node(node, label=node)
    for subject, obj, edge_data in kg.g.edges(data=True):
        network.add_edge(subject, obj, label=edge_data["relation"])
    network.write_html(str(destination))
