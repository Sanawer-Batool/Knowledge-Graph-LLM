"""Render a knowledge graph as an interactive HTML file."""

from pathlib import Path
from html import escape

from pyvis.network import Network

from src.graph import KnowledgeGraph


def to_html(kg: KnowledgeGraph, path: str | Path = "outputs/graph.html") -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    network = Network(
        height="100vh",
        width="100%",
        directed=True,
        cdn_resources="in_line",
        bgcolor="#0b1220",
        font_color="#e2e8f0",
    )
    for node in kg.g.nodes:
        degree = kg.g.degree(node)
        network.add_node(
            node,
            label=node,
            title=escape(node, quote=True),
            size=min(22, 10 + degree * 1.5),
            color={
                "background": "#3b82f6",
                "border": "#93c5fd",
                "highlight": {"background": "#2563eb", "border": "#bfdbfe"},
            },
            font={"color": "#e2e8f0", "size": 12},
            scaling={
                "label": {
                    "enabled": True,
                    "min": 11,
                    "max": 14,
                    "maxVisible": 100,
                    "drawThreshold": 0,
                }
            },
        )
    for subject, obj, edge_data in kg.g.edges(data=True):
        superseded = bool(edge_data.get("superseded"))
        network.add_edge(
            subject,
            obj,
            title=escape(edge_data["relation"], quote=True),
            color="#fb7185" if superseded else "#64748b",
            dashes=superseded,
            width=1.2,
        )
    network.set_options(
        """
        {
          "interaction": {
            "hover": true,
            "navigationButtons": false,
            "keyboard": true
          },
          "layout": {
            "improvedLayout": true,
            "randomSeed": 42
          },
          "physics": {
            "enabled": true,
            "solver": "barnesHut",
            "barnesHut": {
              "gravitationalConstant": -6500,
              "centralGravity": 0.25,
              "springLength": 130,
              "springConstant": 0.04,
              "avoidOverlap": 0.25
            },
            "stabilization": {
              "enabled": true,
              "iterations": 500,
              "fit": true
            }
          }
        }
        """
    )
    destination.write_text(network.generate_html(), encoding="utf-8")
