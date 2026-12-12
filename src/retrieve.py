"""Match question entities to graph nodes and retrieve a relevant subgraph."""

import json
import re
from collections.abc import Iterable
from typing import Any

import networkx as nx

from src.config import HOP_DEPTH
from src.graph import KnowledgeGraph
from src.llm import call_llm

ENT_PROMPT = """List the key entities mentioned in this question (task names, weaknesses like W1,
systems, models, codes, tools). Return JSON only: {{"entities": ["..."]}}

Question: {q}"""


def query_entities(question: str) -> list[str]:
    """Ask the LLM for entity names mentioned in a question."""
    raw = call_llm(ENT_PROMPT.format(q=question)).strip()
    raw = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        raw,
        flags=re.IGNORECASE | re.MULTILINE,
    ).strip()
    try:
        data: Any = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"LLM returned invalid entity JSON: {error}") from error

    if not isinstance(data, dict) or not isinstance(data.get("entities"), list):
        raise ValueError("LLM entity response must be a JSON object with an entities list")

    return [
        entity.strip().lower()
        for entity in data["entities"]
        if isinstance(entity, str) and entity.strip()
    ]


def match_nodes(entities: Iterable[str], kg: KnowledgeGraph) -> set[str]:
    """Find graph nodes whose names contain a query entity or vice versa."""
    matches: set[str] = set()
    for entity in entities:
        query = entity.strip().lower()
        if len(query) < 2:
            continue
        for node in kg.g.nodes:
            normalized_node = node.lower()
            if query in normalized_node or (
                len(normalized_node) >= 4 and normalized_node in query
            ):
                matches.add(node)
    return matches


def get_subgraph(
    seeds: Iterable[str],
    kg: KnowledgeGraph,
    depth: int = HOP_DEPTH,
) -> list[dict[str, Any]]:
    """Return edges within depth hops of the seed nodes, with hop distance."""
    seed_nodes = set(seeds)
    if depth < 0:
        raise ValueError("depth must be non-negative")
    unknown_seeds = seed_nodes.difference(kg.g.nodes)
    if unknown_seeds:
        raise ValueError(f"Unknown graph seed nodes: {sorted(unknown_seeds)}")

    undirected_graph = nx.Graph()
    undirected_graph.add_nodes_from(kg.g.nodes)
    for subject, obj, data in kg.g.edges(data=True):
        if not data.get("superseded"):
            undirected_graph.add_edge(subject, obj)
    distances: dict[str, int] = {}
    for seed in seed_nodes:
        for node, distance in nx.single_source_shortest_path_length(
            undirected_graph, seed, cutoff=depth
        ).items():
            distances[node] = min(distance, distances.get(node, depth + 1))

    edges = []
    for subject, obj, key, data in kg.g.edges(keys=True, data=True):
        if data.get("superseded"):
            continue
        if subject in distances and obj in distances:
            edges.append(
                {
                    "s": subject,
                    "r": data["relation"],
                    "o": obj,
                    "key": key,
                    "chunk": data.get("chunk", ""),
                    "hop": min(distances[subject], distances[obj]),
                }
            )
    return edges
