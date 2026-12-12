"""Knowledge graph storage and normalization."""

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import networkx as nx

from src.config import PRUNE_AFTER_DAYS


def normalize_entity(name: str) -> str:
    """Normalize entity labels for consistent graph nodes."""
    normalized = re.sub(r"\s+", " ", str(name).strip().lower())
    return re.sub(r"^(the|a|an) ", "", normalized)


def normalize_relation(relation: str) -> str:
    """Normalize relation labels into lowercase underscore-separated phrases."""
    return re.sub(r"[\s\-]+", "_", str(relation).strip().lower())


class KnowledgeGraph:
    def __init__(self) -> None:
        self.g = nx.MultiDiGraph()

    def add_triple(
        self,
        subject: str,
        relation: str,
        obj: str,
        chunk: str = "",
        timestamp: str | None = None,
    ) -> None:
        subject_node = normalize_entity(subject)
        relation_label = normalize_relation(relation)
        object_node = normalize_entity(obj)
        if not subject_node or not relation_label or not object_node or subject_node == object_node:
            return

        if self.g.has_edge(subject_node, object_node) and any(
            edge_data["relation"] == relation_label
            and not edge_data.get("superseded")
            for edge_data in self.g[subject_node][object_node].values()
        ):
            return

        edge_timestamp = timestamp or datetime.now(timezone.utc).isoformat()
        self.g.add_edge(
            subject_node,
            object_node,
            relation=relation_label,
            chunk=chunk,
            timestamp=edge_timestamp,
            retrievals=0,
            last_retrieved=None,
        )

    def find_conflicts(
        self, subject: str, relation: str, obj: str
    ) -> list[tuple[str, str, Any]]:
        """Find active edges with the same subject and relation but another object."""
        subject_node = normalize_entity(subject)
        relation_label = normalize_relation(relation)
        object_node = normalize_entity(obj)
        if subject_node not in self.g:
            return []

        conflicts = []
        for _, target, key, edge_data in self.g.out_edges(
            subject_node, keys=True, data=True
        ):
            if (
                edge_data["relation"] == relation_label
                and target != object_node
                and not edge_data.get("superseded")
            ):
                conflicts.append((subject_node, target, key))
        return conflicts

    def supersede(self, subject: str, target: str, key: Any) -> None:
        """Mark an edge as superseded while preserving its historical record."""
        try:
            edge_data = self.g[subject][target][key]
        except KeyError as error:
            raise KeyError(
                f"Cannot supersede missing edge {subject!r} -> {target!r} ({key!r})"
            ) from error
        edge_data["superseded"] = True
        edge_data["superseded_at"] = datetime.now(timezone.utc).isoformat()

    def mark_retrieved(self, edges: list[dict[str, Any]]) -> None:
        """Record retrievals for edges included in an assembled context."""
        retrieved_at = datetime.now(timezone.utc).isoformat()
        for edge in edges:
            subject, target, key = edge["s"], edge["o"], edge["key"]
            try:
                edge_data = self.g[subject][target][key]
            except KeyError as error:
                raise KeyError(
                    f"Cannot record retrieval for missing edge "
                    f"{subject!r} -> {target!r} ({key!r})"
                ) from error
            edge_data["retrievals"] = edge_data.get("retrievals", 0) + 1
            edge_data["last_retrieved"] = retrieved_at

    def prune(
        self, days: int = PRUNE_AFTER_DAYS, dry_run: bool = True
    ) -> list[tuple[str, str, Any]]:
        """Report or remove old superseded and never-retrieved conversation edges."""
        if days < 0:
            raise ValueError("days must be non-negative")

        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        doomed: list[tuple[str, str, Any]] = []
        reasons: dict[tuple[str, str, Any], str] = {}
        for subject, target, key, edge_data in self.g.edges(
            keys=True, data=True
        ):
            if edge_data.get("superseded"):
                timestamp = datetime.fromisoformat(edge_data["superseded_at"])
                reason = "superseded"
            elif (
                edge_data.get("chunk", "").startswith("turn_")
                and edge_data.get("retrievals", 0) == 0
            ):
                timestamp = datetime.fromisoformat(edge_data["timestamp"])
                reason = "never-retrieved conversation edge"
            else:
                continue

            if timestamp.tzinfo is None:
                timestamp = timestamp.replace(tzinfo=timezone.utc)
            if timestamp < cutoff:
                edge = (subject, target, key)
                doomed.append(edge)
                reasons[edge] = reason

        if not doomed:
            print("No edges eligible for pruning.")
            return doomed

        action = "would prune" if dry_run else "pruning"
        for subject, target, key in doomed:
            relation = self.g[subject][target][key]["relation"]
            print(
                f"{action}: {subject} --{relation}--> {target} "
                f"({reasons[(subject, target, key)]})"
            )

        if not dry_run:
            self.g.remove_edges_from(doomed)
            self.g.remove_nodes_from(
                [node for node in list(self.g.nodes) if self.g.degree(node) == 0]
            )
        return doomed

    def add_triples(self, triples: list[dict[str, Any]]) -> None:
        for triple in triples:
            self.add_triple(
                triple["subject"],
                triple["relation"],
                triple["object"],
                triple.get("chunk", ""),
            )

    def neighbors(self, node: str, depth: int = 1) -> dict[str, int]:
        """Return nodes reachable within depth, treating edges as undirected."""
        return nx.single_source_shortest_path_length(
            self.g.to_undirected(), normalize_entity(node), cutoff=depth
        )

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8") as graph_file:
            json.dump(nx.node_link_data(self.g), graph_file, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "KnowledgeGraph":
        with Path(path).open(encoding="utf-8") as graph_file:
            graph_data = json.load(graph_file)
        kg = cls()
        kg.g = nx.node_link_graph(graph_data, directed=True, multigraph=True)
        return kg

    def stats(self) -> str:
        return f"{self.g.number_of_nodes()} nodes, {self.g.number_of_edges()} edges"
