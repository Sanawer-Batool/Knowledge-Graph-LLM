"""Compare graph memory with a flat last-eight-message chat history."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from src.context import build_context, count
from src.graph import KnowledgeGraph
from src.llm import call_llm
from src.retrieve import get_subgraph, match_nodes

TURN_COUNT = 36
FLAT_HISTORY_MESSAGES = 8
ASK = """Answer using only the supplied context. If the answer is not present, reply
exactly "NOT IN CONTEXT". When a later update is labeled as overriding an older source,
use the later update.

Context:
{context}

Question: {question}"""


def _simulate_turns() -> list[str]:
    turns = [
        f"Unrelated project chatter for turn {turn}: reviewed deployment notes and routine status."
        for turn in range(1, TURN_COUNT + 1)
    ]
    turns[0] = (
        "orchid-api primary region is eu-west-1. "
        "orchid-api rollback window is 15 minutes."
    )
    turns[2] = "ledger-worker retry limit is 5."
    turns[4] = "event-stream retention is 72 hours."
    turns[7] = "search-index shard count is 12."
    turns[11] = "invoice-worker retry limit is 4."
    turns[15] = "status-pipeline maintenance window is Sunday at 02:00 UTC."
    turns[19] = "orchard-db backup interval is 6 hours."
    turns[23] = (
        "Correction: orchid-api primary region is us-west-2, replacing eu-west-1."
    )
    turns[28] = "payments-api owner is team-mercury."
    turns[32] = "cache-service TTL is 45 seconds."
    return turns


def _build_simulated_memory(turns: list[str]) -> tuple[KnowledgeGraph, dict[str, str]]:
    kg = KnowledgeGraph()
    chunks = {f"turn_{index}": text for index, text in enumerate(turns, start=1)}

    kg.add_triple(
        "orchid-api", "primary_region", "eu-west-1", chunk="turn_1"
    )
    kg.add_triple("orchid-api", "rollback_window", "15 minutes", chunk="turn_1")
    kg.add_triple("ledger-worker", "retry_limit", "5", chunk="turn_3")
    kg.add_triple("event-stream", "retention", "72 hours", chunk="turn_5")
    kg.add_triple("search-index", "shard_count", "12", chunk="turn_8")
    kg.add_triple("invoice-worker", "retry_limit", "4", chunk="turn_12")
    kg.add_triple(
        "status-pipeline", "maintenance_window", "Sunday at 02:00 UTC", chunk="turn_16"
    )
    kg.add_triple("orchard-db", "backup_interval", "6 hours", chunk="turn_20")

    for subject, target, key in kg.find_conflicts(
        "orchid-api", "primary_region", "us-west-2"
    ):
        kg.supersede(subject, target, key)
    kg.add_triple(
        "orchid-api", "primary_region", "us-west-2", chunk="turn_24"
    )
    kg.add_triple("payments-api", "owner", "team-mercury", chunk="turn_29")
    kg.add_triple("cache-service", "ttl", "45 seconds", chunk="turn_33")
    return kg, chunks


def main() -> None:
    turns = _simulate_turns()
    kg, chunks = _build_simulated_memory(turns)
    messages = [
        message
        for turn in turns
        for message in (f"User: {turn}", "Assistant: Noted.")
    ]
    flat_context = "\n".join(messages[-FLAT_HISTORY_MESSAGES:])
    questions = [
        {
            "entity": "orchid-api",
            "question": "What is the current primary region of orchid-api?",
            "expected": "us-west-2",
            "context_marker": "us-west-2",
        },
        {
            "entity": "ledger-worker",
            "question": "What retry limit was set for ledger-worker?",
            "expected": "5",
            "context_marker": "retry limit is 5",
        },
    ]

    with TemporaryDirectory() as directory:
        chunks_path = Path(directory) / "chunks.json"
        chunks_path.write_text(
            json.dumps(chunks, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        results: list[dict[str, Any]] = []
        for item in questions:
            seeds = match_nodes([item["entity"]], kg)
            edges = get_subgraph(seeds, kg)
            graph_context, graph_tokens = build_context(
                edges, chunks_path=chunks_path
            )
            latest_section = graph_context.find("LATER UPDATE (overrides older sources)")
            stale_section = graph_context.find("EARLIER CONVERSATION TURN [turn_1]")
            update_precedes_source = (
                latest_section >= 0
                and stale_section >= 0
                and latest_section < stale_section
            )

            graph_answer = call_llm(
                ASK.format(context=graph_context, question=item["question"])
            )
            flat_answer = call_llm(
                ASK.format(context=flat_context, question=item["question"])
            )
            row = {
                **item,
                "graph_tokens": graph_tokens,
                "flat_tokens": count(flat_context),
                "graph_answer": graph_answer,
                "flat_last_8_messages_answer": flat_answer,
                "expected_in_graph_context": item["context_marker"] in graph_context,
                "expected_in_flat_context": item["context_marker"] in flat_context,
                "latest_update_precedes_stale_source": update_precedes_source,
            }
            results.append(row)
            print(f"\nQuestion: {item['question']}")
            print(f"  graph context: {graph_tokens} tokens | {graph_answer!r}")
            print(f"  flat last 8 messages: {row['flat_tokens']} tokens | {flat_answer!r}")
            print(
                "  expected fact in graph/flat:",
                row["expected_in_graph_context"],
                "/",
                row["expected_in_flat_context"],
            )
            if item["entity"] == "orchid-api":
                print("  later update precedes stale source:", update_precedes_source)

    output_path = Path(__file__).resolve().parents[1] / "outputs" / "scale_test.json"
    output_path.write_text(
        json.dumps(
            {
                "simulated_turns": TURN_COUNT,
                "flat_history_messages": FLAT_HISTORY_MESSAGES,
                "results": results,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nsaved scale-test results to {output_path}")


if __name__ == "__main__":
    main()
