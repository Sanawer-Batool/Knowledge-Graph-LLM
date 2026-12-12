"""Update graph memory from conversation turns and supersede replaced facts."""

import json
import re
from pathlib import Path
from typing import Any

from src.extract import SYSTEM, TRIPLE_PROMPT, _parse_json
from src.graph import KnowledgeGraph
from src.llm import call_llm

JUDGE = """Old fact: {old}
New fact: {new}
Does the new fact REPLACE the old one (they can't both be true now)? Answer only YES or NO."""


def update_from_turn(
    user_msg: str,
    assistant_msg: str,
    kg: KnowledgeGraph,
    turn_id: int | str,
    chunks_path: str | Path = "outputs/chunks.json",
) -> list[dict[str, str]]:
    """Extract turn facts, judge conflicting facts, and preserve the turn source."""
    conversation_text = f"User: {user_msg}\nAssistant: {assistant_msg}"
    chunk_file_path = Path(chunks_path)
    with chunk_file_path.open(encoding="utf-8") as chunks_file:
        chunks: Any = json.load(chunks_file)
    if not isinstance(chunks, dict) or not all(
        isinstance(chunk_id, str) and isinstance(text, str)
        for chunk_id, text in chunks.items()
    ):
        raise ValueError("chunks file must contain a JSON object of string IDs to text")

    chunk_id = f"turn_{turn_id}"
    chunks[chunk_id] = conversation_text
    chunk_file_path.write_text(
        json.dumps(chunks, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    known_entities = ", ".join(sorted(kg.g.nodes)[:200])
    prompt = TRIPLE_PROMPT.format(
        entities=known_entities,
        heading="conversation",
        chunk=conversation_text,
    )
    data = _parse_json(call_llm(prompt, system=SYSTEM, max_tokens=3000))
    triples = data.get("triples", []) if isinstance(data, dict) else []
    if not isinstance(triples, list):
        print("  ! invalid triples list from LLM, skipping turn extraction")
        return []

    added: list[dict[str, str]] = []
    for candidate in triples:
        if not isinstance(candidate, dict) or not all(
            isinstance(candidate.get(key), str) and candidate[key].strip()
            for key in ("subject", "relation", "object")
        ):
            continue

        subject = candidate["subject"].strip()
        relation = candidate["relation"].strip()
        obj = candidate["object"].strip()
        for old_subject, old_target, edge_key in kg.find_conflicts(
            subject, relation, obj
        ):
            old_relation = kg.g[old_subject][old_target][edge_key]["relation"]
            old_fact = f"{old_subject} {old_relation} {old_target}"
            new_fact = f"{subject} {relation} {obj}"
            verdict = call_llm(JUDGE.format(old=old_fact, new=new_fact)).strip().upper()
            verdict_word = re.match(r"^(YES|NO)\b", verdict)
            if verdict_word is None:
                print(f"  ! unclear conflict judgment {verdict!r}; keeping {old_fact}")
            elif verdict_word.group(1) == "YES":
                kg.supersede(old_subject, old_target, edge_key)
                print(f"  ~ superseded: {old_fact}")

        kg.add_triple(subject, relation, obj, chunk=chunk_id)
        added.append(
            {
                "subject": subject,
                "relation": relation,
                "object": obj,
                "chunk": chunk_id,
            }
        )
    return added
