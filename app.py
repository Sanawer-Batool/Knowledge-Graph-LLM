"""Streamlit demo for graph-backed conversational memory."""

import json
import re
from html import escape
from pathlib import Path
from typing import Any

import streamlit as st
from pyvis.network import Network

from src.config import GRAPH_PATH as CONFIG_GRAPH_PATH
from src.context import build_context
from src.graph import KnowledgeGraph
from src.llm import call_llm
from src.memory import update_from_turn
from src.retrieve import get_subgraph, match_nodes, query_entities

ROOT = Path(__file__).resolve().parent
GRAPH_FILE = ROOT / CONFIG_GRAPH_PATH
CHUNKS_FILE = ROOT / "outputs" / "chunks.json"
COMPARISON_FILE = ROOT / "outputs" / "comparison.json"
SCALE_TEST_FILE = ROOT / "outputs" / "scale_test.json"

st.set_page_config(page_title="KG Context Manager", layout="wide")
st.markdown(
    """
    <style>
    .block-container {
        max-width: 1440px;
        padding-top: 2.25rem;
        padding-bottom: 3rem;
    }
    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(148, 163, 184, 0.16);
    }
    [data-testid="stSidebar"] [data-testid="stMetric"] {
        padding: 0.75rem 0.85rem;
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 0.8rem;
        background: rgba(148, 163, 184, 0.06);
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.78rem;
        letter-spacing: 0.02em;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.45rem;
    }
    .app-heading {
        margin: 0.25rem 0 1.75rem;
    }
    .app-eyebrow {
        color: #60a5fa;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
    }
    .app-heading h1 {
        margin: 0.4rem 0 0.35rem;
        font-size: clamp(2rem, 3vw, 2.65rem);
        font-weight: 650;
        letter-spacing: -0.045em;
    }
    .app-heading p {
        margin: 0;
        color: #94a3b8;
        font-size: 1rem;
    }
    [data-baseweb="tab-list"] {
        gap: 0.6rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.18);
    }
    [data-baseweb="tab"] {
        height: 3rem;
        padding: 0 1rem;
        font-weight: 600;
    }
    [data-testid="stButton"] button {
        border-radius: 0.65rem;
        font-weight: 600;
    }
    [data-testid="stChatMessage"] {
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 0.9rem;
        padding: 1rem;
    }
    </style>
    <div class="app-heading">
        <div class="app-eyebrow">Knowledge systems · interactive demo</div>
        <h1>Knowledge graph memory</h1>
        <p>Explore how conversations become connected, retrievable context.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


def _existing_turn_count() -> int:
    with CHUNKS_FILE.open(encoding="utf-8") as chunks_file:
        chunks: Any = json.load(chunks_file)
    if not isinstance(chunks, dict):
        raise ValueError("chunks file must contain a JSON object")
    turn_numbers = [
        int(match.group(1))
        for chunk_id in chunks
        if isinstance(chunk_id, str)
        if (match := re.fullmatch(r"turn_(\d+)", chunk_id))
    ]
    return max(turn_numbers, default=0)


if "kg" not in st.session_state:
    st.session_state.kg = KnowledgeGraph.load(GRAPH_FILE)
if "history" not in st.session_state:
    st.session_state.history = []
if "turn" not in st.session_state:
    st.session_state.turn = _existing_turn_count()

kg = st.session_state.kg
st.sidebar.markdown("### KG Context")
st.sidebar.caption("Knowledge graph workspace")
sidebar_nodes, sidebar_edges = st.sidebar.columns(2)
sidebar_nodes.metric("Nodes", kg.g.number_of_nodes())
sidebar_edges.metric("Edges", kg.g.number_of_edges())
if st.sidebar.button("Reload graph from disk"):
    st.session_state.kg = KnowledgeGraph.load(GRAPH_FILE)
    st.rerun()

tab_chat, tab_graph, tab_results = st.tabs(["Chat", "Graph", "Results"])

with tab_chat:
    st.subheader("Ask your graph")
    st.caption("Answers are grounded in retrieved graph facts and source text.")
    if not st.session_state.history:
        st.info("Ask a question to retrieve relevant facts from the knowledge graph.")

    for item in st.session_state.history:
        st.chat_message("user").write(item["question"])
        answer_column, details_column = st.columns([3, 2])
        with answer_column:
            with st.chat_message("assistant"):
                st.write(item["answer"])
                if item["added"]:
                    st.info(
                        "Memory updated: "
                        + "; ".join(
                            f'{triple["subject"]} {triple["relation"]} '
                            f'{triple["object"]}'
                            for triple in item["added"]
                        )
                    )
                if item["superseded"]:
                    st.warning(
                        "Superseded: "
                        + "; ".join(
                            f'{event["s"]} {event["r"]} {event["o"]}'
                            for event in item["superseded"]
                        )
                    )
        with details_column:
            st.caption(
                f'{item["tokens"]} context tokens · '
                f'{len(item["entities"])} entities · {len(item["edges"])} edges'
            )
            st.write("Entities:", item["entities"])
            st.write("Matched nodes:", item["matched_nodes"])
            st.dataframe(
                [
                    {key: edge[key] for key in ("s", "r", "o", "hop", "chunk")}
                    for edge in item["edges"]
                ],
                hide_index=True,
                width="stretch",
            )
            with st.expander("Context sent to the model"):
                st.text(item["context"])
            if item["superseded"]:
                st.caption("Superseded events")
                st.dataframe(item["superseded"], hide_index=True)

    question = st.chat_input("Ask something, or tell it a correction")
    if question:
        st.chat_message("user").write(question)
        entities = query_entities(question)
        matched_nodes = match_nodes(entities, kg)
        edges = get_subgraph(matched_nodes, kg)
        context, tokens = build_context(edges, chunks_path=CHUNKS_FILE, kg=kg)

        recent_history = "\n".join(
            f'{role}: {message}'
            for item in st.session_state.history[-2:]
            for role, message in (
                ("User", item["question"]),
                ("Assistant", item["answer"]),
            )
        )
        answer = call_llm(
            f"Context:\n{context}\n\nRecent chat:\n{recent_history}\n\nUser: {question}"
        )

        previous_superseded = {
            (subject, target, key)
            for subject, target, key, data in kg.g.edges(keys=True, data=True)
            if data.get("superseded")
        }
        st.session_state.turn += 1
        added = update_from_turn(
            question,
            answer,
            kg,
            st.session_state.turn,
            chunks_path=CHUNKS_FILE,
        )
        superseded = []
        for subject, target, key, data in kg.g.edges(keys=True, data=True):
            if data.get("superseded") and (subject, target, key) not in previous_superseded:
                superseded.append(
                    {
                        "s": subject,
                        "r": data["relation"],
                        "o": target,
                        "superseded_at": data.get("superseded_at", ""),
                    }
                )
        kg.save(GRAPH_FILE)
        st.session_state.history.append(
            {
                "question": question,
                "answer": answer,
                "entities": entities,
                "matched_nodes": sorted(matched_nodes),
                "edges": edges,
                "context": context,
                "tokens": tokens,
                "added": added,
                "superseded": superseded,
            }
        )
        st.rerun()

with tab_graph:
    st.subheader("Explore the knowledge graph")
    st.caption(
        "Drag nodes to explore connections. Hover over an edge to inspect its relation."
    )
    graph_nodes, graph_edges = st.columns(2)
    graph_nodes.metric("Entities", kg.g.number_of_nodes())
    graph_edges.metric("Relationships", kg.g.number_of_edges())

    network = Network(
        height="700px",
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
            label=node if len(node) <= 18 else f"{node[:15]}…",
            title=escape(node, quote=True),
            size=min(22, 10 + degree * 1.5),
            color={
                "background": "#3b82f6",
                "border": "#93c5fd",
                "highlight": {"background": "#2563eb", "border": "#bfdbfe"},
            },
            font={
                "color": "#e2e8f0",
                "size": 12,
            },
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
    for subject, obj, data in kg.g.edges(data=True):
        superseded = bool(data.get("superseded"))
        network.add_edge(
            subject,
            obj,
            label="",
            title=escape(data["relation"], quote=True),
            color="#fb7185" if superseded else "#64748b",
            dashes=superseded,
            width=1.2,
        )
    network.set_options(
        """
        {
          "layout": {
            "improvedLayout": true,
            "randomSeed": 42
          },
          "interaction": {
            "hover": true,
            "navigationButtons": false,
            "keyboard": true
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
    if kg.g.number_of_nodes():
        graph_html = network.generate_html().replace(
            "drawGraph();",
            """drawGraph();
            network.on("stabilizationIterationsDone", function () {
                network.fit({ animation: false });
            });
            network.on("resize", function () {
                network.fit({ animation: false });
            });
            window.setTimeout(function () {
                network.fit({ animation: false });
            }, 1200);""",
            1,
        )
        with st.container(border=True):
            st.iframe(
                graph_html,
                height=720,
                alt="Interactive knowledge graph",
            )
        st.caption(
            "Scroll to zoom and drag to pan. Hover over nodes and relationships for "
            "details; dashed pink edges indicate superseded facts."
        )
    else:
        st.info("The graph is empty. Add source material or start a chat to populate it.")

with tab_results:
    st.subheader("Evaluation results")
    st.caption("Compare answer context size and retrieval performance.")
    try:
        with COMPARISON_FILE.open(encoding="utf-8") as results_file:
            comparison = json.load(results_file)
        st.subheader("Full text vs graph context")
        st.dataframe(
            [
                {
                    "question": row["question"][:70],
                    "full text tok": row["full_text"]["tokens"],
                    "graph + chunks tok": row["graph+chunks"]["tokens"],
                    "graph only tok": row["graph_only"]["tokens"],
                }
                for row in comparison
            ],
            hide_index=True,
            width="stretch",
        )
    except FileNotFoundError:
        st.write("Run `python scripts/compare.py` first.")

    try:
        with SCALE_TEST_FILE.open(encoding="utf-8") as results_file:
            scale_test = json.load(results_file)
        st.subheader("Scale test (graph vs last-8-messages window)")
        st.json(scale_test)
    except FileNotFoundError:
        st.write("Run `python -m scripts.scale_test` first.")
