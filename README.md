# kg-context

A small LLM context management system built on a knowledge graph.
Instead of stuffing full chat history or documents into the prompt, we store
knowledge as (subject, relation, object) triples in a graph and pull only the
relevant subgraph into the context for each question.

## Pipeline
1. `extract.py`  : text -> triples (LLM)
2. `graph.py`    : triples -> NetworkX graph (normalize, update, save/load)
3. `retrieve.py` : question -> entities -> k-hop subgraph
4. `context.py`  : subgraph -> ranked, token-budgeted prompt text
5. `memory.py`   : update graph after each chat turn, handle contradictions

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add your OpenAI API key
```

## Run
```bash
python scripts/build_graph.py   # extract triples from data/sample.txt, save graph
python scripts/chat.py          # chat with graph-backed memory
python scripts/compare.py       # full-text vs graph context
python -m scripts.scale_test   # graph memory vs a flat recent-history window
streamlit run app.py            # interactive chat, graph, and results demo
```

## Streamlit demo

Install dependencies with `pip install -r requirements.txt`, then run
`streamlit run app.py`. The app has Chat, Graph, and Results tabs. Chat displays
the answer alongside retrieved entities, graph edges, context tokens, and any
facts superseded during that turn. Graph highlights superseded edges with
dashed red lines; Results reads `outputs/comparison.json` and
`outputs/scale_test.json`.

The chat tab updates `outputs/graph.json` and `outputs/chunks.json`. Back up
both files before a demo if you want to preserve the original data, and restore
them afterward:

```powershell
Copy-Item outputs\graph.json outputs\graph.backup.json
Copy-Item outputs\chunks.json outputs\chunks.backup.json
# After the demo:
Copy-Item outputs\graph.backup.json outputs\graph.json
Copy-Item outputs\chunks.backup.json outputs\chunks.json
```

To show superseding, ask the Intrastat warranty-replacement question, correct
the arrival code from 22 to 23, then ask again and show the Graph tab.

<img width="959" height="539" alt="Screenshot 2026-12-12 194705" src="https://github.com/user-attachments/assets/8c02a9fb-7201-49c8-b5ff-64d431952815" />

<img width="958" height="539" alt="Screenshot 2026-12-12 194910" src="https://github.com/user-attachments/assets/1a70bb53-7b5d-4f09-b9aa-bb8767c37348" />


<img width="959" height="539" alt="Screenshot 2026-12-12 194917" src="https://github.com/user-attachments/assets/c51336e3-ddc0-4285-bebd-874aac63e533" />


<img width="959" height="539" alt="Screenshot 2026-12-12 195015" src="https://github.com/user-attachments/assets/4815abb2-10a0-4e19-91f0-688e91fce71f" />

<img width="959" height="539" alt="Screenshot 2026-12-12 195037" src="https://github.com/user-attachments/assets/60c736cc-f449-44d1-86a9-bd0e2e7e7f72" />



## Findings

- In the initial eight-question comparison, full text averaged 1,381 tokens. Graph plus source chunks averaged 490 tokens (about 65% fewer), but scored 3 correct, 3 partial, and 2 wrong versus full text's 7 correct and 1 partial. Graph-only averaged 249 tokens and scored 1 correct, 4 partial, and 3 wrong. Aggregation and extraction-gap questions were weak points.
- Per-question comparison results (manual answer scores: C = correct, P = partial, W = wrong):

| Q | Topic | Full text (tokens / score) | Graph + chunks (tokens / score) | Graph only (tokens / score) |
|---|---|---:|---:|---:|
| 1 | W1 classification and failed-task count | 1,381 / P | 390 / W | 97 / W |
| 2 | Intrastat warranty replacement code | 1,381 / C | 154 / C | 45 / P |
| 3 | W1 and WIP-002 | 1,381 / C | 513 / P | 289 / P |
| 4 | W2 and bun-sourcemap-leak | 1,381 / C | 565 / P | 256 / P |
| 5 | kv-live-surgery outage | 1,381 / C | 652 / C | 358 / C |
| 6 | Testing behavior across incidents | 1,381 / C | 902 / P | 586 / W |
| 7 | Evidence needed for W2 and W3 | 1,381 / C | 618 / C | 317 / P |
| 8 | Trial coverage across fifteen trials | 1,381 / C | 128 / W | 45 / W |

- Source-chunk expansion recovered the Intrastat code-23 fact even though triple extraction had missed it. This is a graph-text hybrid: the graph identifies relevant sections, while their raw text supplies details.
- Superseding an old edge works, but its source text can still contain stale facts. Context assembly now labels and places the latest turn update before older source text. A seeded correction test superseded code 22, presented the update first, and answered code 23.
- In a synthetic 36-turn retrieval test, graph memory answered two early-turn questions that were absent from the flat last-eight-message window. The graph contexts used 91 and 33 tokens; the flat contexts used 84 each and answered “NOT IN CONTEXT.” This tests retrieval across a history window, not LLM extraction or ingestion quality.
- Retrieved conversation edges record a retrieval count and last-retrieved timestamp. `KnowledgeGraph.prune()` defaults to a 30-day dry run; it considers old superseded edges and never-retrieved conversation edges, while protecting original document edges from the never-retrieved rule. Review the printed candidates before explicitly calling `kg.prune(dry_run=False)` to remove them.

## Limitations

- Triple extraction can miss facts or attach them to incomplete or inconsistent entities.
- Aggregation questions, such as Q8's trial counts, are poorly served by the current graph retrieval.
- Entity lookup relies on substring matching, which can miss variants or match unrelated names.
- Memory updates make an LLM judge call for each conflicting edge, adding latency and API cost.
