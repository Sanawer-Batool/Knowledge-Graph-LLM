"""Print graph triples whose subject or object contains any supplied term."""

import sys

from src.config import GRAPH_PATH
from src.graph import KnowledgeGraph


def main() -> None:
    kg = KnowledgeGraph.load(GRAPH_PATH)
    terms = [term.lower() for term in sys.argv[1:]]

    for subject, obj, data in kg.g.edges(data=True):
        if any(term in subject or term in obj for term in terms):
            print(
                f"[{data['chunk']}] {subject} --{data['relation']}--> {obj}"
            )


if __name__ == "__main__":
    main()
