import os
from dotenv import load_dotenv

load_dotenv()

# Change the model in .env (OPENAI_MODEL) without touching code
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
API_KEY = os.getenv("OPENAI_API_KEY")

GRAPH_PATH = "outputs/graph.json"
HOP_DEPTH = 2            # how many hops to expand around query entities
TOKEN_BUDGET = 1500      # max tokens of graph context per question
PRUNE_AFTER_DAYS = 30    # minimum age before stale conversation edges can be pruned
