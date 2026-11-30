"""Bind the installed upstream and the frozen prompts without changing either."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(ROOT / ".cache/tiktoken"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from phase3.runtime import P, prior, COMPACT, PLAN  # also initializes phase2 import paths

POLICIES = {"original": prior.AGENT, "compact": prior.AGENT + COMPACT,
            "plan": prior.AGENT + COMPACT + PLAN}
ENCODER = ROOT / "data/all-MiniLM-L6-v2"
