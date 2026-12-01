"""Paths shared by the held-out benchmark and its offline verification tools."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "configs/benchmark-protocol.json"
FREEZE = ROOT / "configs/benchmark-freeze.json"
SELECTION = ROOT / "configs/benchmark-selection.json"
PUBLISHED = ROOT / "results/benchmark"
DATA = ROOT / "data/evaluation"
OUT = ROOT / ".runtime/evaluation"


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    from src.provenance import verify_freeze
    verify_freeze(FREEZE)


P = load(PROTOCOL)
