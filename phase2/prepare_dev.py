"""Freeze a stratified sample; materialize independent candidate pools and indices."""
import hashlib
import json
import os
import pickle
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "upstream/arag/scripts"))
sys.path.insert(0, str(ROOT / "scripts"))
from build_index import split_sentences
from prepare import DEV, fetch, save

DATA = Path("phase2/data")
SEED = 20261130
ENCODER = "data/all-MiniLM-L6-v2"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    from sentence_transformers import SentenceTransformer
    source = DATA / "dev.jsonl"
    fetch(DEV, source)
    if digest(source) != "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b":
        raise ValueError("Pinned MuSiQue dev checksum mismatch")
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    excluded = json.loads(Path("data/benchmark-questions.json").read_text()) + json.loads(Path("data/questions.json").read_text())
    ids = {(r.get("id") or r["qid"]).removeprefix("musique_") for r in excluded}
    norm = lambda s: " ".join(s.casefold().split())
    questions = {norm(r["question"]) for r in excluded}
    by_hop = defaultdict(list)
    for r in sorted(rows, key=lambda item: item["id"]):
        key = norm(r["question"])
        if r["answerable"] and r["id"] not in ids and key not in questions:
            by_hop[len(r["question_decomposition"])].append(r)
            ids.add(r["id"])
            questions.add(key)
    rng = random.Random(SEED)
    selected = []
    repeat = []
    for hop, count in [(2, 20), (3, 10), (4, 10)]:
        group = rng.sample(by_hop[hop], count)
        selected.extend(group)
        repeat.extend(r["id"] for r in group[:2])
    rng.shuffle(selected)
    labels, public, hashes = {}, [], {}
    os.environ["HF_HUB_OFFLINE"] = "1"
    model = SentenceTransformer(ENCODER, device="cpu")
    for r in selected:
        qid = r["id"]
        paras = r["paragraphs"]
        chunks = [{"id": str(p["idx"]), "text": p["title"] + "\n" + p["paragraph_text"]} for p in paras]
        lookup = {p["id"]: p for p in chunks}
        assert len(lookup) == len(paras)
        folder = DATA / "pools" / qid
        folder.mkdir(parents=True, exist_ok=True)
        save(folder / "chunks.json", chunks)
        pairs = [(s, c["id"]) for c in chunks for s in split_sentences(c["text"])]
        sentences, parents = map(list, zip(*pairs))
        vectors = model.encode(sentences, batch_size=16, normalize_embeddings=True, show_progress_bar=False)
        index = dict(sentences=sentences, sentence_to_chunk=parents, embeddings=vectors, chunks=lookup, model_name=ENCODER)
        (folder / "sentence_index.pkl").write_bytes(pickle.dumps(index))
        hashes[qid] = {n: digest(folder / n) for n in ("chunks.json", "sentence_index.pkl")}
        public.append(dict(qid=qid, question=r["question"]))
        labels[qid] = dict(answer=r["answer"], aliases=r["answer_aliases"], hops=len(r["question_decomposition"]),
                           steps=r["question_decomposition"], support=[str(p["idx"]) for p in paras if p["is_supporting"]])
    save(DATA / "tasks.json", public)
    save(DATA / "labels.json", labels)
    save(DATA / "manifest.json", dict(seed=SEED, source=DEV, source_sha256=digest(source), total=len(rows),
           eligible={str(h): len(v) for h,v in by_hop.items()}, qids=[r["qid"] for r in public],
           repeat=repeat, pools=hashes, encoder_weights_sha256=digest(Path(ENCODER) / "model.safetensors"),
           tasks_sha256=digest(DATA / "tasks.json"), labels_sha256=digest(DATA / "labels.json")))
    print("Selected", Counter(r["hops"] for r in labels.values()), "from", len(rows), flush=True)

if __name__ == "__main__":
    prepare()
