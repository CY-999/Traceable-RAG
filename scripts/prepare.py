"""Prepare a pinned MuSiQue dev sample and the exact local encoder assets."""
import hashlib
import json
import subprocess
from pathlib import Path

DATA = Path("data")
DEV = "https://huggingface.co/datasets/dgslibisey/MuSiQue/resolve/c8f4f8c9465fb69d31a8eae894c3fd509c4ca321/musique_ans_v1.0_dev.jsonl"
BENCH = "https://huggingface.co/datasets/Ayanami0730/rag_test/resolve/b9198a5a8702cc35c6df7542529357a9af95d928/musique/questions.json"
MODEL = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/"
FILES = ["modules.json", "1_Pooling/config.json", "config.json", "config_sentence_transformers.json",
         "sentence_bert_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
         "vocab.txt", "model.safetensors"]
ENCODER = DATA / "all-MiniLM-L6-v2"


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def fetch(url, path, byte_range=None):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    args = ["curl", "-fsSL", "--retry", "2", "--connect-timeout", "15", "--max-time", "240"]
    if byte_range:
        args.extend(["--range", byte_range])
    subprocess.run([*args, url, "-o", str(partial)], check=True)
    partial.replace(path)


def prepare_data():
    prefix = DATA / "dev-prefix.jsonl.partdata"
    bench = DATA / "benchmark-questions.json"
    fetch(DEV, prefix, "0-524287")
    fetch(BENCH, bench)
    def normalize(text):
        return " ".join(text.casefold().split())

    official = json.loads(bench.read_text())
    heldout = {normalize(q["question"]) for q in official}
    heldout_ids = {q["id"].removeprefix("musique_") for q in official}
    rows = []
    for line in prefix.read_bytes().splitlines()[:-1]:
        row = json.loads(line)
        if row["answerable"] and row["id"] not in heldout_ids and normalize(row["question"]) not in heldout:
            rows.append(row)
        if len(rows) == 5:
            break
    if len({r["id"] for r in rows}) != 5:
        raise ValueError("Insufficient unique dev rows after benchmark exclusion")
    # Assign stable IDs independently of the answer and of supporting-paragraph labels.
    passages = sorted({p["title"] + "\n" + p["paragraph_text"] for r in rows for p in r["paragraphs"]})
    ids = {p: str(i) for i, p in enumerate(passages)}
    save(DATA / "chunks.json", [{"id": ids[p], "text": p} for p in passages])
    questions = []
    for row in rows:
        support = [ids[p["title"] + "\n" + p["paragraph_text"]] for p in row["paragraphs"] if p["is_supporting"]]
        questions.append(dict(qid=row["id"], question=row["question"], answer=row["answer"], supporting_ids=support))
    save(DATA / "questions.json", questions)
    save(DATA / "manifest.json", dict(dev=DEV, excluded_questions=BENCH, encoder=MODEL, qids=[q["qid"] for q in questions],
                                      chunks=len(passages), input_paragraphs=sum(len(r["paragraphs"]) for r in rows),
                                      sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                              [prefix, bench, DATA / "chunks.json", DATA / "questions.json"]}))


if __name__ == "__main__":
    prepare_data()
    for name in FILES:
        fetch(MODEL + name, ENCODER / name)
    tokenizer = Path(".cache/tiktoken/fb374d419588a4632f3f557e76b4b70aebbca790")
    fetch("https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken", tokenizer)
    for path, expected in [
        (tokenizer, "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"),
        (ENCODER / "model.safetensors", "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"),
    ]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"checksum mismatch: {path}")
