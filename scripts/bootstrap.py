"""Restore the pinned upstream checkout and downloadable runtime assets."""
import argparse
import hashlib
from pathlib import Path
import subprocess

if __package__:
    from .prepare import ENCODER, FILES, MODEL, fetch
else:
    from prepare import ENCODER, FILES, MODEL, fetch

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream/arag"
REVISION = "a44de6b2216bf6791979c4b6ac4ae106212fa1a6"
ORIGIN = "https://github.com/Ayanami0730/arag.git"


def upstream():
    if not UPSTREAM.exists():
        UPSTREAM.parent.mkdir(exist_ok=True)
        subprocess.run(["git", "clone", "--no-checkout", ORIGIN, str(UPSTREAM)], check=True)
        subprocess.run(["git", "-C", str(UPSTREAM), "checkout", "--detach", REVISION], check=True)
    head = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    if head != REVISION:
        raise SystemExit(f"Expected A-RAG {REVISION}, found {head}")


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch: {path.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-only", action="store_true")
    parser.add_argument("--corpus", action="store_true", help="also fetch the five original demo documents")
    args = parser.parse_args()
    upstream()
    if args.upstream_only:
        return
    for name in FILES:
        fetch(MODEL + name, ROOT / ENCODER / name)
    verify(ROOT / ENCODER / "model.safetensors",
           "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db")
    tokenizer = ROOT / ".cache/tiktoken/fb374d419588a4632f3f557e76b4b70aebbca790"
    fetch("https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken", tokenizer)
    verify(tokenizer, "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d")
    if args.corpus:
        import json
        corpus = ROOT / "data/corpus"
        for row in json.loads((ROOT / "configs/corpus-manifest.json").read_text()):
            url = row["source"].replace("arxiv.org/abs/", "arxiv.org/pdf/").replace(
                "github.com/Ayanami0730/arag/blob/", "raw.githubusercontent.com/Ayanami0730/arag/")
            path = corpus / row["file"]
            fetch(url, path)
            verify(path, row["sha256"])


if __name__ == "__main__":
    main()
