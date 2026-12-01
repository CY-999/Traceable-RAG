"""Transactional document/index management with stable numeric passage IDs."""
import hashlib
import io
import re
import threading
from pathlib import Path
from urllib.parse import urlsplit

from src.runtime.shared import ENCODER
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from src.runtime.storage import Problem, timestamp

MAX_BYTES = 12 * 1024 * 1024
MAX_PAGES = 150

class Encoder:
    def __init__(self):
        self.lock = threading.Lock()
        self.model = None

    def encode(self, texts, **kwargs):
        with self.lock:
            if self.model is None:
                self.model = SentenceTransformer(str(ENCODER), device="cpu", local_files_only=True)
            return self.model.encode(texts, **kwargs)

def sections(filename, raw):
    suffix = Path(filename).suffix.lower()
    try:
        if suffix == ".pdf":
            pages = PdfReader(io.BytesIO(raw)).pages
            if len(pages) > MAX_PAGES:
                raise Problem(413, "document_large", "PDF exceeds 150 pages")
            return [(i, " ".join((page.extract_text() or "").split())) for i, page in enumerate(pages, 1)]
        if suffix in (".md", ".txt"):
            return [(None, raw.decode("utf-8-sig").replace("\r\n", "\n"))]
    except Problem:
        raise
    except Exception as exc:
        raise Problem(422, "document_parse", "Could not extract text from document") from exc
    raise Problem(415, "document_format", "Supported formats are PDF, Markdown and UTF-8 TXT")

def passages(text):
    start = 0
    while start < len(text):
        end = min(len(text), start + 1300)
        if end < len(text):
            choices = [text.rfind(boundary, start + 650, end) for boundary in ("\n\n", ". ", "\n", " ")]
            boundary = next((i for i in choices if i >= 0), end - 1)
            end = boundary + 1
        raw = text[start:end]
        content = raw.strip()
        if content:
            offset = start + len(raw) - len(raw.lstrip())
            yield offset, offset + len(content), content
        start = end

class Knowledge:
    def __init__(self, store, encoder):
        self.store, self.encoder = store, encoder

    def put(self, doc, filename, title, source, raw):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", doc):
            raise Problem(422, "document_id", "Use 1–64 letters, digits, underscores or hyphens")
        if len(raw) > MAX_BYTES:
            raise Problem(413, "document_large", "Upload exceeds 12 MiB")
        if source:
            try:
                parts = urlsplit(source)
                if parts.scheme not in {"https", "http"} or not parts.hostname or parts.username or parts.password:
                    raise ValueError()
            except ValueError as exc:
                raise Problem(422, "source_url", "Provide an HTTP(S) source URL without credentials") from exc
        sig = hashlib.sha256(raw).hexdigest()
        with self.store.connect() as db:
            before = db.execute("SELECT * FROM docs WHERE id=?", (doc,)).fetchone()
        if before and (before["digest"], before["filename"], before["title"], before["source"]) == (sig, filename, title, source):
            return self.get(doc)
        chunks = [(page, start, end, content) for page, text in sections(filename, raw)
                  for start, end, content in passages(text)]
        if not chunks:
            raise Problem(422, "empty_document", "Document has no extractable text")
        if len(chunks) > 1600:
            raise Problem(413, "document_large", "Document exceeds 1600 passages")
        sentences = [[s.strip() for s in re.split(r"[.!?\n]+", c[3]) if len(s.strip()) > 10] or [c[3]]
                     for c in chunks]
        vectors = iter(np.asarray(self.encoder.encode([s for group in sentences for s in group],
                           batch_size=16, normalize_embeddings=True, show_progress_bar=False), dtype="<f4"))
        with self.store.connect(write=True) as db:
            current = db.execute("SELECT * FROM docs WHERE id=?", (doc,)).fetchone()
            if current != before:
                raise Problem(409, "document_changed", "Document changed during indexing, retry the update")
            db.execute("DELETE FROM docs WHERE id=?", (doc,))
            db.execute("INSERT INTO docs VALUES (?, ?, ?, ?, ?, ?)", (doc, title, source, filename, sig, timestamp()))
            for record, group in zip(chunks, sentences):
                cid = db.execute("INSERT INTO chunks(doc,page,start,end,content) VALUES (?,?,?,?,?)", (doc,*record)).lastrowid
                db.executemany("INSERT INTO sentences VALUES (?,?,?,?)",
                               ((cid,i,s,next(vectors).tobytes()) for i,s in enumerate(group)))
            db.execute("UPDATE meta SET revision=revision+1")
        return self.get(doc)

    def get(self, doc=None):
        with self.store.connect() as db:
            if doc is None:
                return [dict(r) for r in db.execute("SELECT * FROM docs ORDER BY id")]
            result = db.execute("SELECT * FROM docs WHERE id=?", (doc,)).fetchone()
            if not result:
                raise Problem(404, "document_missing", "Document does not exist")
            chunks = db.execute("SELECT id, page, start, end, content FROM chunks WHERE doc=? ORDER BY id", (doc,))
            return dict(result, passages=[dict(c) for c in chunks])

    def delete(self, doc):
        with self.store.connect(write=True) as db:
            if db.execute("DELETE FROM docs WHERE id=?", (doc,)).rowcount == 0:
                raise Problem(404, "document_missing", "Document does not exist")
            db.execute("UPDATE meta SET revision=revision+1")

    def snapshot(self):
        with self.store.connect() as db:
            version = db.execute("SELECT revision FROM meta").fetchone()[0]
            rows = db.execute("SELECT c.*,d.title,d.source,d.filename,d.digest FROM chunks c JOIN docs d ON d.id=c.doc ORDER BY c.id")
            chunks = {str(r["id"]): dict(r) for r in rows}
            rows = list(db.execute("SELECT * FROM sentences ORDER BY chunk,ordinal"))
        vectors = np.stack([np.frombuffer(r["vector"], dtype="<f4") for r in rows]) if rows else np.empty((0, 384), dtype=np.float32)
        return version, chunks, [r["text"] for r in rows], [str(r["chunk"]) for r in rows], vectors
