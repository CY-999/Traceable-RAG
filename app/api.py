"""Local FastAPI boundary. Document writes stream the request body with a byte limit."""
from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StringConstraints
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException

from src.runtime.storage import Problem

ROOT = Path(__file__).resolve().parents[1]

class Question(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True,min_length=1,max_length=3000)]
    policy: Literal["original","compact","plan"] = "plan"
    history_tokens: int = Field(700,ge=0,le=1600)
    budget_micro_cny: int = Field(300000,ge=0,le=1000000)
    timeout_seconds: int = Field(85,ge=1,le=180)

class Citation(BaseModel):
    passage_id: str
    doc: str
    title: str
    source: str
    filename: str
    digest: str
    page: int | None
    start: int
    end: int
    recalled: bool
    exposed: bool
    full_read: bool
    cited: bool
    observations: list[int]
    excerpts: list[str]

class Metrics(BaseModel):
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    cny: float
    model_requests: int
    model_responses: int

class Output(BaseModel):
    raw_answer: str
    normalized_answer: str | None
    answer_status: Literal["answered","unknown","parse_error","execution_failed","budget_exhausted"]
    explanation: str
    citations: list[Citation]
    invalid_citations: list[str]
    termination: str
    loops: int
    tools: int
    evidence_counts: dict[str,int]
    revision: int | None
    history_turns: int
    seconds: float
    metrics: Metrics

class RunRecord(BaseModel):
    id: str
    session: str
    question: str
    policy: str
    state: str
    created: str
    output: Output | None

class SessionRecord(BaseModel):
    id: str
    created: str
    turns: list[RunRecord]

class TraceRecord(BaseModel):
    run_id: str
    session_id: str
    events: list[dict[str,Any]]

def create_app(path=None, *, encoder=None, client_factory=None):
    dbpath = Path(path or os.environ.get("TRACEABLE_RAG_DB") or os.environ.get("PJ2_AGENT_DB")
                  or ROOT/".runtime/application/agent.sqlite").resolve()

    @asynccontextmanager
    async def lifespan(app):
        import fcntl
        from src.runtime.service import Service

        dbpath.parent.mkdir(parents=True,exist_ok=True)
        with dbpath.with_suffix(dbpath.suffix+".lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            service = Service(dbpath,encoder,**({"client_factory":client_factory} if client_factory else {}))
            service.store.recover()
            app.state.service = service
            yield

    app = FastAPI(title="Traceable-RAG",version="1.0.0",lifespan=lifespan)

    def svc(request):
        return request.app.state.service

    def error(status, code, message):
        return JSONResponse(status_code=status,content={"error":{"code":code,"message":message}})

    @app.exception_handler(Problem)
    async def domain_error(request,exc):
        return error(exc.status,exc.code,str(exc))

    @app.exception_handler(RequestValidationError)
    async def validation_error(request,exc):
        fields = sorted({".".join(map(str,e["loc"])) for e in exc.errors()})
        return error(422,"validation_error","Invalid inputs: "+", ".join(fields))

    @app.exception_handler(HTTPException)
    async def http_error(request,exc):
        return error(exc.status_code,"http_error",str(exc.detail))

    @app.exception_handler(Exception)
    async def unhandled(request,exc):
        return error(500,"internal_error","Internal service error")

    @app.get("/health")
    def health(request: Request):
        with svc(request).store.connect() as db:
            revision = db.execute("SELECT revision FROM meta").fetchone()[0]
        return dict(status="ok",revision=revision)

    @app.get("/documents")
    def documents(request: Request):
        return svc(request).knowledge.get()

    @app.get("/documents/{doc_id}")
    def document(request: Request, doc_id: str):
        return svc(request).knowledge.get(doc_id)

    @app.put("/documents/{doc_id}",openapi_extra={"requestBody":{"required":True,"content":{
        "application/octet-stream":{"schema":{"type":"string","format":"binary"}},
        "application/pdf":{"schema":{"type":"string","format":"binary"}},
        "text/plain":{"schema":{"type":"string"}}, "text/markdown":{"schema":{"type":"string"}}}}})
    async def upload(request: Request, doc_id: str,
                     x_filename: Annotated[str,Header(min_length=1,max_length=150)],
                     x_source: Annotated[str,Header(max_length=500)] = "",
                     x_title: Annotated[str,Header(max_length=200)] = ""):
        from src.runtime.knowledge import MAX_BYTES

        body = bytearray()
        async for b in request.stream():
            if len(body)+len(b)>MAX_BYTES:
                raise Problem(413,"document_large","Upload exceeds 12 MiB")
            body.extend(b)
        return await run_in_threadpool(svc(request).knowledge.put,doc_id,x_filename,x_title or x_filename,x_source,bytes(body))

    @app.delete("/documents/{doc_id}")
    def delete(request: Request, doc_id: str):
        svc(request).knowledge.delete(doc_id)
        return dict(deleted=doc_id)

    @app.post("/sessions",response_model=SessionRecord,status_code=201)
    def create_session(request: Request):
        return svc(request).store.session()

    @app.get("/sessions/{sid}",response_model=SessionRecord)
    def session(request: Request,sid: str):
        return svc(request).store.session(sid)

    @app.post("/sessions/{sid}/turns",response_model=RunRecord)
    def ask(request: Request,sid: str,question: Question):
        return svc(request).ask(sid,question.question,question.policy,question.history_tokens,
                                question.budget_micro_cny,question.timeout_seconds)

    @app.get("/sessions/{sid}/runs/{rid}",response_model=RunRecord)
    def result(request: Request,sid: str,rid: str):
        return svc(request).store.run(sid,rid)

    @app.get("/sessions/{sid}/runs/{rid}/trace",response_model=TraceRecord)
    def trace(request: Request,sid: str,rid: str):
        return dict(run_id=rid,session_id=sid,events=svc(request).store.trace(sid,rid))

    return app

app = create_app()
