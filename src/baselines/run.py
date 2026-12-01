"""Evaluate retrieval baselines against per-question candidate pools."""
import argparse
import copy
import fcntl
import hashlib
import json
import os
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
os.environ.update(HF_HUB_OFFLINE="1", HF_HOME=str(ROOT / ".cache/huggingface"),
                  TIKTOKEN_CACHE_DIR=str(ROOT / ".cache/tiktoken"))
from arag import BaseAgent, ToolRegistry
from arag.core.context import AgentContext
from arag.tools.keyword_search import KeywordSearchTool
from arag.tools.read_chunk import ReadChunkTool
from arag.tools.semantic_search import SemanticSearchTool
from scripts.provider import BJ, append, balance, get, session
from src.baselines.transport import OUT, Transport

DATA = Path("data/baselines")
CONFIG = json.loads(Path("configs/baseline-protocol.json").read_text())
FORMAT = ('When giving your final response, use the first line "Answer: <short exact answer>" '
          'and the following lines "Evidence: <brief factual chain with [ID] after each supported claim>". '
          'Use only the provided corpus. If it is insufficient, answer UNKNOWN and identify the missing link.')
READER = "Answer the question from the supplied document passages. " + FORMAT
AGENT = Path("upstream/arag/src/arag/agent/prompts/default.txt").read_text() + "\n" + FORMAT
METHODS = ["standard", "iterative", "arag"]
log_lock = threading.Lock()
shared_semantic = None


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def load(path):
    return json.loads(path.read_text())


def ranks(text):
    return re.findall(r"^Chunk ID: (\d+)", text, re.M)


class Tools(ToolRegistry):
    def __init__(self, qid, path, *, pool_root=None):
        super().__init__()
        folder = (pool_root or DATA / "pools") / qid
        chunks = str(folder / "chunks.json")
        self.register(KeywordSearchTool(chunks))
        self.register(ReadChunkTool(chunks))
        semantic = copy.copy(shared_semantic)
        semantic.chunks_file, semantic.index_dir = chunks, str(folder)
        semantic._load_index()
        self.register(semantic)
        self.path = path
        self.events = []
        self.expose_search = True

    def execute(self, name, context, **kwargs):
        start = time.monotonic()
        text, meta = super().execute(name, context, **kwargs)
        event = dict(tool=name, args=kwargs, ranked_ids=ranks(text) if name.endswith("search") else [],
                     content=text, shown=name == "read_chunk" or self.expose_search, meta=meta,
                     seconds=round(time.monotonic()-start, 5))
        self.events.append(event)
        append(self.path / "tools.jsonl", event)
        return text, meta


def reader_messages(question, passages):
    return [{"role":"system","content":READER},
            {"role":"user","content":f"Question: {question}\n\nPassages:\n" + "\n".join(passages)}]


def fixed(task, method, tools, llm, intervention=None):
    question = task["question"]
    state = AgentContext()
    tools.expose_search = False
    if intervention is not None:
        ids = list(intervention)
        if method == "extra_search":
            hit, _ = tools.execute("semantic_search",state,query=question,top_k=10)
            ids.extend([i for i in ranks(hit) if i not in ids][:2])
            ids.sort(key=int)
        text, _ = tools.execute("read_chunk", state, chunk_ids=ids)
        return llm.chat(reader_messages(question,[text]))["message"]["content"]
    passages = []
    query = question
    conf = CONFIG[method]
    for round_idx in range(conf["rounds"]):
        if round_idx:
            prompt = reader_messages(question, passages)
            prompt[0]["content"] = ("Use the evidence read so far to identify a missing link for the question. "
                                    "Output just one short search query with named entities and the missing relation.")
            query = llm.chat(prompt)["message"]["content"].strip()
        text, _ = tools.execute("semantic_search", state, query=query, top_k=conf["semantic_k"])
        fresh = [i for i in ranks(text) if not state.is_chunk_read(i)][:conf["new_full_per_round"]]
        if fresh:
            full, _ = tools.execute("read_chunk", state, chunk_ids=fresh)
            passages.append(full)
    return llm.chat(reader_messages(question, passages))["message"]["content"]


def run_case(job):
    split, task, method, selection = job
    qid = task["qid"]
    folder = OUT / split / qid / method
    if (folder / "result.json").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    attempt = folder / datetime.now(BJ).strftime("attempt-%Y%m%d-%H%M%S-%f")
    attempt.mkdir()
    llm = Transport(attempt, f"{split}/{qid}/{method}", CONFIG)
    try:
        tools = Tools(qid, attempt)
        start = time.monotonic()
        row = dict(qid=qid, method=method, split=split, attempt=attempt.name)
        if method == "arag":
            agent = BaseAgent(llm, tools, AGENT, **dict(max_loops=CONFIG["arag"]["max_loops"],
                              max_token_budget=CONFIG["arag"]["context_estimate_limit"]))
            result = agent.run(task["question"])
            row.update(answer=result["answer"], loops=result["loops"],
                       stop=("context_limit" if result.get("token_budget_exceeded") else
                             "loop_limit" if result.get("max_loops_exceeded") else "model_final"))
        else:
            row.update(answer=fixed(task,method,tools,llm,selection), stop="fixed_schedule")
        row["status"] = "failed" if llm.failed or not row["answer"] else "ok"
        if llm.failed:
            row["stop"] = "api_error"
        row["seconds"] = round(time.monotonic()-start, 4)
    except Exception as exc:
        row = dict(qid=qid, method=method, split=split, attempt=attempt.name, status="failed",
                   error=str(exc), answer="", stop="error",
                   seconds=round(time.monotonic()-start,4) if 'start' in locals() else 0)
    finally:
        llm.http.close()
    save(folder / "result.json", row)
    with log_lock:
        append(OUT / "progress.jsonl", {k:v for k,v in row.items() if k!="answer"})
    print(split, qid, method, row["status"], flush=True)


def main(mode, workers):
    manifest = load(DATA / "manifest.json")
    assert subprocess.check_output(["git","-C","upstream/arag","rev-parse","HEAD"],text=True).strip()==CONFIG["upstream"]
    assert hashlib.sha256((DATA/"tasks.json").read_bytes()).hexdigest()==manifest["tasks_sha256"]
    tasks = load(DATA / "tasks.json")
    for task in tasks:
        for name, expected in manifest["pools"][task["qid"]].items():
            if hashlib.sha256((DATA/"pools"/task["qid"]/name).read_bytes()).hexdigest()!=expected:
                raise ValueError("pool/index mismatch")
    jobs = []
    if mode == "oracle":
        plan = load(OUT / "interventions.json")
        for t in tasks:
            for arm,ids in plan.get(t["qid"],{}).items():
                jobs.append(("oracle",t,arm,ids))
                if arm=="rank_control":
                    jobs.append(("oracle",t,"extra_search",ids))
    else:
        for i,t in enumerate(tasks):
            if mode == "repeat" and t["qid"] not in manifest["repeat"]:
                continue
            order = METHODS[i%3:] + METHODS[:i%3]
            jobs.extend((mode,t,m,None) for m in order)
    pending = [j for j in jobs if not (OUT/j[0]/j[1]["qid"]/j[2]/"result.json").exists()]
    if not pending:
        return
    global shared_semantic
    first_pool = DATA / "pools" / pending[0][1]["qid"]
    shared_semantic = SemanticSearchTool(str(first_pool/"chunks.json"), str(first_pool), "data/all-MiniLM-L6-v2", "cpu")
    with session() as s:
        models = [m["id"] for m in get(s,"/models")["data"]]
        if CONFIG["model"] not in models:
            raise ValueError("model unavailable")
        before = balance(s)
        append(OUT/"sessions.jsonl",dict(mode=mode,time=datetime.now(BJ).isoformat(),models=models,
                                         pending=len(pending),config=CONFIG,workers=workers))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(run_case,pending))
        after = balance(s)
        append(OUT/"sessions.jsonl",dict(mode=mode,time=datetime.now(BJ).isoformat(),
                                         balance_delta={k:str(v-after[k]) for k,v in before.items()}))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["main","repeat","oracle"])
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/"stage.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(args.mode,args.workers)
