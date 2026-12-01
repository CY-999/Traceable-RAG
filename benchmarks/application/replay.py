"""Recompute tools and replay frozen model replies on development trajectories."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path
from src.provenance import verify_freeze

import tiktoken

from src.runtime.knowledge import Encoder
from src.runtime.runtime import Tools, execute
from src.runtime.shared import P, ROOT, prior
from src.runtime.storage import pack
from benchmarks.baselines.diagnose import lines, short

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

class ReplayClient:
    def __init__(self, calls):
        self.calls = calls
        self.pos = 0
        self.mismatch = None

    def chat(self, messages, tools=None, temperature=0.0):
        call = self.calls[self.pos]
        self.pos += 1
        body = dict(model=P["model"], messages=messages, temperature=temperature,
                    max_tokens=P["max_output_tokens"], thinking={"type":P["thinking"]})
        if tools:
            body.update(tools=tools,tool_choice="auto")
        if body != call["body"]:
            changed = sorted(k for k in body.keys() | call["body"].keys() if body.get(k)!=call["body"].get(k))
            self.mismatch = dict(request=self.pos,fields=changed)
            raise RuntimeError("replay differs")
        return dict(message=call["response"]["choices"][0]["message"],cost=float(call["cny"]),request_id=call["id"])

def compare(path, pool, question, policy, encoder, tokenizer):
    original = prior.load(path/"result.json")
    attempt = path/original["attempt"]
    history = lines(attempt/"tools.jsonl")
    index = pickle.loads((pool/"sentence_index.pkl").read_bytes())  # local pinned, trusted research fixture
    chunks = {row["id"]:dict(content=row["text"],id=row["id"]) for row in prior.load(pool/"chunks.json")}
    snapshot = (None,chunks,index["sentences"],index["sentence_to_chunk"],index["embeddings"])
    calls = lines(attempt/"calls.jsonl")
    client = ReplayClient(calls)
    observed = []
    def emit(kind,data):
        if kind == "tool":
            observed.append(data)
        return len(observed)
    result = execute(question,policy,client,lambda evidence:Tools.from_snapshot(snapshot,encoder,evidence,emit,tokenizer),
                     chunks,emit,application=False)
    returned = [(e["tool"],e["args"],e["result"],e["meta"]) for e in observed]
    expected = [(e["tool"],e["args"],e["content"],e["meta"]) for e in history]
    prior_answer = short(original["answer"])
    normalized = result["normalized_answer"]
    return dict(qid=original["qid"],policy=policy,raw_equal=result["raw_answer"]==original["answer"],
                stop_equal=result["termination"]==original["stop"],loops_equal=result["loops"]==original["loops"],
                tools_equal=returned==expected,requests_equal=client.pos==len(calls) and client.mismatch is None,
                requests=client.pos,tool_calls=len(observed),mismatch=client.mismatch,
                prior_short=prior_answer,normalized=normalized,answer_status=result["answer_status"])

def replay():
    verify_freeze(ROOT/"configs/strategy-freeze.json")
    tokenizer = tiktoken.encoding_for_model("gpt-4o")
    encoder = Encoder()
    rows = []
    fresh = ROOT/"data/strategies"
    old = ROOT/"data/baselines"
    for data,results,arm,policy in (
        (fresh,ROOT/".runtime/strategies/validation","optimized","plan"),
        (fresh,ROOT/".runtime/strategies/validation","baseline","original"),
        (old,ROOT/".runtime/strategies/pilot","compact","compact")):
        tasks = {x["qid"]:x["question"] for x in prior.load(data/"tasks.json")}
        manifest = prior.load(data/"manifest.json")
        for f in sorted(results.glob("*/"+arm+"/result.json")):
            qid = f.parent.parent.name
            pool = data/"pools"/qid
            assert all(digest(pool/n)==sig for n,sig in manifest["pools"][qid].items())
            row = compare(f.parent,pool,tasks[qid],policy,encoder,tokenizer)
            rows.append(row)
            print(qid,policy,"ok" if row["requests_equal"] else row["mismatch"],flush=True)
    return dict(count=len(rows),passed=sum(all(r[k] for k in ("raw_equal","stop_equal","loops_equal","tools_equal","requests_equal")) for r in rows),
                model_requests=sum(r["requests"] for r in rows),tool_calls=sum(r["tool_calls"] for r in rows),rows=rows)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    result=replay()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    assert result["count"]==result["passed"]==92
