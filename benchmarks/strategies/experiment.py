"""Execute registered experiments, resuming completed rows. Never loads private labels."""
import argparse
import fcntl
import hashlib
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from src.provenance import verify_freeze
from src.strategies.runtime import P, prior, refine, answer
from benchmarks.baselines.diagnose import lines
from src.baselines.transport import Transport

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/"data/strategies"
OUT = Path(".runtime/strategies")
FREEZE = ROOT/"configs/strategy-freeze.json"
OLD = Path(".runtime/baselines/main")
def now():
    return datetime.now(prior.BJ).isoformat()

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def pilot(tasks):
    counts = {2:6,3:3,4:3}
    subset = []
    for t in tasks:
        h = int(t["qid"][0])
        if counts[h]:
            counts[h] -= 1
            subset.append(t)
    return subset

def run(mode, workers):
    fresh = mode in {"validation","repeat"}
    data = DATA if fresh else prior.DATA
    manifest = prior.load(data/"manifest.json")
    assert digest(data/"tasks.json")==manifest["tasks_sha256"]
    assert subprocess.check_output(["git","-C","upstream/arag","rev-parse","HEAD"],text=True).strip()==P["upstream"]
    tasks = prior.load(data/"tasks.json")
    if mode in {"pilot","combo"}:
        tasks = pilot(tasks)
    if mode=="repeat":
        tasks = [t for t in tasks if t["qid"] in manifest["repeat"]]
    if fresh:
        lock=prior.load(FREEZE)
        verify_freeze(FREEZE)
        arms=["baseline","optimized"]
    elif mode=="combo":
        stage=prior.load(OUT/"selection.json")
        if stage["policy"]=="original" or stage["post"]=="none":
            return
        arms=["combo"]
    else:
        arms=P["frozen"] if mode=="frozen" else P["pilot"]
    jobs=[]
    for j,t in enumerate(tasks):
        for name, sig in manifest["pools"][t["qid"]].items():
            assert digest(data/"pools"/t["qid"]/name)==sig
        jobs.extend((t,a) for a in arms[j%len(arms):]+arms[:j%len(arms)] if not (OUT/mode/t["qid"]/a/"result.json").exists())
    if not jobs:
        return
    if mode not in {"frozen","combo"}:
        first=data/"pools"/jobs[0][0]["qid"]
        prior.shared_semantic=prior.SemanticSearchTool(str(first/"chunks.json"),str(first),"data/all-MiniLM-L6-v2","cpu")
    def case(job):
        task, arm = job
        q=task["qid"]
        folder=OUT/mode/q/arm
        folder.mkdir(parents=True,exist_ok=True)
        attempt=folder/datetime.now(prior.BJ).strftime("attempt-%Y%m%d-%H%M%S-%f")
        attempt.mkdir()
        llm=Transport(attempt,f"{mode}/{q}/{arm}",P,ledger=OUT/"ledger.jsonl",limit=5_000_000 if fresh else 2_500_000)
        start=time.monotonic()
        row=dict(qid=q,method=arm,split=mode,attempt=attempt.name,answer="",status="failed",stop="error")
        try:
            if mode in {"frozen","combo"}:
                prefix=OLD/q/"arag" if mode=="frozen" else OUT/"pilot"/q/stage["policy"]
                base=prior.load(prefix/"result.json")
                if base["status"]!="ok":
                    raise ValueError("failed prefix")
                events=lines(prefix/base["attempt"]/"tools.jsonl")
                final,detail=refine(task["question"],base["answer"],events,arm if mode=="frozen" else stage["post"],llm)
                row.update(answer=final,stop=base["stop"],prefix=str(prefix),**detail)
            else:
                policy,post=(lock["policy"],lock["post"]) if fresh and arm=="optimized" else ("original","none") if fresh else (arm,"none")
                tools=prior.Tools(q,attempt,pool_root=data/"pools")
                row.update(answer(task["question"],tools,llm,policy,post))
            row["status"]="ok" if row["answer"] and not llm.failed else "failed"
        except Exception as exc:
            row["error"]=str(exc)
        finally:
            llm.http.close()
        row["seconds"]=round(time.monotonic()-start,4)
        prior.save(folder/"result.json",row)
        print(mode,arm,row["status"],q,flush=True)
    with prior.session() as s:
        models=[m["id"] for m in prior.get(s,"/models")["data"]]
        if P["model"] not in models:
            raise RuntimeError("model unavailable")
        before=prior.balance(s)
        prior.append(OUT/"sessions.jsonl",dict(stage=mode,start=now(),jobs=len(jobs),models=models,workers=workers))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(case,jobs))
        after=prior.balance(s)
        prior.append(OUT/"sessions.jsonl",dict(stage=mode,end=now(),balance_delta={k:str(v-after[k]) for k,v in before.items()}))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["frozen","pilot","combo","validation","repeat"])
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/"stage.lock").open("a") as lockfile:
        fcntl.flock(lockfile,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.mode,args.workers)
