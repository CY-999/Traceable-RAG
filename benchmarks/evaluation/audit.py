"""Independently verify data boundaries, request costs, all attempts and retained artifacts."""
from collections import Counter,defaultdict
from datetime import datetime
from decimal import Decimal
import math
import subprocess
from .common import DATA, FREEZE, OUT, P, ROOT, digest, load, verify
from benchmarks.baselines.diagnose import lines
from src.baselines import run as prior
from .sample import components,norm

def audit():
    verify()
    m=load(DATA/"manifest.json")
    assert load(FREEZE)["created"]<m["created"]<lines(OUT/"sessions.jsonl")[0]["start"]
    rows={r["id"]:r for r in lines(prior.DATA/"dev.jsonl")}
    previous=load(prior.DATA/"tasks.json")+load(ROOT/"data/strategies/tasks.json")+load(ROOT/"data/questions.json")
    banned={t["qid"] for t in previous}
    bench=load(ROOT/"data/benchmark-questions.json")
    texts={norm(t["question"]) for t in previous+bench}
    seen=set.union(*(components(rows[q]) for q in banned))
    banned|={t["id"].removeprefix("musique_") for t in bench}
    tasks=load(DATA/"tasks.json")
    assert digest(prior.DATA/"dev.jsonl")==m["source_sha256"]
    assert len(set(m["qids"]))==len(tasks)==102
    for t in tasks:
        assert set(t)=={"qid","question"}
        q=t["qid"]; parts=components(rows[q]); surface=norm(t["question"])
        assert q not in banned and surface not in texts and not parts&seen
        assert len(load(DATA/"pools"/q/"chunks.json"))==20
        seen.update(parts);banned.add(q);texts.add(surface)
        for name,sig in m["pools"][q].items(): assert digest(DATA/"pools"/q/name)==sig
    ledger={e["id"]:e for e in lines(OUT/"ledger.jsonl")}
    reqs=set(); costs=defaultdict(Decimal); errors=Counter();models=Counter();rates=Counter()
    for p in OUT.glob("*/*/*/*/calls.jsonl"):
        for c in lines(p):
            key=c["id"]
            assert key not in reqs
            reqs.add(key)
            assert c["body"]["model"]==P["model"] and c["body"]["temperature"]==0
            if "error" in c: errors[c["error"]]+=1
            if "response" not in c: continue
            u=c["response"]["usage"]
            models[c["response"].get("model","unknown")]+=1
            hit,miss,out=(u[k] for k in ["prompt_cache_hit_tokens","prompt_cache_miss_tokens","completion_tokens"])
            assert hit+miss==u["prompt_tokens"]
            peak=Decimal(".04")*hit+2*miss+8*out
            start=datetime.fromisoformat(c["started"])
            high=start.weekday()<5 and (9<=start.hour<12 or 14<=start.hour<18)
            rates["peak" if high else "offpeak"]+=1
            cost=peak/(1_000_000 if high else 2_000_000)
            assert cost==Decimal(c["cny"]) and math.ceil(peak)==ledger[key]["micro_cny"]
            costs[p.relative_to(OUT).parts[0]]+=cost
    assert reqs==set(ledger)
    held=sum(e["micro_cny"] for e in ledger.values())/1e6
    assert held<=P["stage_cap_cny"]
    totals=load(OUT/"summary.json")
    summed=sum(x["totals"]["cost"] for x in totals["main"].values())
    assert abs(float(costs["main"])-summed)<1e-8
    assert len(list(OUT.glob("main/*/*/result.json")))==4*len(tasks)
    assert len(list(OUT.glob("repeat/*/*/result.json")))==2*len(m["repeat"])
    hist=load(ROOT/"results/application/audit.json");replay=load(OUT/"preflight-replay.json")
    assert hist["tasks"]==18 and hist["accepted"]==17 and replay["count"]==replay["passed"]==92
    assert subprocess.check_output(["git","-C","upstream/arag","status","--porcelain"])==b""
    return dict(stage_cny=str(sum(costs.values())),cost_by_split={k:str(v) for k,v in costs.items()},
                ledger_peak_cny=held,unsettled=[k for k,e in ledger.items() if e["state"]!="settled_peak"],
                requests=len(reqs),models=models,rates=rates,errors=errors,component_overlap=0,
                prior_questions=len(previous),source_rows=len(rows),balance_deltas=[r["delta"] for r in lines(OUT/"sessions.jsonl") if "delta" in r])
if __name__=="__main__": prior.save(OUT/"audit.json",audit())
