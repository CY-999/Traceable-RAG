"""Offline evaluation and prespecified model selection. Never invoked by generation."""
import argparse
import re
from pathlib import Path
from decimal import Decimal
from statistics import mean
import numpy as np
from src.provenance import verify_freeze
from benchmarks.strategies.experiment import ROOT, DATA, FREEZE, OUT, OLD, P, digest, pilot, prior
from src.strategies.runtime import visible
from benchmarks.baselines.diagnose import AnswerMetric, SupportMetric, cites, lines, short

def row(path,g):
    r=prior.load(path/"result.json")
    logdir=path/r["attempt"]
    calls=lines(logdir/"calls.jsonl")
    events=lines(logdir/"tools.jsonl")
    seconds=r["seconds"]
    if "prefix" in r:
        # Historical result rows store repository-relative trace paths.
        prefix = Path(r["prefix"])
        for historical, current in (("phase2/results/main", OLD), ("phase3/results", OUT)):
            if prefix.is_relative_to(historical):
                prefix = current / prefix.relative_to(historical)
                break
        prefix = ROOT/prefix
        base=prior.load(prefix/"result.json")
        seconds+=base["seconds"]
        pre=prefix/base["attempt"]
        calls=lines(pre/"calls.jsonl")+calls
        events=lines(pre/"tools.jsonl")
    shown=set(visible(events))
    refs=cites(r["answer"])
    gold=set(g["support"])
    pred=short(r["answer"])
    a,s=AnswerMetric(),SupportMetric()
    a(pred,[g["answer"]]+g["aliases"])
    s(list(refs),list(gold))
    em,f1=a.get_metric()
    ranked={i for e in events for i in e["ranked_ids"]}
    full={i for e in events if e["tool"]=="read_chunk" for i in re.findall(r"(?m)^\[Chunk (\d+)\]\n-{80}\n",e["content"])}
    usage=[c["response"]["usage"] for c in calls if "response" in c]
    return dict(qid=r["qid"],method=path.name,hops=g["hops"],pred=pred,em=em,f1=f1,support=s.get_metric()[1],status=r["status"],
                fallback=int("fallback" in r),unknown=int(pred.upper().strip(" .")=="UNKNOWN"),recall=len(gold&ranked)/len(gold),
                exposure=len(gold&shown)/len(gold),full=len(gold&full)/len(gold),citations=sorted(refs),unseen_refs=sorted(refs-shown),
                calls=len(calls),tools=len(events),seconds=seconds,cny=float(sum(Decimal(c.get("cny","0")) for c in calls)),
                **{k:sum(u[k] for u in usage) for k in ["prompt_tokens","completion_tokens","prompt_cache_hit_tokens","prompt_cache_miss_tokens"]})

def table(group):
    if not group: raise ValueError("no rows")
    summary={k:mean(x[k] for x in group) for k in ["em","f1","support","exposure","full","recall","unknown","calls","tools","seconds"]}
    summary.update({k:sum(x[k] for x in group) for k in ["fallback","cny","prompt_tokens","completion_tokens","prompt_cache_hit_tokens","prompt_cache_miss_tokens"]})
    return dict(n=len(group),failed=sum(x["status"]!="ok" for x in group),score=(summary["em"]+summary["f1"])/2,**summary)

def choose(scores,order,tol,base):
    valid=[k for k in order if scores[k]["support"]>=scores[base]["support"]-.05 and not scores[k]["failed"]]
    best=max(scores[k]["score"] for k in valid)
    return next(k for k in valid if scores[k]["score"]>=best-tol-1e-10)

def development(freeze=False):
    tasks=prior.load(prior.DATA/"tasks.json")
    labels=prior.load(prior.DATA/"labels.json")
    def group(folder, arm, use):
        return [row(folder/t["qid"]/arm,labels[t["qid"]]) for t in use]
    old=group(OLD,"arag",tasks)
    groups={a:group(OUT/"frozen",a,tasks) for a in P["frozen"]}
    summary={k:table(v) for k,v in {"none":old,**groups}.items()}
    post=choose(summary,["none"]+P["frozen"],.02,"none")
    sub=pilot(tasks)
    ids={t["qid"] for t in sub}
    pilot_groups={"original":[r for r in old if r["qid"] in ids]}
    pilot_groups.update({k:group(OUT/"pilot",k,sub) for k in P["pilot"]})
    order=["original","compact","plan","budget"]
    scores={k:table(v) for k,v in pilot_groups.items()}
    policy=choose(scores,order,.03,"original")
    decision=dict(policy=policy,post=post,frozen=summary,pilot=scores)
    if post!="none":
        pilot_groups[post]=[r for r in groups[post] if r["qid"] in ids]
    if freeze:
        if policy!="original" and post!="none":
            pilot_groups["combo"]=group(OUT/"combo","combo",sub)
        order += [k for k in [post,"combo"] if k in pilot_groups and k not in order]
        scores={k:table(v) for k,v in pilot_groups.items()}
        winner=choose(scores,order,.03,"original")
        final_policy=winner if winner in order[:4] else policy if winner=="combo" else "original"
        final_post=post if winner in {post,"combo"} else "none"
        verify_freeze(FREEZE)
        registered = prior.load(FREEZE)
        for field, value in (("policy", final_policy), ("post", final_post),
                             ("winner", winner), ("selection", scores)):
            if registered[field] != value:
                raise ValueError("Selection differs from the frozen record: " + field)
        print("FROZEN",winner,final_policy,final_post)
    prior.save(OUT/"selection.json",decision)
    prior.save(OUT/"development.json",dict(frozen={"original":old,**groups},pilot=pilot_groups))
    print("post/policy",post,policy, {k:(v["em"],round(v["f1"],3),round(v["support"],3)) for k,v in summary.items()})

def paired(a,b):
    assert [r["qid"] for r in a]==[r["qid"] for r in b]
    rng=np.random.default_rng(P["seed"])
    strata=[[j for j,r in enumerate(a) if r["hops"]==h] for h in (2,3,4)]
    indices=np.concatenate([rng.choice(ids,(10000,len(ids))) for ids in strata if ids],axis=1)
    result={}
    for k in ["em","f1","support","unknown","calls","tools","seconds","cny","recall","exposure","full"]:
        dif=np.array([y[k]-x[k] for x,y in zip(a,b)])
        result[k]=dict(delta=float(dif.mean()),ci95=list(np.quantile(dif[indices].mean(1),[.025,.975])))
    result.update(wins=[x["qid"] for x,y in zip(a,b) if y["em"]>x["em"]],
                  losses=[x["qid"] for x,y in zip(a,b) if y["em"]<x["em"]])
    return result

def report():
    data=DATA
    labels=prior.load(data/"labels.json")
    manifest=prior.load(data/"manifest.json")
    assert digest(data/"labels.json")==manifest["labels_sha256"]
    results={}
    for split in ("validation","repeat"):
        ids=manifest["qids"] if split=="validation" else manifest["repeat"]
        arms={a:[row(OUT/split/q/a,labels[q]) for q in ids] for a in ("baseline","optimized")}
        a,b=arms.values()
        results[split]=dict(arms=arms,summary={k:table(v) for k,v in arms.items()},paired=paired(a,b),
            hops={h:{k:table([r for r in v if r["hops"]==h]) for k,v in arms.items()} for h in (2,3,4)})
    prior.save(OUT/"evaluation.json",results)

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("mode",choices=["select","freeze","report"])
    mode=p.parse_args().mode
    if mode=="report": report()
    else: development(mode=="freeze")
