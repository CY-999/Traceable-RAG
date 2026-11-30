"""Offline, all-arm scoring; no inference code reads the labels."""
from collections import Counter, defaultdict
from decimal import Decimal
from statistics import mean, median
import hashlib
import json
import re
import numpy as np
from phase5.common import DATA,OUT,P,load,save,digest,verify,lines
from diagnose import AnswerMetric,SupportMetric,short,cites
from phase4.runtime import parse_answer

QUALITY=["em","f1","support","recall","exposure","full"]
RESOURCE=["calls","tools","keyword_search","semantic_search","read_chunk","input","output","tokens","hit","miss","seconds","cost","peak","no_new","duplicates"]
FLAGS=["unknown","failed","invalid_ref","unexposed_ref"]

def score(folder,g):
    r=load(folder/"result.json")
    path=folder/r["attempt"]
    calls=lines(path/"calls.jsonl")
    trace=lines(path/"trace.jsonl")
    chunks={c["id"]:c["text"] for c in load(DATA/"pools"/r["qid"]/"chunks.json")}
    ranked,seen,full=set(),set(),set()
    gold=set(g["support"])
    events=[e for e in trace if e["kind"]=="tool"]
    iterative=r["method"]=="iterative"
    if iterative:
        events=lines(path/"tools.jsonl")
    counts=Counter()
    queries=set()
    no_new=duplicates=0
    for e in events:
        tool=e["tool"]
        counts[tool]+=1
        content=e["content" if iterative else "result"]
        if tool.endswith("search"):
            ids=set(re.findall(r"(?m)^Chunk ID: (\d+)",content))
            key=tool+json.dumps(e["args"],sort_keys=True)
            duplicates+=key in queries
            queries.add(key)
            no_new+=not bool(ids-ranked)
            ranked.update(ids)
        else:
            full.update(k for k,c in chunks.items() if f"[Chunk {k}]\n{'-'*80}\n{c}\n{'='*80}" in content)
    succeeded=[c for c in calls if c.get("response")]
    if iterative:
        # Only full passages actually delivered in a successful reader/query-planning request.
        for c in succeeded:
            for msg in c["body"]["messages"]:
                if msg["role"]=="user":
                    seen.update(k for k in full if chunks[k] in msg["content"])
    else:
        seen={e["passage_id"] for e in trace if e["kind"]=="exposure" and e["new_content"]}
    hit=miss=out=0
    actual=peak=Decimal(0)
    for c in succeeded:
        u=c["response"]["usage"]
        h,m,o=[u[k] for k in ("prompt_cache_hit_tokens","prompt_cache_miss_tokens","completion_tokens")]
        hit+=h;miss+=m;out+=o
        peak+=(Decimal(".04")*h+2*m+8*o)/1000000
        actual+=Decimal(c["cny"])
    raw=r["raw_answer"]
    pred=short(raw)
    sc=AnswerMetric()
    sc(pred,[g["answer"]]+g["aliases"])
    em,f1=sc.get_metric()
    refs=cites(raw)
    sup=SupportMetric()
    sup(list(refs),list(gold))
    failed=r["answer_status"]=="execution_failed"
    return dict(qid=r["qid"],arm=r["method"],hops=g["hops"],prediction=pred,normalized=r["normalized_answer"],
                status=r["answer_status"],stop=r["termination"],em=0 if failed else em,f1=0 if failed else f1,
                support=0 if failed else sup.get_metric()[1],recall=len(gold&ranked)/len(gold),
                exposure=len(gold&seen)/len(gold),full=len(gold&full)/len(gold), ranked_ids=sorted(ranked),
                exposed_ids=sorted(seen),read_ids=sorted(full),refs=sorted(refs),invalid_ids=sorted(refs-chunks.keys()),
                unexposed_ids=sorted((refs&chunks.keys())-seen),invalid_ref=int(bool(refs-chunks.keys())),
                unexposed_ref=int(bool((refs&chunks.keys())-seen)),unknown=int(r["answer_status"]=="unknown"),failed=int(failed),
                calls=len(calls),tools=len(events),**{k:counts[k] for k in ("keyword_search","semantic_search","read_chunk")},
                input=hit+miss,output=out,tokens=hit+miss+out,hit=hit,miss=miss,seconds=r["seconds"],
                cost=float(actual),peak=float(peak),duplicates=duplicates,no_new=no_new,
                errors=[c["error"] for c in calls if c.get("error")])

def summary(rows):
    return dict(n=len(rows),mean={k:mean(r[k] for r in rows) for k in QUALITY+RESOURCE+FLAGS},
                totals={k:sum(r[k] for r in rows) for k in RESOURCE+FLAGS+["em"]},
                median_seconds=median(r["seconds"] for r in rows),p90_seconds=float(np.quantile([r["seconds"] for r in rows],.9)),
                stops=dict(Counter(r["stop"] for r in rows)),statuses=dict(Counter(r["status"] for r in rows)))

def compare(a,b):
    assert [r["qid"] for r in a]==[r["qid"] for r in b]
    rng=np.random.default_rng(P["seed"])
    groups=[[i for i,r in enumerate(a) if r["hops"]==h] for h in (2,3,4)]
    indices=np.concatenate([rng.choice(g,(10000,len(g))) for g in groups if g],axis=1)
    metrics={}
    for k in QUALITY+RESOURCE+FLAGS:
        dif=np.array([y[k]-x[k] for x,y in zip(a,b)])
        rel=mean(r[k] for r in a)
        metrics[k]=dict(delta=float(dif.mean()),relative=float(dif.mean()/rel) if rel else None,
                        ci95=np.quantile(dif[indices].mean(axis=1),[.025,.975]).tolist(),
                        higher=int(sum(dif>0)),equal=int(sum(dif==0)),lower=int(sum(dif<0)))
    return dict(metrics=metrics,unknown_to_correct=sum(x["unknown"] and y["em"] for x,y in zip(a,b)),
                answer_changes=sum(x["prediction"]!=y["prediction"] for x,y in zip(a,b)))

def main():
    verify()
    manifest=load(DATA/"manifest.json")
    assert digest(DATA/"labels.json")==manifest["labels_sha256"]
    labels=load(DATA/"labels.json")
    arms={a:[score(OUT/"main"/q/a,labels[q]) for q in manifest["qids"]] for a in P["methods"]}
    repeats={a:[score(OUT/"repeat"/q/a,labels[q]) for q in manifest["repeat"]] for a in ["original","plan"]}
    save(OUT/"scores.json",dict(main=arms,repeat=repeats))
    pairs={}
    for a,b in [("original","plan"),("original","compact"),("compact","plan"),("iterative","plan")]:
        pairs[b+"-"+a]=compare(arms[a],arms[b])
    rep={}
    for a,rows in repeats.items():
        old={r["qid"]:r for r in arms[a]}
        rep[a]=dict(main=summary([old[r["qid"]] for r in rows]),rerun=summary(rows),
                    paired=compare([old[r["qid"]] for r in rows],rows))
    save(OUT/"summary.json",dict(main={a:summary(rs) for a,rs in arms.items()},by_hop={
        h:{a:summary([r for r in rs if r["hops"]==h]) for a,rs in arms.items()} for h in (2,3,4)},paired=pairs,repeat=rep))
    strata=defaultdict(list)
    for o,c,p in zip(arms["original"],arms["compact"],arms["plan"]):
        for name,rule in {"gain-original":p["em"]>o["em"],"loss-original":p["em"]<o["em"],
                          "gain-compact":p["em"]>c["em"],"loss-compact":p["em"]<c["em"],
                          "unknown-gain":o["unknown"] and p["em"],"stable-correct":o["em"]==p["em"]==1,
                          "stable-wrong":o["em"]==p["em"]==0}.items():
            if rule: strata[name].append(o["qid"])
    key=lambda q:hashlib.sha256(f"{P['seed']}:{q}".encode()).digest()
    save(OUT/"review-sample.json",{s:dict(eligible=len(qs),selected=sorted(qs,key=key)[:2]) for s,qs in strata.items()})
if __name__=="__main__":
    main()
