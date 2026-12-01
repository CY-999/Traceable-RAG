"""Aggregate paired question scores with the frozen, hop-stratified bootstrap."""
from collections import Counter
from statistics import mean, median

import numpy as np

from .common import P


QUALITY=["em","f1","support","recall","exposure","full"]
RESOURCE=["calls","tools","keyword_search","semantic_search","read_chunk","input","output","tokens","hit","miss","seconds","cost","peak","no_new","duplicates"]
FLAGS=["unknown","failed","invalid_ref","unexposed_ref"]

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
