"""Offline scoring, evidence-stage reconstruction, matched intervention selection."""
import argparse
import hashlib
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"vendor"))
from metrics.answer import AnswerMetric, normalize_answer
from metrics.support import SupportMetric

D, O = HERE/"data", HERE/"results"


def load(p):
    return json.loads(p.read_text())


def lines(p):
    return [json.loads(s) for s in p.read_text().splitlines()] if p.exists() else []


def save(p,x):
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+"\n")


def short(text):
    # Some generations append a prefatory paragraph or decorate the requested answer label.
    clean = text.replace("**","").strip()
    m = re.search(r"^\s*Answer\s*:\s*([^\n]+)",clean,re.I|re.M)
    return (m.group(1) if m else clean.split("\n")[0]).strip()


def cites(text):
    pattern = r"\[\s*(?:chunks?\s*(?:IDs?\s*)?[:#]?\s*)?(\d+(?:\s*[,;]\s*\d+)*)\s*\]"
    return {n for group in re.findall(pattern,text,re.I) for n in re.findall(r"\d+",group)}


def contains(text,term):
    term = normalize_answer(term)
    return bool(term) and " "+term+" " in " "+normalize_answer(text)+" "


def snippet_map(event):
    blocks=re.split(r"(?m)^Chunk ID: (\d+)",event["content"])[1:]
    result={}
    for i in range(0,len(blocks),2):
        body=blocks[i+1]
        start=body.find("...")
        result[blocks[i]]=body[start:].strip() if start>=0 else ""
    return result


def diagnostic(p,g):
    row=load(p)
    qid=row["qid"]
    attempt=p.parent/row["attempt"]
    tools, calls=lines(attempt/"tools.jsonl"), lines(attempt/"calls.jsonl")
    chunks={c["id"]:c["text"] for c in load(D/"pools"/qid/"chunks.json")}
    gold=set(g["support"])
    read, ranked, seen, spans, queries, fragments=set(),set(),set(),set(),set(),set()
    first_read, first_found, visible= {},{}, defaultdict(list)
    duplicates=repeat_reads=no_new_ids=low_yield=0
    stages=[]
    for t,e in enumerate(tools):
        ids=e["ranked_ids"]
        if not set(ids)<=chunks.keys():
            raise ValueError("cross-pool rank")
        for i in ids:
            first_found.setdefault(i,t)
        if e["tool"].endswith("search"):
            key=(e["tool"],json.dumps(e["args"],sort_keys=True))
            duplicates+=int(key in queries)
            queries.add(key)
            no_new_ids+=int(not set(ids)-ranked)
            pieces=snippet_map(e)
            new_fragments={(k,s.strip()) for k,v in pieces.items() for s in v.split("...") if s.strip()}
            low_yield+=int(not new_fragments-fragments)
            fragments.update(new_fragments)
            ranked.update(ids)
            if e["shown"]:
                for i,text in pieces.items():
                    if text:
                        seen.add(i)
                        visible[i].append(text)
        elif e["tool"]=="read_chunk":
            args=e["args"]
            requested=args.get("chunk_ids") or [args.get("chunk_id")]
            for i in map(str,requested):
                if i not in chunks or i in read:
                    continue
                if chunks[i] not in e["content"]:
                    continue
                read.add(i)
                first_read[i]=t
                first_found.setdefault(i,t)
                seen.add(i)
                visible[i].append(chunks[i])
            repeat_reads+=e["meta"].get("already_read_count",0)
        for j,step in enumerate(g["steps"]):
            source=str(step["paragraph_support_idx"])
            if any(contains(s,step["answer"]) for s in visible[source]):
                spans.add(j+1)
        stages.append(dict(action=t+1, ranked_gold=sorted(ranked&gold), full_gold=sorted(read&gold),
                           visible_gold=sorted(seen&gold), visible_step_answer_spans=sorted(spans)))
    bridges=[]
    for j,step in enumerate(g["steps"]):
        child=str(step["paragraph_support_idx"])
        for match in re.findall(r"#(\d+)",step["question"]):
            parent=g["steps"][int(match)-1]
            pid=str(parent["paragraph_support_idx"])
            if pid in first_read and child not in first_found:
                later=[e["args"] for e in tools[first_read[pid]+1:] if e["tool"].endswith("search")]
                bridges.append(dict(parent=pid,child=child,entity=parent["answer"],later_queries=later))
    ans=short(row["answer"])
    candidates=[g["answer"]]+g["aliases"]
    scorer=AnswerMetric()
    scorer(ans,candidates)
    em,f1=scorer.get_metric()
    cit=cites(row["answer"])
    ss=SupportMetric()
    ss(list(cit),list(gold))
    _,sf1=ss.get_metric()
    frac=lambda subset:len(subset&gold)/len(gold)
    tags=[]
    for name,test in [
        ("missing_gold_candidate",not gold<=ranked),("recalled_gold_unread", bool((ranked&gold)-read)),
        ("missing_visible_gold",not gold<=seen),("read_parent_child_unfound",bool(bridges)),
        ("em_miss_all_gold_read",not em and gold<=read),
        ("natural_stop_incomplete_exposure",row["stop"]=="model_final" and not gold<=seen),
        ("em_hit_incomplete_exposure",em and not gold<=seen),("em_hit_incomplete_cites",em and not gold<=cit),
        ("repeated_query",duplicates),("repeated_read",repeat_reads),("search_no_new_ids",no_new_ids),
        ("search_no_new_snippet",low_yield)]:
        if test: tags.append(name)
    usage=Counter()
    for c in calls:
        if "response" in c:
            u=c["response"]["usage"]
            usage.update({k:u[k] for k in ["prompt_tokens","completion_tokens","prompt_cache_hit_tokens","prompt_cache_miss_tokens"]})
    return dict(split=row["split"],method=row["method"],qid=qid,hops=g["hops"],prediction=ans,
                gold_answer=g["answer"],aliases=g["aliases"],status=row["status"],stop=row["stop"],
                em=em,f1=f1,contain=int(contains(ans,g["answer"])),support_f1=sf1,citations=sorted(cit),
                ranked=sorted(ranked),visible=sorted(seen),read=sorted(read),gold=sorted(gold),
                recall=frac(ranked),exposure=frac(seen),full=frac(read),citation_recall=frac(cit),
                step_span_rate=len(spans)/len(g["steps"]),steps=stages,missing_bridges=bridges,tags=tags,
                duplicates=duplicates,repeat_reads=repeat_reads,no_new_ids=no_new_ids,no_new_snippet=low_yield,
                tool_count=len(tools),llm_count=len(calls),usage=dict(usage),seconds=row["seconds"],
                retrieval_tokens=sum(t["meta"].get("retrieved_tokens",0) for t in tools if t["shown"]),
                cny=str(sum(Decimal(c.get("cny","0")) for c in calls)),tools=dict(Counter(e["tool"] for e in tools)))


def plan_interventions(main):
    rows={r["qid"]:r for r in main if r["method"]=="arag" and r["status"]=="ok" and (not r["em"] or r["full"]<1)}
    plan={}
    contrast=[]
    for qid in load(D/"manifest.json")["qids"]:
        if qid not in rows: continue
        r=rows[qid]
        base=O/"main"/qid/"arag"
        events=lines(base/load(base/"result.json")["attempt"]/"tools.jsonl")
        best={}
        for e in events:
            for k,i in enumerate(e["ranked_ids"]):
                best[i]=min(k,best.get(i,k))
        order=sorted(best,key=best.get)
        pool=[c["id"] for c in load(D/"pools"/qid/"chunks.json")]
        all_ids=order+sorted(set(pool)-set(order),key=int)
        gold=set(r["gold"])
        selected={}
        for arm, priority in [("rank_control",set()),("recalled_oracle",gold&set(order)),("full_oracle",gold)]:
            ordered=sorted(all_ids,key=lambda i:i not in priority)
            selected[arm]=sorted(ordered[:5], key=int)
        if len(plan)<6:
            plan[qid]=selected
        elif len(set(map(tuple,selected.values())))>1:
            contrast.append((qid,selected))
    # Input-only supplement, registered before executing any intervention.
    contrast.sort(key=lambda kv: kv[1]["recalled_oracle"]==kv[1]["rank_control"])
    for qid,arms in contrast[:4]:
        plan[qid]=arms
    return plan


def summary(group):
    means={k:round(statistics.mean(r[k] for r in group),5) for k in
           ["em","f1","contain","support_f1","recall","exposure","full","citation_recall","step_span_rate","seconds","tool_count","llm_count","retrieval_tokens"]}
    return dict(n=len(group),**means,cny=str(sum(Decimal(r["cny"]) for r in group)),
                usage=dict(sum((Counter(r["usage"]) for r in group),Counter())),
                stop=dict(Counter(r["stop"] for r in group)),tags=dict(Counter(t for r in group for t in r["tags"])),
                tools=dict(sum((Counter(r["tools"]) for r in group),Counter())))


def main(plan=False):
    labels=load(D/"labels.json")
    m=load(D/"manifest.json")
    assert hashlib.sha256((D/"labels.json").read_bytes()).hexdigest()==m["labels_sha256"]
    results=[diagnostic(p,labels[p.parent.parent.name]) for p in sorted(O.glob("*/*/*/result.json"))]
    if plan:
        assert sum(r["split"]=="main" for r in results)==120
        new=plan_interventions([r for r in results if r["split"]=="main"])
        if (O/"interventions.json").exists(): assert load(O/"interventions.json")==new
        save(O/"interventions.json",new)
        prespecified=dict(list(new.items())[:6])
        prefile=O/"interventions-prespecified-six.json"
        if prefile.exists(): assert load(prefile)==prespecified
        save(prefile,prespecified)
    (O/"diagnostics.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in results))
    groups=defaultdict(list)
    for r in results:
        groups[r["split"]+"/"+r["method"]].append(r)
        if r["split"]=="main": groups[f'main/{r["method"]}/{r["hops"]}hop'].append(r)
    save(O/"summary.json",{k:summary(g) for k,g in groups.items()})
    print({k:(len(g),round(statistics.mean(r["em"] for r in g),3)) for k,g in groups.items() if k.count("/")==1})

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--plan",action="store_true")
    main(cli.parse_args().plan)
