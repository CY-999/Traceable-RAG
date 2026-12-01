"""Cross-check the frozen sampling frame, packet coverage, plots, quantitative handoff."""
import json
import xml.etree.ElementTree as ET
from collections import Counter
from .common import DATA, OUT, P, PROTOCOL, digest, load, verify
from src.baselines import run as prior
from benchmarks.baselines.diagnose import contains, lines
from src.runtime.shared import POLICIES

def finalize():
    verify()
    stats=load(OUT/"summary.json"); audit=load(OUT/"audit.json"); m=load(DATA/"manifest.json")
    scores=load(OUT/"scores.json")["main"]; labels=load(DATA/"labels.json")
    review=load(OUT/"case-review.json")
    assert set(review)=={q for v in load(OUT/"review-sample.json").values() for q in v["selected"]}
    question={t["qid"]:t["question"] for t in load(DATA/"tasks.json")}
    for f in OUT.glob("*/*/*/result.json"):
        r=load(f); arm=r["method"]; q=r["qid"]
        calls=lines(f.parent/r["attempt"]/"calls.jsonl")
        first=calls[0]["body"]["messages"]
        if arm=="iterative":
            assert first[0]["content"].startswith("Use the evidence read so far") and first[1]["content"].startswith("Question: "+question[q]+"\n\nPassages:")
        else:
            assert first==[{"role":"system","content":POLICIES[arm]},{"role":"user","content":question[q]}]
        if arm!="iterative":
            for c in calls:
                assert c["body"]["messages"][0]["content"]==POLICIES[arm]
    strings={}
    for a,b in (("original","plan"),("original","compact"),("compact","plan")):
        gains=[x for x,y in zip(scores[a],scores[b]) if x["em"]<y["em"]]
        present=[x["qid"] for x in gains if any(contains(x["prediction"],s) for s in
                        [labels[x["qid"]]["answer"]]+labels[x["qid"]]["aliases"])]
        strings[b+"-"+a]=dict(gains=len(gains),base_short_contains_reference=len(present),ids=present)
    for name in ("overall","hops","cost","ablation","attribution"):
        ET.parse(OUT/"figures"/(name+".svg"))
    failures=[dict(split=f.relative_to(OUT).parts[0],qid=r["qid"],method=r["method"],status=r["answer_status"],
                   errors=[c.get("error") for c in lines(f.parent/r["attempt"]/"calls.jsonl") if c.get("error")])
              for f in sorted(OUT.glob("*/*/*/result.json")) if (r:=load(f))["answer_status"] in ("parse_error","execution_failed")]
    prior.save(OUT/"final-metrics.json",dict(dataset="MuSiQue-Ans v1.0 dev final held-out slice",official_test=False,
        upstream=prior.CONFIG["upstream"],protocol_sha256=digest(PROTOCOL),manifest_sha256=digest(DATA/"manifest.json"),
        seed=P["seed"],sample_by_hop=Counter(x["hops"] for x in labels.values()),main=stats["main"],by_hop=stats["by_hop"],
        paired=stats["paired"],repeat=stats["repeat"],cost_audit=audit,exceptions=failures,
        descriptive_overlap=strings,review=dict(n=len(review),tags=Counter(t for x in review.values() for t in x["tags"])),
        separate_engineering_evidence=dict(application_passed=17,application_n=18,unit_tests=7,replay_n=92),
        conclusion="Compact is the best-supported incremental change; Plan has the highest observed accuracy but its paired increment over Compact is uncertain. Retain both options."))
if __name__=="__main__":finalize()
