"""Export review packets only after all scoring. Include exact shown text and query order."""
from .common import DATA, OUT, load
from src.baselines.run import save
from benchmarks.baselines.diagnose import lines
from src.strategies.runtime import visible

def packets():
    selected=load(OUT/"review-sample.json")
    ids=sorted({q for v in selected.values() for q in v["selected"]})
    labels=load(DATA/"labels.json")
    questions={t["qid"]:t["question"] for t in load(DATA/"tasks.json")}
    dest=OUT/"review"
    dest.mkdir(exist_ok=True)
    for q in ids:
        arms={}
        for a in ("original","compact","plan"):
            f=OUT/"main"/q/a
            r=load(f/"result.json");trace=lines(f/r["attempt"]/"trace.jsonl")
            events=[e for e in trace if e["kind"]=="tool"]
            sent={e["tool_call_id"] for e in trace if e["kind"]=="exposure"}
            inputs=[dict(tool=e["tool"],content=e["result"],shown=e["tool_call_id"] in sent) for e in events]
            arms[a]=dict(raw=r["raw_answer"],stop=r["termination"],actions=[(e["tool"],e["args"]) for e in events],
                         shown=visible(inputs),cited=r.get("citations",[]))
        save(dest/(q+".json"),dict(question=questions[q],gold=labels[q],arms=arms,
             strata=[s for s,v in selected.items() if q in v["selected"]]))
if __name__=="__main__":packets()
