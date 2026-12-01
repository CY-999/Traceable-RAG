"""Offline reconciliation of immutable application artifacts and the SQLite budget ledger."""
import argparse
import hashlib
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path
import sqlite3
from statistics import mean, median

from src.runtime.runtime import parse_answer
from benchmarks.application.validate import grade

ROOT = Path(__file__).resolve().parents[2]

def audit(path, dbpath):
    expected = (ROOT/"results/application/task-freeze.sha256").read_text().split()[0]
    assert hashlib.sha256((ROOT/"configs/application-tasks.json").read_bytes()).hexdigest()==expected
    tasks = json.loads((ROOT/"configs/application-tasks.json").read_text())
    metrics, actions, statuses, latencies, overhead = Counter(), Counter(), Counter(), [], []
    actual = Decimal(0)
    request_ids = set()
    gates, citations = 0, 0
    for task in tasks:
        result = json.loads((path/(task["id"]+".json")).read_text())
        run = result["run"]
        output = run["output"]
        history = result["trace"]["events"]
        assert (task==result["task"] and result["trace"]["session_id"]==run["session"] and
                result["trace"]["run_id"]==run["id"] and result["rules"]==grade(task,output))
        assert parse_answer(output["raw_answer"])=={k:output[k] for k in parse_answer(output["raw_answer"])}
        statuses.update([output["answer_status"]])
        gates += result["rules"]["pass_rules"]
        latencies.append(output["seconds"])
        for k,v in output["metrics"].items():
            if k != "cny":
                metrics[k] += v
        requests = {e["request_id"] for e in history if e["kind"]=="model_request"}
        successful = [e for e in history if e["kind"]=="model_response"]
        for response in successful:
            assert response["request_id"] in requests
            actual += Decimal(str(response["cny"]))
        assert request_ids.isdisjoint(requests)
        request_ids.update(requests)
        overhead.append(output["seconds"]-sum(e["seconds"] for e in successful))
        by_seq = {e["seq"]:e for e in history}
        shown = {e["passage_id"] for e in history if e["kind"]=="exposure" and e["new_content"]}
        for c in output["citations"]:
            assert c["passage_id"] in shown
            for seq in c["observations"]:
                assert any(obs["passage_id"]==c["passage_id"] for obs in by_seq[seq]["observations"])
            citations += 1
        actions.update(e["tool"] for e in history if e["kind"]=="tool")
    with sqlite3.connect(dbpath) as db:
        charges = list(db.execute("SELECT id,peak,actual FROM charges"))
        by_id = {rid:(bound,bill) for rid,bound,bill in charges}
        assert request_ids <= by_id.keys()
        accounted = sum(Decimal(by_id[rid][1]) for rid in request_ids)
        assert accounted==actual
        stage_peak = sum(peak for _,peak,_ in charges)
        assert stage_peak<=5_000_000
        assert db.execute("PRAGMA integrity_check").fetchone()[0]=="ok"
    return dict(tasks=len(tasks),accepted=gates,status=statuses,usage=metrics,tools=actions,citations=citations,
                seconds=dict(mean=mean(latencies),median=median(latencies),max=max(latencies),
                             mean_outside_model_io=mean(overhead)),
                cny=str(actual),phase4_ledger_peak_micro=stage_peak,application_requests=len(request_ids))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--db",type=Path,default=ROOT/".runtime/application/agent.sqlite")
    p.add_argument("--application",type=Path,default=ROOT/".runtime/application/runs")
    p.add_argument("--out",type=Path,default=ROOT/".runtime/application/audit.json")
    args=p.parse_args()
    args.out.write_text(json.dumps(audit(args.application,args.db),ensure_ascii=False,indent=2)+"\n")
