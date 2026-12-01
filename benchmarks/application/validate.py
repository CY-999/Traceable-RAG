"""Run the fixed public-document suite through the live, networked API."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import requests

ROOT = Path(__file__).resolve().parents[2]
def grade(task, output):
    answer = output["answer_status"]
    valid = not output["invalid_citations"]
    if task["type"] == "abstention":
        return dict(pass_rules=answer=="unknown" and valid,status_ok=answer=="unknown",
                    missing_patterns=[],missing_sources=[],valid_citations=valid)
    text = unicodedata.normalize("NFKC", (output["normalized_answer"] or "")+"\n"+output["explanation"])
    docs={c["doc"] for c in output["citations"]}
    missing_patterns=[s for s in task["patterns"] if not re.search(s,text,re.I)]
    missing_sources=[group for group in task["sources"] if not docs.intersection(group)]
    return dict(pass_rules=answer=="answered" and valid and not missing_patterns and not missing_sources,
                status_ok=answer=="answered",missing_patterns=missing_patterns,
                missing_sources=missing_sources,valid_citations=valid)

def validate(base, output):
    data = (ROOT/"configs/application-tasks.json").read_bytes()
    expected = (ROOT/"results/application/task-freeze.sha256").read_text().split()[0]
    assert hashlib.sha256(data).hexdigest() == expected
    output.mkdir(parents=True,exist_ok=False)
    groups = {}
    for row in json.loads(data):
        groups.setdefault(row["group"],[]).append(row)
    def execute(tasks):
        try:
            with requests.Session() as cli:
                r = cli.post(base+"/sessions",timeout=20)
                r.raise_for_status()
                sid = r.json()["id"]
                outcomes = []
                for t in tasks:
                    r = cli.post(f"{base}/sessions/{sid}/turns",json={"question":t["question"]},timeout=110)
                    r.raise_for_status()
                    rec = r.json()
                    trace = cli.get(f"{base}/sessions/{sid}/runs/{rec['id']}/trace",timeout=20)
                    trace.raise_for_status()
                    result = dict(task=t,run=rec,rules=grade(t,rec["output"]),trace=trace.json())
                    (output/(t["id"]+".json")).write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
                    print(t["id"],rec["output"]["answer_status"],result["rules"]["pass_rules"],flush=True)
                    outcomes.append(result)
                return outcomes
        except (requests.RequestException,ValueError,KeyError) as exc:
            (output/(tasks[0]["group"]+"-error.json")).write_text(json.dumps(dict(
                tasks=[t["id"] for t in tasks],error=str(exc)),ensure_ascii=False,indent=2))
            return []
    with ThreadPoolExecutor(4) as workers:
        rows = sorted([r for group in workers.map(execute,groups.values()) for r in group],key=lambda r:r["task"]["id"])
    summary = dict(finished=datetime.now().astimezone().isoformat(),tasks=sum(map(len,groups.values())),
                   received=len(rows),passed=sum(r["rules"]["pass_rules"] for r in rows),
                   rows=[dict(id=r["task"]["id"],run=r["run"]["id"],session=r["run"]["session"],
                              **r["rules"],**r["run"]["output"]["metrics"]) for r in rows])
    (output/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--url",default="http://127.0.0.1:8765")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    validate(args.url,args.out)
