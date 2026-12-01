"""Verify live API state against already captured application runs after restarting."""
import json
from pathlib import Path
import requests

def verify(base):
    folder = Path(__file__).resolve().parents[2]/".runtime/application"
    files = sorted((folder/"runs").glob("A*.json"))
    assert len(files)==18
    checked = []
    with requests.Session() as client:
        def get(path):
            r = client.get(base+path,timeout=15)
            r.raise_for_status()
            return r.json()
        assert get("/health")["revision"]==5
        docs = get("/documents")
        assert len(docs)==5
        for f in files:
            row = json.loads(f.read_text())
            sid,rid = row["run"]["session"],row["run"]["id"]
            assert get(f"/sessions/{sid}/runs/{rid}")==row["run"]
            assert get(f"/sessions/{sid}/runs/{rid}/trace")==row["trace"]
            assert any(t["id"]==rid for t in get(f"/sessions/{sid}")["turns"])
            checked.append(row["task"]["id"])
        first,second = (json.loads(files[i].read_text()) for i in (0,2))
        r=client.get(base+f"/sessions/{first['run']['session']}/runs/{second['run']['id']}/trace",timeout=15)
        assert r.status_code==404
    (folder/"restart.json").write_text(json.dumps(dict(tasks=checked,documents=len(docs),
                    trace_exact=True,run_exact=True,session_isolated=True),indent=2)+"\n")
if __name__=="__main__":
    import sys
    verify(sys.argv[1] if len(sys.argv)>1 else "http://127.0.0.1:8765")
