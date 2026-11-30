import subprocess
from phase5.common import *
dest=D/"freeze.json"
if dest.exists():
    verify()
else:
    assert not DATA.exists()
    replay=load(OUT/"preflight-replay.json")
    assert replay["passed"]==replay["count"]==92 and (OUT/"preflight-tests.log").read_text().strip().endswith("OK")
    commit=subprocess.check_output(["git","-C","upstream/arag","rev-parse","HEAD"],text=True).strip()
    assert commit==prior.CONFIG["upstream"] and not subprocess.check_output(["git","-C","upstream/arag","status","--porcelain"])
    files=[*D.glob("*.py"),D/"protocol.json",*Path("phase4").glob("*.py"),Path("phase3/runtime.py"),Path("phase3/protocol.json"),
           Path("phase2/run.py"),Path("phase2/transport.py"),Path("phase2/protocol.json"),Path("phase2/diagnose.py"),
           *Path("phase2/vendor/metrics").glob("*.py"),Path("scripts/provider.py"),Path("requirements.lock"),
           Path("data/all-MiniLM-L6-v2/model.safetensors")]
    save(dest,dict(created=now(),upstream=commit,sha256={str(p):digest(p) for p in files}))
