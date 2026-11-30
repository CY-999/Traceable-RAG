from datetime import datetime
from pathlib import Path
from phase4.shared import prior
from phase4.replay import digest
from diagnose import lines

D=Path("phase5")
DATA=D/"data"
OUT=D/"results"
P=prior.load(D/"protocol.json")
load,save=prior.load,prior.save
def now():
    return datetime.now(prior.BJ).isoformat()
def verify():
    frozen=load(D/"freeze.json")
    for name,value in frozen["sha256"].items():
        if digest(Path(name))!=value:
            raise RuntimeError("Frozen source mismatch: "+name)
