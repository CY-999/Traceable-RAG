"""Import the pinned public source corpus through the HTTP document endpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import requests

def seed(base):
    root = Path(__file__).resolve().parents[2]
    for row in json.loads((root/"configs/corpus-manifest.json").read_text()):
        content = (root/"data/corpus"/row["file"]).read_bytes()
        if hashlib.sha256(content).hexdigest()!=row["sha256"]:
            raise ValueError("corpus checksum mismatch: "+row["id"])
        r = requests.put(base+"/documents/"+row["id"],data=content,timeout=180,headers={
            "Content-Type":"application/octet-stream","X-Filename":row["file"],
            "X-Source":row["source"],"X-Title":row["title"]})
        r.raise_for_status()
        print(row["id"],len(r.json()["passages"]),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--url",default="http://127.0.0.1:8765")
    seed(p.parse_args().url)
