"""Benchmark generation reads only public tasks and hashed private-per-question pools."""
import fcntl
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
import tiktoken
from phase5.common import D, DATA, OUT, P, load, save, verify, digest, now, prior
from phase4.runtime import Tools, execute, parse_answer
from phase4.knowledge import Encoder
from transport import Transport

class Client(Transport):
    def chat(self,*args,**kwargs):
        result=super().chat(*args,**kwargs)
        result["request_id"]=str(self.n)
        return result

def main():
    verify()
    manifest=load(DATA/"manifest.json")
    assert digest(D/"freeze.json")==manifest["freeze_sha256"]
    assert digest(DATA/"tasks.json")==manifest["tasks_sha256"]
    tasks=load(DATA/"tasks.json")
    for q,files in manifest["pools"].items():
        for name,sig in files.items():
            assert digest(DATA/"pools"/q/name)==sig
    pending=[]
    for split in ("main","repeat"):
        for i,t in enumerate(tasks):
            if split=="repeat" and t["qid"] not in manifest["repeat"]: continue
            arms=P["methods"] if split=="main" else ["original","plan"]
            for arm in arms[i%len(arms):]+arms[:i%len(arms)]:
                dest=OUT/split/t["qid"]/arm
                if not (dest/"result.json").exists():
                    pending.append((t,arm,dest))
    if not pending: return
    encoder=Encoder()
    encoder.encode(["Initialize local encoder"],normalize_embeddings=True)
    tokenizer=tiktoken.encoding_for_model("gpt-4o")
    first=DATA/"pools"/tasks[0]["qid"]
    prior.shared_semantic=prior.SemanticSearchTool(str(first/"chunks.json"),str(first),"data/all-MiniLM-L6-v2","cpu")
    def run(job):
        t,arm,folder=job
        folder.mkdir(parents=True,exist_ok=True)
        attempt=folder/str(time.time_ns())
        attempt.mkdir()
        llm=Client(attempt,str(folder),P,ledger=OUT/"ledger.jsonl",limit=8_000_000)
        seq=0
        def emit(kind,data):
            nonlocal seq
            seq+=1
            prior.append(attempt/"trace.jsonl",dict(seq=seq,kind=kind,**data))
            return seq
        start=time.monotonic()
        try:
            if arm=="iterative":
                registry=prior.Tools(t["qid"],attempt,pool_root=DATA/"pools")
                answer=prior.fixed(t,arm,registry,llm)
                result=dict(**parse_answer(answer),termination="fixed_schedule")
            else:
                pool=DATA/"pools"/t["qid"]
                chunks={c["id"]:dict(content=c["text"],id=c["id"]) for c in load(pool/"chunks.json")}
                index=pickle.loads((pool/"sentence_index.pkl").read_bytes())
                snap=(None,chunks,index["sentences"],index["sentence_to_chunk"],index["embeddings"])
                result=execute(t["question"],arm,llm,lambda ev:Tools.from_snapshot(snap,encoder,ev,emit,tokenizer),
                               chunks,emit,application=False)
            if llm.failed: raise RuntimeError("transport failure")
        except Exception as exc:
            result=dict(raw_answer="",normalized_answer=None,answer_status="execution_failed",termination="failure",error=str(exc))
        finally:
            llm.http.close()
        result.update(qid=t["qid"],method=arm,attempt=attempt.name,seconds=time.monotonic()-start)
        save(folder/"result.json",result)
        print(folder,result["termination"],flush=True)
    with prior.session() as s:
        models=prior.get(s,"/models")
        assert P["model"] in [r["id"] for r in models["data"]]
        before=prior.balance(s)
        prior.append(OUT/"sessions.jsonl",dict(start=now(),models=models,jobs=len(pending)))
        with ThreadPoolExecutor(P["workers"]) as pool:
            list(pool.map(run,pending))
        after=prior.balance(s)
        prior.append(OUT/"sessions.jsonl",dict(end=now(),delta={k:str(before[k]-v) for k,v in after.items()}))
if __name__=="__main__":
    with (OUT/"stage.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
