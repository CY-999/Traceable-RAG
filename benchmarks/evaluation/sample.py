"""Sample holdout only after freezing runtime. Enforce component and question disjointness."""
import pickle
import random
import re
from collections import Counter
from datetime import datetime
from .common import DATA, FREEZE, P, ROOT, digest, verify
from src.baselines import run as prior
from benchmarks.baselines.prepare_dev import split_sentences, ENCODER
from benchmarks.baselines.diagnose import lines

def norm(s):
    return " ".join(re.findall(r"\w+",s.casefold()))

def components(row):
    steps=row["question_decomposition"]
    result=set()
    for s in steps:
        text=re.sub(r"#(\d+)",lambda m:steps[int(m[1])-1]["answer"],s["question"])
        result.update({("id",str(s["id"])),("text",norm(text))})
    return result

def prepare():
    from sentence_transformers import SentenceTransformer
    verify()
    freeze = FREEZE
    dest = DATA
    if (dest/"manifest.json").is_file():
        assert prior.load(dest/"manifest.json")["freeze_sha256"]==digest(freeze)
        return
    dev=prior.DATA/"dev.jsonl"
    assert digest(dev)==prior.load(prior.DATA/"manifest.json")["source_sha256"]
    rows=lines(dev)
    old=prior.load(prior.DATA/"tasks.json")+prior.load(ROOT/"data/questions.json")+prior.load(ROOT/"data/strategies/tasks.json")
    oldids={t["qid"] for t in old}
    known=[r for r in rows if r["id"] in oldids]
    assert len(known)==len(oldids)==85
    prior_components=set.union(*(components(r) for r in known))
    blocked=set(prior_components)
    bench=prior.load(ROOT/"data/benchmark-questions.json")
    banned_ids=oldids|{t["id"].removeprefix("musique_") for t in bench}
    questions={norm(t["question"]) for t in old+bench}
    rng=random.Random(P["seed"])
    chosen=[];repeat=[]; eligible={}
    for h,count in P["fresh_counts"].items():
        group=sorted((r for r in rows if r["answerable"] and len(r["question_decomposition"])==int(h)
                and r["id"] not in banned_ids and norm(r["question"]) not in questions and components(r).isdisjoint(prior_components)),key=lambda r:r["id"])
        eligible[h]=len(group)
        rng.shuffle(group)
        picked=[]
        for r in group:
            key=norm(r["question"])
            parts=components(r)
            if key in questions or parts&blocked: continue
            picked.append(r)
            questions.add(key)
            blocked.update(parts)
            if len(picked)==count: break
        if not picked: raise ValueError("empty hop stratum")
        chosen+=picked
        repeat.extend(r["id"] for r in picked[:P["repeat_per_hop"]])
    rng.shuffle(chosen)
    model=SentenceTransformer(ENCODER,device="cpu")
    public=[];labels={};hashes={}
    for r in chosen:
        q=r["id"]; paras=r["paragraphs"]
        folder=dest/"pools"/q
        folder.mkdir(parents=True,exist_ok=True)
        chunks=[{"id":str(p["idx"]),"text":p["title"]+"\n"+p["paragraph_text"]} for p in paras]
        lookup={c["id"]:c for c in chunks}
        assert len(chunks)==len(lookup)==20
        prior.save(folder/"chunks.json",chunks)
        sentences,parents=map(list,zip(*[(s,c["id"]) for c in chunks for s in split_sentences(c["text"])]))
        embeddings=model.encode(sentences,batch_size=16,normalize_embeddings=True,show_progress_bar=False)
        idx=dict(sentences=sentences,sentence_to_chunk=parents,embeddings=embeddings,chunks=lookup,model_name=ENCODER)
        (folder/"sentence_index.pkl").write_bytes(pickle.dumps(idx))
        hashes[q]={n:digest(folder/n) for n in ["chunks.json","sentence_index.pkl"]}
        public.append(dict(qid=q,question=r["question"]))
        labels[q]=dict(answer=r["answer"],aliases=r["answer_aliases"],hops=len(r["question_decomposition"]),
                       steps=r["question_decomposition"],support=[str(p["idx"]) for p in paras if p["is_supporting"]])
    prior.save(dest/"tasks.json",public)
    prior.save(dest/"labels.json",labels)
    prior.save(dest/"manifest.json",dict(created=datetime.now(prior.BJ).isoformat(),freeze_sha256=digest(freeze),source_sha256=digest(dev),
             seed=P["seed"],eligible_before_within_sample_exclusion=eligible,prior_task_count=len(oldids),prior_ids=sorted(oldids),prior_components=sorted(prior_components),
             selected_components={r["id"]:sorted(components(r)) for r in chosen},
             repeat=repeat,qids=[r["qid"] for r in public],pools=hashes,tasks_sha256=digest(dest/"tasks.json"),
             labels_sha256=digest(dest/"labels.json"),encoder_weights_sha256=digest(ROOT/ENCODER/"model.safetensors")))
    print("holdout",Counter(r["hops"] for r in labels.values()))
if __name__=="__main__":
    prepare()
