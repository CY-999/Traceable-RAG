"""Deterministic failure injection and API tests. No external model calls."""
import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import requests

from app.main import create_app
from src.runtime.model import Client
from src.runtime.runtime import parse_answer
from src.runtime.storage import Storage

class Encoder:
    def encode(self, texts, **kwargs):
        def features(text):
            return [float(word in text.lower()) for word in ("citrus","violet","bridge","airport")] + [0.1]
        items = np.array([features(t) for t in texts],dtype="float32")
        return items/np.linalg.norm(items,axis=1,keepdims=True)

class Wire:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
    def post(self, url, **options):
        self.requests.append(options["json"])
        answer = self.responses.pop(0)
        if isinstance(answer,Exception):
            raise answer
        return answer
    def close(self):
        pass

class Response:
    def __init__(self,message,status=200):
        self.message,self.status_code = message,status
    def json(self):
        return dict(usage=dict(prompt_cache_hit_tokens=0,prompt_cache_miss_tokens=100,
            completion_tokens=20,prompt_tokens=100),choices=[dict(message=self.message,
            finish_reason="tool_calls" if self.message.get("tool_calls") else "stop")])

def action(cid, name, args):
    return dict(id=cid,type="function",function=dict(name=name,arguments=json.dumps(args)))

def tools(*calls):
    return Response(dict(role="assistant",content=None,tool_calls=list(calls)))

def final(answer):
    return Response(dict(role="assistant",content=answer))

class SystemTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db = Path(self.temp.name)/"storage.sqlite"
        self.wires = []
        def build(store, rid, emit, limit, seconds):
            return Client(store,rid,emit,limit,seconds,http=self.wires.pop(0))
        self.app = create_app(self.db,encoder=Encoder(),client_factory=build)

    def upload(self,c, text, doc="item",filename="data.txt"):
        r = c.put("/documents/"+doc,content=text.encode(),headers={"X-Filename":filename,
                  "X-Source":"https://example.org/source","X-Title":"Reference"})
        self.assertEqual(r.status_code,200,r.text)
        return r.json()["passages"][0]["id"]

    def sid(self,c):
        return c.post("/sessions").json()["id"]

    def ask(self,c,sid,question="What does the reference say?",**kwargs):
        r = c.post(f"/sessions/{sid}/turns",json=dict(question=question,**kwargs))
        self.assertEqual(r.status_code,200,r.text)
        return r.json()

    def trace(self,c,row):
        r = c.get(f"/sessions/{row['session']}/runs/{row['id']}/trace")
        self.assertEqual(r.status_code,200,r.text)
        return r.json()["events"]

    def test_tool_validation_duplicate_evidence_and_bad_citation(self):
        with TestClient(self.app) as c:
            cid = self.upload(c,"The citrus region uses the river bridge for surface transport.")
            self.wires.append(Wire([
                tools(action("1","keyword_search",[]),action("2","semantic_search",{"query":"citrus","top_k":0}),
                      action("3","keyword_search",{"keywords":["unmatchable"]}),
                      action("4","keyword_search",{"keywords":["citrus"]}),
                      action("5","keyword_search",{"keywords":["citrus"]})),
                tools(action("6","read_chunk",{"chunk_ids":[cid,cid]})),
                final(f"Answer: the river bridge\nEvidence: reported in [{cid}]. Also [999].")]))
            row = self.ask(c,self.sid(c))
            out = row["output"]
            self.assertEqual(out["invalid_citations"],["999"])
            source = out["citations"][0]
            self.assertTrue(source["recalled"] and source["exposed"] and source["full_read"] and source["cited"])
            trace = self.trace(c,row)
            actions = [e for e in trace if e["kind"]=="tool"]
            self.assertEqual([e["meta"].get("error") for e in actions][:3],["invalid_arguments","invalid_arguments",None])
            self.assertEqual(actions[2]["observations"],[])
            self.assertFalse(actions[4]["observations"][0]["new_passage"])
            self.assertEqual(actions[-1]["meta"]["already_read_count"],1)
            self.assertEqual([e["new_content"] for e in trace if e["kind"]=="exposure"][:2],[True,False])

    def test_unexposed_after_model_timeout_and_no_retry(self):
        with TestClient(self.app) as c:
            cid = self.upload(c,"A long and exact qualifying citrus phrase.")
            w = Wire([tools(action("one","read_chunk",{"chunk_ids":[cid]})),requests.ReadTimeout("sensitive detail")])
            self.wires.append(w)
            row = self.ask(c,self.sid(c))
            self.assertEqual(row["output"]["termination"],"model_timeout")
            self.assertEqual(row["output"]["answer_status"],"execution_failed")
            self.assertEqual(row["output"]["evidence_counts"],{"full_read":1})
            self.assertEqual(len(w.requests),2)
            self.assertNotIn("sensitive detail",json.dumps(self.trace(c,row)))

    def test_connect_retry_bound_budget_and_bad_model_response(self):
        with TestClient(self.app) as c:
            sid = self.sid(c)
            w=Wire([requests.ConnectTimeout("private"),requests.ConnectTimeout("private")])
            self.wires.append(w)
            self.assertEqual(self.ask(c,sid)["output"]["termination"],"model_timeout")
            self.assertEqual(len(w.requests),2)
            w=Wire([final("Answer: UNKNOWN — missing benchmark data")])
            self.wires.append(w)
            denied=self.ask(c,sid,budget_micro_cny=0)
            self.assertEqual(denied["output"]["answer_status"],"budget_exhausted")
            self.assertFalse(w.requests)
            self.wires.append(Wire([Response(dict(role="assistant",content=[]))]))
            self.assertEqual(self.ask(c,sid)["output"]["termination"],"invalid_model_response")

    def test_document_replacement_delete_and_historical_source(self):
        with TestClient(self.app) as c:
            old = self.upload(c,"This citrus source is now outdated.")
            self.assertEqual(old,self.upload(c,"This citrus source is now outdated."))
            sid=self.sid(c)
            self.wires.append(Wire([tools(action("r","read_chunk",{"chunk_ids":[old]})),
                                    final(f"Answer: citrus\nEvidence: [{old}]")]))
            first=self.ask(c,sid)
            new=self.upload(c,"The violet source supersedes the previous version.",filename="new.md")
            self.assertGreater(new,old)
            self.wires.append(Wire([tools(action("s","semantic_search",{"query":"violet","top_k":1})),
                                    final(f"Answer: violet\nEvidence: [{old}] [{new}]")]))
            changed=self.ask(c,sid,"What is the current source?")
            self.assertEqual(changed["output"]["invalid_citations"],[str(old)])
            self.assertEqual(changed["output"]["citations"][0]["passage_id"],str(new))
            self.assertEqual(c.delete("/documents/item").status_code,200)
            self.assertEqual(c.get("/documents/item").status_code,404)
            historical=c.get(f"/sessions/{sid}/runs/{first['id']}").json()["output"]["citations"][0]
            self.assertIn("citrus",historical["excerpts"][0])
            self.wires.append(Wire([tools(action("s","semantic_search",{"query":"violet"})),
                                    final("Answer: UNKNOWN\nEvidence: there are no documents")]))
            empty=self.ask(c,sid)
            self.assertEqual(empty["output"]["evidence_counts"],{})

    def test_session_isolation_busy_and_restart_recovery(self):
        with TestClient(self.app) as c:
            a,b=self.sid(c),self.sid(c)
            self.wires.append(Wire([final("Answer: Mars\nEvidence: historical example")]))
            original=self.ask(c,a,"Which planet?")
            pending=self.app.state.service.store.begin(a,"Interrupted request","plan")
            self.assertEqual(c.post(f"/sessions/{a}/turns",json={"question":"Busy?"}).status_code,409)
            self.assertEqual(c.get(f"/sessions/{b}/runs/{original['id']}/trace").status_code,404)
            self.assertEqual(c.post(f"/sessions/{b}/turns",json={"question":"x","policy":"bad"}).json()["error"]["code"],"validation_error")
        with TestClient(self.app) as c:
            self.assertEqual(c.get(f"/sessions/{a}/runs/{pending}").json()["state"],"interrupted")
            one=Wire([final("Answer: UNKNOWN — No suitable passage")])
            two=Wire([final("Answer: UNKNOWN (no history)")])
            three=Wire([final("Answer: UNKNOWN")])
            self.wires.extend([one,two,three])
            self.assertEqual(self.ask(c,a,"And its moon?")["output"]["history_turns"],1)
            self.assertIn("Mars",one.requests[0]["messages"][1]["content"])
            self.assertEqual(self.ask(c,b,"And its moon?")["output"]["history_turns"],0)
            self.assertEqual(two.requests[0]["messages"][1]["content"],"And its moon?")
            self.assertEqual(self.ask(c,a,"And its moon?",history_tokens=0)["output"]["history_turns"],0)
            self.assertEqual(three.requests[0]["messages"][1]["content"],"And its moon?")

    def test_loop_limit_preserves_forced_answer_and_context_limit(self):
        with TestClient(self.app) as c:
            sid=self.sid(c)
            w=Wire([tools(action(str(i),"keyword_search",{"keywords":["absent"]}))
                    for i in range(8)]+[final("Answer: UNKNOWN — exhausted the lookup")])
            self.wires.append(w)
            output=self.ask(c,sid)["output"]
            self.assertEqual(output["termination"],"loop_limit")
            self.assertEqual(output["answer_status"],"unknown")
            self.assertEqual(output["tools"],8)
            self.assertEqual(len(w.requests),9)
            self.assertNotIn("tools",w.requests[-1])
            text=" ".join("Citrus vocabulary repeats without punctuation" for _ in range(3000))
            r=c.put("/documents/long",content=text.encode(),headers={"X-Filename":"long.txt"})
            ids=[x["id"] for x in r.json()["passages"][:80]]
            # Multiple large observations use the actual tokenizer and upstream pre-step guard.
            w=Wire([tools(*(action(str(i),"read_chunk",{"chunk_ids":ids[i:i+20]})
                            for i in range(0,80,20))),
                    final("Answer: UNKNOWN — context exhausted")])
            self.wires.append(w)
            out=self.ask(c,sid,history_tokens=0)["output"]
            self.assertEqual(out["termination"],"context_limit")
            self.assertNotIn("tools",w.requests[-1])

    def test_answer_parser_and_stage_limit(self):
        raw="**Answer:** UNKNOWN — unavailable\n\n**Evidence:** missing"
        self.assertEqual(parse_answer(raw),dict(raw_answer=raw,normalized_answer="UNKNOWN",
                                                answer_status="unknown",explanation="missing"))
        self.assertEqual(parse_answer("Answer: \nEvidence: [4]")["answer_status"],"parse_error")
        self.assertEqual(parse_answer("Unstructured text.")["answer_status"],"parse_error")
        store=Storage(self.db)
        rid=store.begin(store.session()["id"],"cost","plan")
        self.assertTrue(store.reserve(rid,"one",4_999_999,5_000_000))
        self.assertFalse(store.reserve(rid,"two",2,5_000_000))
        store.settle("one",0,"0")
        self.assertTrue(store.reserve(rid,"two",2,5_000_000))

if __name__ == "__main__":
    unittest.main()
