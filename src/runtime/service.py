"""Manage an exclusive task per Session and use a consistent document snapshot."""
import json
import time
import tiktoken

from src.runtime.knowledge import Encoder, Knowledge
from src.runtime.model import Client, ModelFailure
from src.runtime.runtime import Tools, execute, parse_answer
from src.runtime.storage import Storage

class Service:
    def __init__(self, path, encoder=None, client_factory=Client):
        self.store = Storage(path)
        self.knowledge = Knowledge(self.store,encoder or Encoder())
        self.client_factory = client_factory
        self.tokenizer = tiktoken.encoding_for_model("gpt-4o")

    def context(self, session, question, token_budget):
        history = []
        if token_budget:
            for turn in reversed(session["turns"]):
                output = turn["output"]
                if not output or output["answer_status"] not in {"answered","unknown"}:
                    continue
                item = dict(question=turn["question"],answer=output["normalized_answer"])
                candidate = [item]+history
                if len(self.tokenizer.encode_ordinary(json.dumps(candidate,ensure_ascii=False))) > token_budget:
                    break
                history = candidate
                if len(history)==5:
                    break
        if not history:
            return question, 0
        return ("Conversation history, for resolving references only:\n" +
                json.dumps(history,ensure_ascii=False)+"\n\nCurrent question:\n"+question), len(history)

    def ask(self, sid, question, policy, history_tokens, run_limit, seconds):
        start = time.monotonic()
        rid = self.store.begin(sid,question,policy)
        def emit(kind, payload):
            return self.store.event(rid,kind,payload)
        client = None
        revision = None
        history_count = 0
        try:
            snapshot = self.knowledge.snapshot()
            revision = snapshot[0]
            query,history_count = self.context(self.store.session(sid),question,history_tokens)
            emit("start",dict(policy=policy,revision=revision,history_turns=history_count,
                              history_tokens=history_tokens,run_limit_micro=run_limit,timeout_seconds=seconds))
            client = self.client_factory(self.store,rid,emit,run_limit,seconds)
            def tools(evidence):
                return Tools.from_snapshot(snapshot,self.knowledge.encoder,evidence,emit,self.tokenizer)
            output = execute(query,policy,client,tools,snapshot[1],emit)
        except Exception as exc:
            code = exc.code if isinstance(exc,ModelFailure) else "runtime_error"
            emit("run_error",dict(code=code,type=type(exc).__name__))
            output = dict(**{**parse_answer(""),"answer_status":"execution_failed"},termination=code,
                          citations=[],invalid_citations=[],loops=0,tools=0,evidence_counts={})
        finally:
            if client is not None:
                client.http.close()
        metrics = (client.metrics() if client is not None else
                   dict(input_tokens=0,output_tokens=0,cached_input_tokens=0,cny=0,model_requests=0,model_responses=0))
        output.update(metrics=metrics,revision=revision,history_turns=history_count,seconds=round(time.monotonic()-start,6))
        state = {"answered":"completed","unknown":"completed","budget_exhausted":"budget_exhausted",
                 "parse_error":"parse_error","execution_failed":"failed"}[output["answer_status"]]
        self.store.finish(rid,state,output)
        return self.store.run(sid,rid)
