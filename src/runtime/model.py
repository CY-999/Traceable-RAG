"""DeepSeek wire compatibility with persistent per-attempt budget and bounded retry."""
import json
import math
import time
import uuid
from datetime import datetime
from decimal import Decimal

import requests
from src.runtime.shared import P
from scripts.provider import BASE, BJ, session

class ModelFailure(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.code = code

class Client:
    def __init__(self, store, rid, emit, limit, seconds, http=None):
        self.store, self.rid, self.emit, self.limit = store, rid, emit, limit
        try:
            self.http = session() if http is None else http
        except RuntimeError as exc:
            raise ModelFailure("model_credentials") from exc
        self.deadline = time.monotonic() + seconds
        self.used = Decimal(0)
        self.input = self.output = self.cached = self.attempts = self.successes = 0
        self.call_ids = set()

    def metrics(self):
        return dict(input_tokens=self.input,output_tokens=self.output,cached_input_tokens=self.cached,
                    cny=float(self.used),model_requests=self.attempts,model_responses=self.successes)

    def chat(self, messages, tools=None, temperature=0.0):
        cap = P["max_output_tokens"]
        body = dict(model=P["model"],messages=messages,temperature=temperature,max_tokens=cap,
                    thinking={"type":P["thinking"]})
        if tools:
            body.update(tools=tools,tool_choice="auto")
        bound = len(json.dumps(body).encode()) + 4096 + 128*len(messages)
        for attempt in range(2):
            remaining = self.deadline-time.monotonic()
            if remaining <= 0:
                raise ModelFailure("deadline_exhausted")
            key = uuid.uuid4().hex
            if not self.store.reserve(self.rid,key,bound*2+cap*8,self.limit):
                raise ModelFailure("budget_exhausted")
            clock = datetime.now(BJ)
            start = time.monotonic()
            self.attempts += 1
            self.emit("model_request",dict(request_id=key,attempt=attempt+1,body=body,started=clock.isoformat()))
            try:
                response = self.http.post(BASE+"/chat/completions",json=body,allow_redirects=False,
                                          timeout=(min(5,remaining/2),min(25,remaining/2)))
            except requests.ConnectTimeout:
                self.store.settle(key,0,"0")
                self.error(key,"connect_timeout",start,attempt==0)
                if attempt==0:
                    time.sleep(.2)
                    continue
                raise ModelFailure("model_timeout")
            except requests.Timeout as exc:
                self.error(key,"read_timeout",start)
                raise ModelFailure("model_timeout") from exc
            except requests.RequestException as exc:
                self.error(key,"model_network",start)
                raise ModelFailure("model_network") from exc
            if response.status_code == 429:
                self.store.settle(key,0,"0")
                self.error(key,"rate_limited",start,attempt==0,429)
                if attempt==0:
                    time.sleep(.5)
                    continue
                raise ModelFailure("rate_limited")
            if response.status_code != 200:
                self.error(key,"model_http",start,status=response.status_code)
                raise ModelFailure("model_http")
            try:
                data = response.json()
                usage = data["usage"]
                hit, miss, out = (usage[k] for k in ("prompt_cache_hit_tokens","prompt_cache_miss_tokens","completion_tokens"))
                if (any(type(x) is not int or x < 0 for x in (hit,miss,out)) or
                    hit+miss != usage["prompt_tokens"] or hit+miss > bound or out > cap):
                    raise ValueError("usage")
            except (KeyError,TypeError,ValueError) as exc:
                self.error(key,"invalid_usage",start)
                raise ModelFailure("invalid_model_response") from exc
            peak = Decimal(".04")*hit + 2*miss + 8*out
            h = clock.hour
            peak_hours = clock.weekday()<5 and (9<=h<12 or 14<=h<18)
            cost = peak/(1_000_000 if peak_hours else 2_000_000)
            self.store.settle(key,math.ceil(peak),str(cost))
            self.used += cost
            self.input += hit+miss
            self.cached += hit
            self.output += out
            try:
                choice = data["choices"][0]
                message = self.message(choice, bool(tools))
            except (AttributeError, IndexError, TypeError, KeyError, ValueError) as exc:
                self.error(key,"invalid_model_response",start,usage=usage,cny=float(cost))
                raise ModelFailure("invalid_model_response") from exc
            self.successes += 1
            self.emit("model_response",dict(request_id=key,message=message,usage=usage,cny=float(cost),
                                            model=data.get("model"),seconds=round(time.monotonic()-start,6)))
            return dict(message=message,cost=float(cost),request_id=key)

    def error(self, key, code, start, retry=False, status=None, **metrics):
        self.emit("model_error",dict(request_id=key,code=code,http_status=status,retry=retry,
                                     seconds=round(time.monotonic()-start,6),**metrics))

    def message(self, choice, allows_tools):
        m = choice["message"]
        content = m.get("content")
        raw_calls = m.get("tool_calls") or []
        if m.get("role") != "assistant" or (content is not None and not isinstance(content,str)):
            raise ValueError("invalid content or role")
        if not raw_calls:
            if choice["finish_reason"] != "stop" or not isinstance(content,str) or not content.strip():
                raise ValueError("invalid final response")
            return m
        if not allows_tools or choice["finish_reason"]!="tool_calls" or not isinstance(raw_calls,list) or len(raw_calls)>12:
            raise ValueError("invalid call batch")
        for c in raw_calls:
            key, func = c["id"], c["function"]
            if not isinstance(key,str) or not key or key in self.call_ids or not isinstance(func["name"],str):
                raise ValueError("invalid call id or name")
            self.call_ids.add(key)
            args = func["arguments"]
            try:
                valid = isinstance(json.loads(args),dict)
            except (ValueError,TypeError):
                valid = False
            if not valid:
                # Keep original wire arguments in a separate event before giving the loop a valid object.
                self.emit("invalid_tool_arguments",dict(tool_call_id=key,tool=func["name"],raw=args))
                func["arguments"] = "{}"
        return m
