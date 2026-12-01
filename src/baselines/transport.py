"""Per-request audit and process-local concurrent reservations under a stage file lock."""
import json
import math
import threading
import time
import uuid
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from scripts.provider import BASE, BJ, append, session

OUT = Path(".runtime/baselines")
LEDGER = OUT / "ledger.jsonl"
guard = threading.Lock()


def reserve(request, label, micro, ledger=LEDGER, limit=5_000_000):
    with guard:
        held = {}
        if ledger.exists():
            for line in ledger.read_text().splitlines():
                e = json.loads(line)
                held[e["id"]] = e["micro_cny"]
        if sum(held.values()) + micro > limit:
            raise RuntimeError("stage budget exhausted")
        append(ledger, dict(id=request, label=label, state="reserved", micro_cny=micro))


class Transport:
    def __init__(self, folder, label, config, *, ledger=LEDGER, limit=5_000_000):
        self.ledger, self.limit = ledger, limit
        self.http = session()
        self.folder, self.label, self.config = folder, label, config
        self.failed = False
        self.n = 0

    def chat(self, messages, tools=None, temperature=0.0, *, json_object=False):
        if self.failed:
            raise RuntimeError("transport already failed for this trajectory")
        self.n += 1
        cap = self.config["max_output_tokens"]
        payload = dict(model=self.config["model"], messages=messages, temperature=temperature,
                       max_tokens=cap, thinking={"type": self.config["thinking"]})
        if json_object:
            payload["response_format"] = {"type": "json_object"}
        if tools:
            payload.update(tools=tools, tool_choice="auto")
        size = len(json.dumps(payload).encode()) + 4096 + 128 * len(messages)
        rid = uuid.uuid4().hex
        started = datetime.now(BJ)
        t = time.monotonic()
        event = dict(id=rid, label=self.label, seq=self.n, started=started.isoformat(), body=payload)
        try:
            reserve(rid, self.label, size * 2 + cap * 8, self.ledger, self.limit)
            r = self.http.post(BASE + "/chat/completions", json=payload, timeout=(15, 120), allow_redirects=False)
            event["http_status"] = r.status_code
            r.raise_for_status()
            data = r.json()
            event["response"] = data
            u = data["usage"]
            hit, miss, out = (u[k] for k in ("prompt_cache_hit_tokens","prompt_cache_miss_tokens","completion_tokens"))
            if hit + miss != u["prompt_tokens"] or hit + miss > size or out > cap:
                raise ValueError("unexpected usage fields")
            peak_micro = Decimal(".04") * hit + 2 * miss + 8 * out
            with guard:
                append(self.ledger, dict(id=rid, label=self.label, state="settled_peak", micro_cny=math.ceil(peak_micro)))
            # Baseline measurements were recorded on 2026-11-30, a Monday. Night rates need no holiday lookup.
            h = started.hour
            peak = started.weekday() < 5 and (9 <= h < 12 or 14 <= h < 18)
            cost = peak_micro / (1000000 if peak else 2000000)
            event["cny"] = str(cost)
            choice = data["choices"][0]
            if choice["finish_reason"] not in ("stop","tool_calls"):
                raise ValueError("generation finish_reason=" + str(choice["finish_reason"]))
            return {"message": choice["message"], "cost": float(cost)}
        except Exception as exc:
            self.failed = True
            event["error"] = str(exc)
            raise
        finally:
            event["seconds"] = round(time.monotonic() - t, 4)
            append(self.folder / "calls.jsonl", event)
