"""DeepSeek transport and durable stage spending reservations (prices in micro-CNY)."""
import hashlib
import json
import os
import time
import uuid
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

BASE = "https://api.deepseek.com"
MODEL = "deepseek-flash"
MAX_OUTPUT = 512
STAGE_LIMIT = 5_000_000
LEDGER = Path(".runtime/budget.jsonl")
BJ = ZoneInfo("Asia/Shanghai")


def credential():
    value = os.environ.get("DEEPSEEK_API_KEY")
    if not value and Path(".env").is_file():
        for line in Path(".env").read_text().splitlines():
            name, _, content = line.strip().removeprefix("export ").partition("=")
            if name.strip() == "DEEPSEEK_API_KEY":
                value = content.strip().strip("\042\047")
                break
    if not value:
        raise RuntimeError("DEEPSEEK_API_KEY missing")
    return value


def append(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as out:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
        out.flush()
        os.fsync(out.fileno())


def session():
    s = requests.Session()
    s.headers.update(Authorization="Bearer " + credential())
    return s


def get(s, endpoint):
    r = s.get(BASE + endpoint, timeout=30, allow_redirects=False)
    r.raise_for_status()
    return r.json()


def balance(s):
    info = get(s, "/user/balance")["balance_infos"]
    return {r["currency"]: Decimal(r["total_balance"]) for r in info}


def committed():
    amounts = {}
    if LEDGER.exists():
        for line in LEDGER.read_text().splitlines():
            event = json.loads(line)
            amounts[event["request"]] = event["micro_cny"]
    return sum(amounts.values())


class Client:
    """BaseAgent chat interface. Caller holds the stage lock throughout the run."""

    def __init__(self, s, run_dir):
        self.s = s
        self.run_dir = run_dir
        self.label = ""
        self.events = []
        self.failed = False

    def chat(self, messages, tools=None, temperature=0.0):
        if self.failed:
            raise RuntimeError("previous request failed")
        payload = dict(model=MODEL, messages=messages, temperature=temperature, max_tokens=MAX_OUTPUT,
                       thinking={"type": "disabled"})
        if tools:
            payload.update(tools=tools, tool_choice="auto")
        # Conservative UTF-8 byte bound plus allowance for provider chat template.
        size = len(json.dumps(payload, ensure_ascii=False).encode()) + 2048 + 64 * len(messages)
        reserve = 2 * size + 8 * MAX_OUTPUT
        rid = uuid.uuid4().hex
        event = dict(request=rid, label=self.label, time=datetime.now(BJ).isoformat(),
                     input_byte_bound=size, reserved_micro_cny=reserve, tools_enabled=bool(tools))
        start = time.monotonic()
        try:
            if size > 40000 or committed() + reserve > STAGE_LIMIT:
                raise RuntimeError("request blocked by input cap or cumulative CNY budget")
            append(LEDGER, dict(request=rid, label=self.label, micro_cny=reserve, state="reserved"))
            r = self.s.post(BASE + "/chat/completions", json=payload, timeout=(15, 120), allow_redirects=False)
            event["http_status"] = r.status_code
            r.raise_for_status()
            result = r.json()
            usage = result["usage"]
            prompt, output = usage["prompt_tokens"], usage["completion_tokens"]
            hit = usage["prompt_cache_hit_tokens"]
            miss = usage["prompt_cache_miss_tokens"]
            if hit + miss != prompt or prompt > size or output > MAX_OUTPUT:
                raise ValueError("unexpected provider token accounting")
            peak_cost = (Decimal("0.04") * hit + 2 * miss + 8 * output) / 1_000_000
            charge_bound = int((peak_cost * 1_000_000).to_integral_value(rounding="ROUND_CEILING"))
            append(LEDGER, dict(request=rid, label=self.label, micro_cny=charge_bound, state="settled_peak_bound"))
            event.update(usage=usage, response_id=result["id"], model=result["model"],
                         finish_reason=result["choices"][0]["finish_reason"], peak_cost_cny=float(peak_cost),
                         message=result["choices"][0]["message"],
                         input_sha256=hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode()).hexdigest())
            if event["finish_reason"] not in ("stop", "tool_calls"):
                raise ValueError("incomplete model response: " + str(event["finish_reason"]))
            return {"message": event["message"], "cost": float(peak_cost)}
        except Exception as exc:
            self.failed = True
            event["error"] = str(exc)
            raise
        finally:
            event["seconds"] = round(time.monotonic() - start, 3)
            self.events.append(event)
            append(self.run_dir / "calls.jsonl", event)

    def generate(self, messages, temperature=0.0):
        response = self.chat(messages, temperature=temperature)
        return response["message"]["content"], response["cost"]


if __name__ == "__main__":
    print(json.dumps([m["id"] for m in get(session(), "/models")["data"]]))
