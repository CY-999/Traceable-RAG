"""Track observations and the exact model request that first exposed them."""
import re

from src.strategies.parsing import cites

HEAD = re.compile(r"(?m)^Chunk ID: (\d+)(?: \(Similarity: [^\n]+\)\nMatched: |, Matched keywords in chunk: )")
BOUNDARY = "=" * 80

class Evidence:
    def __init__(self, chunks, emit):
        self.chunks, self.emit = chunks, emit
        self.tool_events = {}
        self.state = {}

    def register(self, call, tool, arguments, result, meta, elapsed):
        observations = []
        if "error" not in meta:
            if tool.endswith("_search"):
                matches = list(HEAD.finditer(result))
                for index, match in enumerate(matches):
                    cid = match[1]
                    if cid not in self.chunks:
                        continue
                    end = matches[index + 1].start() if index + 1 < len(matches) else len(result)
                    shown = result[match.end():end]
                    # Split on upstream's delimiters, and require exact text in this chunk.
                    fragments = list(dict.fromkeys(s for p in shown.split("...") if
                                      (s := p.strip()) and s in self.chunks[cid]["content"]))
                    observations.append((cid, "recall", fragments))
            elif tool == "read_chunk":
                ids = arguments.get("chunk_ids") or [arguments.get("chunk_id")]
                for cid in dict.fromkeys(map(str, ids)):
                    if cid not in self.chunks:
                        continue
                    body = self.chunks[cid]["content"]
                    block = f"\n{BOUNDARY}\n[Chunk {cid}]\n{'-'*80}\n{body}\n{BOUNDARY}"
                    if block in result:
                        observations.append((cid, "read", [body]))
        entries = []
        for cid, mode, pieces in observations:
            item = self.state.setdefault(cid, dict(recalled=False, exposed=False, full_read=False, cited=False,
                                                    observations=[], excerpts=[]))
            new = not item["observations"]
            if mode == "recall":
                item["recalled"] = True
            else:
                item["full_read"] = True
            entries.append(dict(passage_id=cid, mode=mode, fragments=pieces,
                                new_passage=new, source=self.source(cid)))
        seq = self.emit("tool", dict(tool_call_id=call, tool=tool, args=arguments,
                                     result=result, meta=meta, seconds=elapsed, observations=entries))
        self.tool_events[call] = observations
        for cid, _, _ in observations:
            self.state[cid]["observations"].append(seq)

    def expose(self, messages, request_id):
        for m in messages:
            call = m.get("tool_call_id")
            if m["role"] != "tool" or call not in self.tool_events:
                continue
            for cid, mode, pieces in self.tool_events.pop(call):
                item = self.state[cid]
                fresh = [p for p in pieces if p not in item["excerpts"]]
                if pieces:
                    item["exposed"] = True
                if fresh:
                    item["excerpts"].extend(fresh)
                self.emit("exposure", dict(request_id=request_id, tool_call_id=call, passage_id=cid,
                                            mode=mode, new_content=bool(fresh)))

    def source(self, cid):
        return {k:v for k,v in self.chunks[cid].items() if k != "content"}

    def validate(self, explanation):
        references, invalid = [], []
        for cid in sorted(cites(explanation), key=int):
            item = self.state.get(cid)
            if item is None or not item["exposed"]:
                invalid.append(cid)
                continue
            item["cited"] = True
            references.append(dict(passage_id=cid, **self.source(cid), **item))
        self.emit("citations", dict(valid=[r["passage_id"] for r in references], invalid=invalid))
        return references, invalid
