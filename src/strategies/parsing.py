"""Parse short answers, cited paragraph IDs, and search snippets."""
import re


def short(text):
    # Some generations append a prefatory paragraph or decorate the requested answer label.
    clean = text.replace("**","").strip()
    m = re.search(r"^\s*Answer\s*:\s*([^\n]+)",clean,re.I|re.M)
    return (m.group(1) if m else clean.split("\n")[0]).strip()

def cites(text):
    pattern = r"\[\s*(?:chunks?\s*(?:IDs?\s*)?[:#]?\s*)?(\d+(?:\s*[,;]\s*\d+)*)\s*\]"
    return {n for group in re.findall(pattern,text,re.I) for n in re.findall(r"\d+",group)}

def snippet_map(event):
    blocks=re.split(r"(?m)^Chunk ID: (\d+)",event["content"])[1:]
    result={}
    for i in range(0,len(blocks),2):
        body=blocks[i+1]
        start=body.find("...")
        result[blocks[i]]=body[start:].strip() if start>=0 else ""
    return result
